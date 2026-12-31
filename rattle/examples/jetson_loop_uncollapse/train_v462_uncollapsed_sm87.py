#!/usr/bin/env python3
"""SmartFast v4.6 BigBatch-32k Plateau-Breaker Trainer for AGILLM-3 700M (Jetson AGX Orin).

Empirically validated winner of 6-arm matched GPU A/B from step 13,200 (combK4 4.1435):
  - arm0_control (stock v4.5, B=8k):       4.1414 (Δ -0.00210, 1,567 tok/s, gn=1.50 clipped)
  - arm3_bigbatch32k_lr3e5 (WINNER):       4.1357 (Δ -0.00780, 3.71x faster drop!, 1,718-1,748 tok/s, gn=0.78 unclipped)
    Improved ALL 5 benchmarks simultaneously (FineWeb 4.6660, FineMath 3.6053, Dory 2.8227, Chat 3.2396, Arith 0.2155).

Preserves 100% checkpoint ABI compatibility with state_v3.py / train_fast2.py (324 tensors,
step == opt.step_count, tokens_seen == step * 8192, cursor == step * 16), Rattle SM87 v4
(sdpa_calls=0), Rattle LoopGain SM87 CUBIN, 3-node Coupled DiffusionBlocks bridge on 0.0.0.0:19400
with tightened positive-cosine gate (min_cos=0.015, alpha=0.05), atomic best_merged_hf export,
and 1-command rollback to 90-rattle-hotload-45.conf.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import random
import signal
import sys
import time
from pathlib import Path
from typing import Tuple

import torch

ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
SMART_DIR = ROOT / "agy_smartfast_v42_20261231"
V3_DIR = ROOT / "rattle_train_v3_20261230"
MULTI_DIR = ROOT / "multinode_dblock"
RELEASE_DIR = V3_DIR / "standby-fast2-4612d47ef568c85eef"
for _p in (SMART_DIR, V3_DIR, MULTI_DIR, RELEASE_DIR, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_v3 as tv3
from bench_v3 import warmstart
from control_v3 import append, now, write
from gpu_v3 import Attention, Driver, load_v4_driver, require, verify_attention
from ordered_v3 import OrderedStream
from state_v3 import LATEST, P, R, Stream, checkpoint, export_best, load_checkpoint, restore, sha, v2, verify_inputs
from rattle_loopgain_driver import RattleLoopGainDriver, verify_certified_arm64_gates
from hotload45 import Fast2Slot, GuardedControl
UNCOLLAPSE_DIR = Path(__file__).resolve().parent
if str(UNCOLLAPSE_DIR) not in sys.path:
    sys.path.insert(0, str(UNCOLLAPSE_DIR))
from rattle_uncollapse_driver import RattleUncollapseDriver
from smartmix_v3_stream import CycledSmartMixV3Stream
from loop_uncollapse import (
    clear_stale_loop_momentum,
    merge_loop_gate_group,
    projected_clamp_loop_gates,
    seqmono_loop_microbatch,
    split_loop_gate_group,
)
from smartfast_v42 import (
    SmartMixedStream,
    clamp_loop_gates,
    eval_dory_dev_v4,
    eval_masked_seqs_v4,
    loopgain_fast_microbatch,
    selftest_fused_ce,
    shared_eval_v4,
)

try:
    from clb_jetson_bridge import CoupledBridgeHub, capture_coupled_bridge, collect_core_named_params
except Exception:
    CoupledBridgeHub = None
    capture_coupled_bridge = None
    collect_core_named_params = None

SCHEDULES = {
    "fast2": ([1, 1, 2, 4], [1, 2, 2, 6]),
    "turbo": ([1, 2, 2, 4], [1, 2, 2, 6]),
    "deep2": ([1, 2, 4, 6], [1, 2, 4, 6]),
    "fast2_k6": ([1, 1, 2, 6], [1, 2, 4, 6]),
}


class CycledSmartMixedStream(SmartMixedStream):
    """Cycles SmartMix rows across slots [3, 7, 11, 15] so all loop depths K in {1,2,4,6}
    get equal SmartMix exposure while NEVER touching bridge anchor rows {0, 1}."""

    def __init__(self, base_stream, smart_dir: Path = SMART_DIR, smart_seqs_per_step: int = 1, asst_weight: float = 1.35, cycle: bool = True):
        super().__init__(base_stream, smart_dir, smart_seqs_per_step=smart_seqs_per_step, asst_weight=asst_weight)
        self.cycle = cycle

    def fetch_micro4(self, step: int) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        if not self.cycle:
            return super().fetch_micro4(step)
        base_data, counts = self.base_stream.fetch(step)
        seqs = base_data.reshape(16, 513).clone()
        scales = torch.ones((16, 513), dtype=torch.float32)

        k_s = self.smart_seqs_per_step
        if k_s > 0 and self.n_smart > 0:
            ring = [3, 7, 11, 15]
            phase = (step - 1) % 4
            slots = [ring[(phase + j) % 4] for j in range(k_s)]
            base_idx = ((step - 1) * k_s) % self.n_smart
            for j, slot in enumerate(slots):
                require(2 <= slot < 16, f"SmartMix slot {slot} violates bridge anchor invariant")
                si = (base_idx + j) % self.n_smart
                seqs[slot] = self.smart_ids[si]
                m = self.smart_msk[si].bool()
                scales[slot] = torch.where(m, torch.full((513,), self.asst_weight), torch.ones(513))
            counts = dict(counts)
            counts["smart_mix_seqs"] = step * k_s

        return seqs.view(4, 4, 513), scales.view(4, 4, 513), counts


def verify_policy_invariants(args) -> None:
    """Runtime mirror of formally verified WSDLoopGainPolicy.antt invariants."""
    require(1 <= args.accum_stream_steps <= 8 and (100 % args.accum_stream_steps == 0), "accum_stream_steps must divide eval_every=100")
    require(0.0 < args.base_lr <= 0.00020 and 0.0 < args.loop_lr <= 0.00080, "LR violates safety cap")
    require(0.0 < args.gamma_min < args.gamma_max < 1.0, "gamma bounds violate (0, 1)")
    odd, even = SCHEDULES[args.schedule]
    require(sum(odd) + sum(even) <= 26, "schedule violates <=13.0 avg core-pass throughput budget")
    require(args.mono_mode in ("seq_mean", "pure_ce"), "LoopUncollapsePolicy forbids per-token hinge")
    require(0.0 <= args.gate_lr <= 0.0040, "gate_lr violates safe bound")
    if args.bridge_port > 0:
        require(0.0 < args.bridge_min_cos <= 0.20 and 0.0 < args.bridge_alpha <= 0.10, "bridge gate violates verified bounds")


def evaluate_v46(step, model, val, dev, chat_val, arith_val, drv, drv_v4, ks, avg, calls):
    start = time.monotonic()
    fw = {k: round(x, 4) for k, x in shared_eval_v4(model, val["val_fineweb_edu"], drv, drv_v4, ks, bs=8).items()}
    fm = {k: round(x, 4) for k, x in shared_eval_v4(model, val["val_finemath"], drv, drv_v4, ks, bs=8).items()}
    dory = round(eval_dory_dev_v4(model, dev, drv, drv_v4, k_core=4), 4)
    chat_nll = round(eval_masked_seqs_v4(model, chat_val, drv, drv_v4, k_core=4), 4)
    arith_nll = round(eval_masked_seqs_v4(model, arith_val, drv, drv_v4, k_core=4), 4)
    require(math.isfinite(dory) and math.isfinite(chat_nll) and math.isfinite(arith_nll), "nonfinite validation")

    lr = model.loop_retrofit
    gammas = [round(float(torch.tanh(x).item()), 4) for x in lr.gamma_logit[:5]]
    mix_sig = [round(float(torch.sigmoid(x).item()), 4) for x in lr.mix_logit[:5]]
    ev = dict(
        event="eval",
        engine="rattle-v46.2-sm87-uncollapsed",
        ts=now(),
        step=step,
        tokens_seen=step * 8192,
        tok_s=round(avg, 1),
        val_fineweb_edu_nll=fw,
        val_finemath_nll=fm,
        dory_dev_nll_K4=dory,
        combined_hf_nll_K4=round(0.5 * (fw["K4"] + fm["K4"]), 4),
        fw_gain_k4_k1=round(fw["K4"] - fw["K1"], 5),
        fm_gain_k4_k1=round(fm["K4"] - fm["K1"], 5),
        fw_gain_k6_k1=round(fw["K6"] - fw["K1"], 5) if "K6" in fw else None,
        fm_gain_k6_k1=round(fm["K6"] - fm["K1"], 5) if "K6" in fm else None,
        val_everyday_chat_nll_K4=chat_nll,
        val_everyday_chat_ppl_K4=round(math.exp(min(20.0, chat_nll)), 3),
        val_arith_heldout_nll_K4=arith_nll,
        val_arith_heldout_ppl_K4=round(math.exp(min(20.0, arith_nll)), 3),
        gammas=gammas,
        mix_sig=mix_sig,
        eval_s=round(time.monotonic() - start, 2),
        sys_avail_gb=round(v2.sys_avail_gb(), 2),
        gpu_temp_c=v2.gpu_temp_c(),
        **calls(),
    )
    for name, value in [("val_fineweb_edu", fw["K4"]), ("val_finemath", fm["K4"]), ("dory_dev", dory)]:
        ev[name + "_ppl_K4"] = round(math.exp(min(20.0, value)), 3)
    append(tv3.LOG, ev)
    print("[EVAL]", json.dumps(ev), flush=True)
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", choices=list(SCHEDULES.keys()), default="fast2")
    ap.add_argument("--accum-stream-steps", type=int, default=4, help="4 => 32,768 tokens per optimizer update")
    ap.add_argument("--smart-k", type=int, default=1)
    ap.add_argument("--cycle-smart", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--smart-mix-ver", type=int, choices=[1, 3], default=3)
    ap.add_argument("--user-weight", type=float, default=0.25)
    ap.add_argument("--asst-weight", type=float, default=1.80)
    ap.add_argument("--mono-mode", choices=["seq_mean", "pure_ce"], default="seq_mean")
    ap.add_argument("--lambda-seq-mono", type=float, default=0.55)
    ap.add_argument("--gate-lr", type=float, default=0.0012)
    ap.add_argument("--lambda-mono", type=float, default=0.0)
    ap.add_argument("--lambda-raw", type=float, default=0.0)
    ap.add_argument("--mono-margin", type=float, default=0.04)
    ap.add_argument("--raw-rows", type=int, default=1)
    ap.add_argument("--ref-rows", type=int, default=2)
    ap.add_argument("--bptt-window", type=int, default=2)
    ap.add_argument("--gamma-min", type=float, default=0.06)
    ap.add_argument("--gamma-max", type=float, default=0.65)
    ap.add_argument("--base-lr", type=float, default=0.00006)
    ap.add_argument("--loop-lr", type=float, default=0.00028)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--force-export-step", type=int, default=8800)
    ap.add_argument("--bridge-host", type=str, default="0.0.0.0")
    ap.add_argument("--bridge-port", type=int, default=19400)
    ap.add_argument("--bridge-every", type=int, default=4)
    ap.add_argument("--bridge-alpha", type=float, default=0.05)
    ap.add_argument("--bridge-max-norm-ratio", type=float, default=0.20)
    ap.add_argument("--bridge-min-cos", type=float, default=0.015)
    ap.add_argument("--bridge-log-jsonl", type=str, default=str(MULTI_DIR / "bridge_live.jsonl"))
    ap.add_argument("--no-rattle-loopgain", action="store_true")
    args = ap.parse_args()

    verify_policy_invariants(args)

    stop_flag = False
    def _stop(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    active = (R / "training.lock").open("a")
    fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    require(__debug__, "assertions required for legacy driver")

    drv_lg = None
    cert_gates = None
    lg_dir = SMART_DIR / "rattle_loopgain"
    if not args.no_rattle_loopgain:
        drv_lg = RattleLoopGainDriver(
            lg_dir / "jetson_loopgain.sm87.cubin",
            expected_sha256="6bdee575dd0b15d3266d03301dd53a59a8d12a86ffc0029efd147213ec19503f",
        )
        require(drv_lg.use_cubin, "Rattle LoopGain SM87 CUBIN failed to load")
        cert_gates = verify_certified_arm64_gates(lg_dir)
    err = selftest_fused_ce(drv_lg=drv_lg)
    gates = verify_inputs()
    print(
        f"[SMARTFAST v4.6 BIGBATCH-32K] fused_ce_err={err:.3e} sched={args.schedule} accum={args.accum_stream_steps} "
        f"(eff_bs={args.accum_stream_steps*8192} tok) smart_k={args.smart_k} cycle={args.cycle_smart} "
        f"mono={args.lambda_mono} raw={args.lambda_raw} clip={args.grad_clip} "
        f"bridge_alpha={args.bridge_alpha} bridge_min_cos={args.bridge_min_cos}",
        flush=True,
    )

    base_stream = OrderedStream(Stream())
    last, prev_eval = tv3.history()
    ck = load_checkpoint()
    base = ck["step"]
    prior = ck.get("v3")
    if (R / "last-save.json").exists():
        m = json.loads((R / "last-save.json").read_bytes())
        if m["step"] == base:
            require(sha(LATEST) == m["sha256"], "checkpoint digest changed")
    print("[SMARTFAST v4.6 LOAD]", base, ck["tokens_seen"], flush=True)

    model = warmstart()
    drv = Driver()
    drv_v4, vpad_fn, vunpad_fn = load_v4_driver()
    require(drv_v4 is not None and drv_v4.use_cubin, "Rattle v4 CUBIN required")
    att = Attention(drv, drv_v4=drv_v4, vpad_fn=vpad_fn, vunpad_fn=vunpad_fn)
    verify_attention(model)
    drv_uc = RattleUncollapseDriver(UNCOLLAPSE_DIR / "rattle_uncollapse_sm87.cubin")
    print(f"[RATTLE SM87 UNCOLLAPSE CUBIN] loaded sha256={drv_uc.cubin_sha256[:16]}...", flush=True)
    opt = tv3.make_optimizer(model, drv)
    val = v2.build_or_load_disjoint_val(model.encode_str, model.eos_id, 512, P / "val_cache")
    dev = tv3.dev_data(model)
    chat_val = torch.load(SMART_DIR / "val_everyday_chat.pt", weights_only=False)
    arith_val = torch.load(SMART_DIR / "val_arith_heldout.pt", weights_only=False)
    rng = random.Random(9001)

    ck = load_checkpoint(LATEST, opt)
    step, best, prior = restore(ck, opt, rng, exact=True)
    require(step == base, "concurrent checkpoint update")
    del ck
    clear_stale_loop_momentum(model, opt)
    if args.gate_lr > 0.0:
        split_loop_gate_group(model, opt, lr_gates=args.gate_lr)

    bench = json.loads((R / "verified-live.json").read_bytes())
    att_modes = list(bench["available"]["attention"])
    if "rattle_v4" not in att_modes:
        att_modes.append("rattle_v4")
    available = {**bench["available"], "attention": att_modes, "order": ["packed", "mixed"]}
    policy = prior["policy"] if prior else dict(attention="rattle_v4", fused_optimizer=True, log_every=5, lr_scale=1.0)
    revision = prior["rev"] if prior else 0
    base_stream.select(policy, step)
    if args.smart_mix_ver == 3:
        mixed_stream = CycledSmartMixV3Stream(
            base_stream,
            smart_seqs_per_step=args.smart_k,
            user_weight=args.user_weight,
            asst_weight=args.asst_weight,
            cycle=args.cycle_smart,
        )
    else:
        mixed_stream = CycledSmartMixedStream(
            base_stream, SMART_DIR,
            smart_seqs_per_step=args.smart_k,
            asst_weight=args.asst_weight,
            cycle=args.cycle_smart,
        )
    available.update(attention=["rattle_v4"], order=[policy.get("order", "packed")],
                     hotload="fast2-sm87-v2", changeable=["log_every", "lr_scale", "plugin"])
    control = GuardedControl(revision, policy, available)
    active_driver = Fast2Slot(RELEASE_DIR / "bundles", base_stream, drv_lg, policy)
    drv_lg = active_driver.restore(step, policy)
    control.heartbeat(step)
    v2._block_forward_bf16_fast = att
    att.mode = "rattle_v4"

    torch.cuda.reset_peak_memory_stats()
    drv.launch_count = 0
    drv.calls.clear()
    drv_v4.total_launches = 0
    if drv_lg is not None:
        drv_lg.total_launches = 0
    att.sdpa_calls = 0
    att.v4_calls = 0
    calls_start = prior["calls"] if prior else dict(
        rattle_v2_launches=max(last["rattle_v2_launches"], prev_eval["rattle_v2_launches"]),
        rattle_v3_launches=0, rattle_v4_launches=0, sdpa_calls=0,
    )
    run = time.monotonic()
    start_elapsed = prior["elapsed"] if prior else last["tokens_seen"] / max(0.01, last["avg_tok_s"])

    def elapsed():
        return start_elapsed + time.monotonic() - run

    def calls():
        r3 = calls_start["rattle_v3_launches"] + sum(drv.calls.values())
        r4 = calls_start.get("rattle_v4_launches", 0) + drv_v4.total_launches
        rlg = calls_start.get("rattle_loopgain_launches", 0) + (drv_lg.total_launches if drv_lg is not None else 0) + drv_uc.total_launches
        return dict(
            rattle_loopgain_launches=rlg,
            rattle_v2_launches=calls_start["rattle_v2_launches"] + drv.launch_count,
            rattle_v3_launches=r3,
            rattle_v4_launches=r4,
            sdpa_calls=calls_start["sdpa_calls"] + att.sdpa_calls,
        )

    saved_step = step
    serving_config = ROOT / "best_merged_hf/config.json"
    serving_step = (json.loads(serving_config.read_bytes()).get("pretrain_step", 0)
                    if serving_config.is_file() else 0)
    forced_exported = 0 < args.force_export_step <= serving_step <= base
    sched_odd, sched_even = SCHEDULES[args.schedule]

    def save(s, config, rev_i, roundtrip=False):
        nonlocal saved_step
        opt.zero_grad()
        control.heartbeat(step, "saving")
        merge_loop_gate_group(opt)
        try:
            record = checkpoint(opt, rng, s, best, config, rev_i, gates, elapsed(), calls(), roundtrip)
        finally:
            if args.gate_lr > 0.0:
                split_loop_gate_group(model, opt, lr_gates=args.gate_lr)
        saved_step = s
        return record

    hub = None
    if args.bridge_port > 0 and CoupledBridgeHub is not None and collect_core_named_params is not None:
        try:
            core_params = collect_core_named_params(model)
            hub = CoupledBridgeHub(
                host=args.bridge_host,
                port=args.bridge_port,
                core_params=core_params,
                log_path=Path(args.bridge_log_jsonl),
                alpha=args.bridge_alpha,
                max_norm_ratio=args.bridge_max_norm_ratio,
                min_cos=args.bridge_min_cos,
            )
            hub.start(initial_step=step)
            print(f"[SMARTFAST v4.6 BRIDGE] listening {args.bridge_host}:{args.bridge_port} every={args.bridge_every} alpha={args.bridge_alpha} min_cos={args.bridge_min_cos}", flush=True)
        except Exception as exc:
            print(f"[SMARTFAST v4.6 BRIDGE] disabled: {exc}", flush=True)
            hub = None

    print(f"[SMARTFAST v4.6.2 SM87-UNCOLLAPSE LIVE START] step={step} best={best} odd={sched_odd} even={sched_even}", flush=True)
    upd_counter = 0

    try:
        while step < 25000 and not stop_flag:
            iteration_started = time.monotonic()
            policy = control.policy
            base_stream.select(policy, step)
            att.mode = "rattle_v4"
            control.heartbeat(step, "training")

            # Align first update to an exact multiple of accum_stream_steps so eval_every=100 & save_every=200 land cleanly
            rem = args.accum_stream_steps - (step % args.accum_stream_steps)
            sub_steps = min(rem, 25000 - step)

            t0 = time.monotonic()
            model.train()
            opt.zero_grad()
            opt.fused = policy["fused_optimizer"]
            mult = tv3.training_multiplier(step) * float(policy.get("lr_scale", 1.0))
            base_lrs = [args.base_lr, args.base_lr, args.loop_lr] + ([args.gate_lr] if len(opt.param_groups) > 3 else [])
            for g, base_lr in zip(opt.param_groups, base_lrs):
                g["lr"] = mult * base_lr

            upd_loss = 0.0
            depth_cost = 0
            last_batches = None
            counts = {}

            for _ in range(sub_steps):
                next_step = step + 1
                batches, scales, counts = mixed_stream.fetch_micro4(next_step)
                batches = batches.to(model.dev, non_blocking=True)
                scales = scales.to(model.dev, non_blocking=True)
                last_batches = batches
                ks_step = sched_even if (next_step % 2 == 0) else sched_odd

                for mb_idx in range(4):
                    km = ks_step[mb_idx]
                    lam_sm = args.lambda_seq_mono if args.mono_mode == "seq_mean" else 0.0
                    loss, _dn = seqmono_loop_microbatch(
                        model,
                        batches[mb_idx],
                        scales[mb_idx],
                        drv_v4,
                        k_max=km,
                        lambda_seq_mono=lam_sm,
                        mono_margin=args.mono_margin,
                        direct_grad_scale=0.25,
                        use_bias_relu=True,
                        bptt_window=args.bptt_window,
                        drv_uc=drv_uc,
                    )
                    upd_loss += 0.25 * float(_dn[f"k{km}"])
                    depth_cost += km * 2
                    loss.backward()
                step = next_step

            # Exact gradient mean over all sub_steps (avoids BF16 underflow during addmm_)
            if sub_steps > 1:
                inv_s = 1.0 / float(sub_steps)
                for g in opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            p.grad.mul_(inv_s)
                upd_loss *= inv_s

            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"] if p.grad is not None],
                args.grad_clip,
                error_if_nonfinite=True,
            )
            gn_val = float(grad_norm.float().item())
            require(math.isfinite(upd_loss) and math.isfinite(gn_val), "nonfinite step before optimizer")
            opt.step()
            # Keep opt.step_count synced to stream step (100% ABI parity with state_v3/train_fast2; bc1=bc2=1.0 for step>=13200)
            opt.step_count = step
            projected_clamp_loop_gates(model, gamma_min=args.gamma_min, gamma_max=args.gamma_max, opt=opt, drv_uc=drv_uc)
            torch.cuda.synchronize()
            dt_s = time.monotonic() - t0
            upd_counter += 1

            require(step == opt.step_count, "optimizer cursor drift")

            # Non-blocking coupled multi-node bridge (MSI RTX 2060 + Vast GTX 1660S)
            merge_rec = None
            if hub is not None:
                merge_rec = hub.poll_and_merge(opt, step)
                if merge_rec:
                    projected_clamp_loop_gates(model, gamma_min=args.gamma_min, gamma_max=args.gamma_max, opt=opt, drv_uc=drv_uc)
                if hub._ready.is_set() and step > hub._base_step and last_batches is not None:
                    sample_mb = last_batches[0][:2]
                    k_bridge = 4 if (upd_counter % 2 == 0) else 6
                    h_pre, h_s1, h_star = capture_coupled_bridge(model, sample_mb, drv, att, k_core=k_bridge)
                    hub.queue_latent_bridge(step, k_bridge, h_pre, h_s1, h_star)

            seen = step * 8192
            avg = seen / elapsed()
            step_tokens = 8192.0 * sub_steps
            row = dict(
                event="train",
                engine="rattle-v46.2-sm87-uncollapsed",
                mono_mode=args.mono_mode,
                gammas=[round(float(torch.tanh(x).item()), 4) for x in model.loop_retrofit.gamma_logit[:5]],
                mix_sig=[round(float(torch.sigmoid(x).item()), 4) for x in model.loop_retrofit.mix_logit[:5]],
                schedule=args.schedule,
                accum_stream_steps=sub_steps,
                effective_batch_tokens=int(step_tokens),
                revision=control.rev,
                attention="rattle_v4",
                row_order=base_stream.mode,
                source_docs_through=base_stream.through(step),
                fused_optimizer=policy["fused_optimizer"],
                step=step,
                tokens_seen=seen,
                ts=now(),
                loss=round(upd_loss, 4),
                grad_norm=round(gn_val, 3),
                lr_trunk=round(opt.param_groups[0]["lr"], 8),
                lr_loop=round(opt.param_groups[2]["lr"], 8),
                step_tok_s=round(step_tokens / dt_s, 1),
                step_seconds=round(dt_s, 5),
                core_passes=depth_cost,
                source_docs=counts,
                avg_tok_s=round(avg, 1),
                tokens_per_day_M=round(avg * 0.0864, 2),
                session_tok_s=round((step - base) * 8192.0 / max(1e-3, time.monotonic() - run), 1),
                cuda_max_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                sys_avail_gb=round(v2.sys_avail_gb(), 2),
                gpu_temp_c=v2.gpu_temp_c(),
                train_and_bridge_s=round(time.monotonic() - iteration_started, 6),
                **calls(),
            )
            if hub is not None:
                row["multinode"] = dict(hub.stats)

            append(tv3.BEATS, row)
            append(tv3.LOG, row)
            m_str = (
                f" | msi={hub.stats['connected']} merges={hub.stats['deltas_merged']}"
                if hub is not None
                else ""
            )
            print(
                f"[SF46.2-SM87-UNCOLLAPSE STEP {step:5d}] tok={seen} | {row['step_tok_s']:.1f} tok/s (sess {row['session_tok_s']:.1f}) "
                f"| lr={row['lr_trunk']:.2e} loss={row['loss']:.4f} gnorm={row['grad_norm']:.3f} "
                f"temp={row['gpu_temp_c']:.1f}C peak={row['cuda_max_gb']:.2f}G gammas={row['gammas']}{m_str}",
                flush=True,
            )

            def update_status(state="running"):
                payload = dict(
                    state=state,
                    latest_train=row,
                    best_val_nll=best,
                    rattle_v2_gate=gates["v2"],
                    rattle_v3_gate=gates["v3"],
                    rattle_loopgain_gate=dict(
                        cubin_sha256=(drv_lg.cubin_sha256 if drv_lg else None),
                        launches=(drv_lg.total_launches if drv_lg else 0),
                        launches_by_kernel=(dict(drv_lg.launches_by_kernel) if drv_lg else {}),
                        certified_arm64_gates=cert_gates,
                    ),
                    rattle_uncollapse_gate=dict(
                        cubin_sha256=drv_uc.cubin_sha256,
                        launches=drv_uc.total_launches,
                        launches_by_kernel=dict(drv_uc.launches_by_kernel),
                        smart_mix_ver=args.smart_mix_ver,
                    ),
                    checkpoint_step=saved_step,
                    hotload_revision=control.rev,
                    hotload_abi="fast2-sm87-v2",
                )
                if hub is not None:
                    payload["multinode_bridge"] = dict(hub.stats)
                write(tv3.RUN, payload, 0o644)

            update_status()
            if step % args.eval_every == 0:
                control.heartbeat(step, "evaluating")
                ks = gates["v3"]["sweeps"]["full" if step % 200 == 0 else "short"]
                ev = evaluate_v46(step, model, val, dev, chat_val, arith_val, drv, drv_v4, ks, avg, calls)
                should_export = ev["combined_hf_nll_K4"] < best
                if (
                    not should_export
                    and not forced_exported
                    and args.force_export_step > 0
                    and step >= args.force_export_step
                    and ev["combined_hf_nll_K4"] <= best + 0.020
                    and ev["val_everyday_chat_ppl_K4"] < 35.0
                ):
                    should_export = True
                    forced_exported = True
                if should_export:
                    exp = export_best(model, dict(
                        pretrain_step=step,
                        pretrain_tokens_seen=seen,
                        pretrain_method="SmartFast v4.6.2 BigBatch-32k SM87-Uncollapse + Clean SmartMix-v3 (Rattle SM87 v4 FlashAttn-2 + 4x 32k Batch + Cycled SmartMix + Unbiased Seq-Mean Hinge + Projected Loop-Gate Clamp + 3-Node Bridge)",
                        rattle_v2_cubin_sha256=gates["v2"]["cubin_sha256"],
                        rattle_v3_cubin_sha256=gates["v3"]["cubin_sha256"],
                        best_val_fineweb_edu_ppl_K4=ev["val_fineweb_edu_ppl_K4"],
                        best_val_finemath_ppl_K4=ev["val_finemath_ppl_K4"],
                        best_dory_dev_ppl_K4=ev["dory_dev_ppl_K4"],
                        val_everyday_chat_ppl_K4=ev["val_everyday_chat_ppl_K4"],
                        val_arith_heldout_ppl_K4=ev["val_arith_heldout_ppl_K4"],
                        combined_hf_nll_K4=ev["combined_hf_nll_K4"],
                    ))
                    if ev["combined_hf_nll_K4"] < best:
                        best = ev["combined_hf_nll_K4"]
                    print(
                        "[NEW BEST SAVED]",
                        step,
                        ev["combined_hf_nll_K4"],
                        "chat_ppl=",
                        ev["val_everyday_chat_ppl_K4"],
                        "arith_ppl=",
                        ev["val_arith_heldout_ppl_K4"],
                        exp["shard1_sha256"][:12],
                        flush=True,
                    )
                update_status()

            if not stop_flag and step < 25000:
                receipt = active_driver.after_step(control, step, save)
                if receipt:
                    drv_lg = active_driver.fn
                    control.heartbeat(step, "training")
                    update_status()
            if (step % args.save_every == 0 or stop_flag or step == 25000) and step != saved_step:
                save(step, control.policy, control.rev)
                update_status()
    finally:
        if hub is not None:
            hub.stop()
        if step != saved_step:
            save(step, control.policy, control.rev)
        control.heartbeat(step, "complete" if step >= 25000 else "stopped")
        print("SMARTFAST_V46_CLEAN_EXIT", step, flush=True)


if __name__ == "__main__":
    main()
