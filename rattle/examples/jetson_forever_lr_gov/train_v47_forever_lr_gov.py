#!/usr/bin/env python3
"""SmartFast v4.7 Forever-Training Trainer for AGILLM-3 700M (Jetson AGX Orin).

Drop-in 100% 324-tensor ABI-compatible production trainer combining:
  1. Integrated 700M Recurrent-Looped LR Governor (`IntegratedLoopedLRGovernor`, K_gov=4 passes
     inside 700M's own 12-layer recurrent core + online Baydin hypergradient meta-learning).
  2. Live Zero-Restart Step-Boundary LR & Policy Hotloading (`HotloadLRController` +
     `lr_hotload_ctl.py` + `control_v3` compatible, anti-self-lock verified in AnTT).
  3. Formally Verified Rattle Proofs (`ForeverLRGovernor.antt`, 0 axioms, 0 holes, 10/10 mutants
     rejected) + Native SM87 CUBIN (`forever_lr_gov.sm87.cubin`, 0 register spills) +
     Rattle-Certified ARM64 policy gate (`cert_forever_gate/program`).
  4. Clean De-Contaminated `smart_mix_v2.u32` (cycled across [3, 7, 11, 15], preserving bridge
     anchor rows {0, 1}), Unpinned Loop Gates (`per_slot_gamma_clamp_master_bf16`),
     Configurable/Hotloadable Effective Batch Size (`grad_accum_mult` in {1, 2, 4} -> 8K/16K/32K),
     and Strict Positive Cosine 3-Node Bridge Gating (`bridge_min_cos >= 0.05`).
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
SMART_V2_DIR = ROOT / "agy_smartmix_v2_20261231"
V3_DIR = ROOT / "rattle_train_v3_20261230"
MULTI_DIR = ROOT / "multinode_dblock"
RELEASE_DIR = V3_DIR / "standby-fast2-4612d47ef568c85eef"
HERE = Path(__file__).resolve().parent
for _p in (HERE, SMART_DIR, V3_DIR, MULTI_DIR, RELEASE_DIR, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_v3 as tv3
from bench_v3 import warmstart
from control_v3 import CONTROL, append, now, write
from gpu_v3 import Attention, Driver, load_v4_driver, require, verify_attention
from ordered_v3 import OrderedStream
from state_v3 import LATEST, P, R, Stream, checkpoint, export_best, load_checkpoint, restore, sha, v2, verify_inputs
from rattle_loopgain_driver import RattleLoopGainDriver, verify_certified_arm64_gates
from hotload45 import Fast2Slot, GuardedControl
from smartfast_v42 import (
    eval_dory_dev_v4,
    eval_masked_seqs_v4,
    loopgain_fast_microbatch,
    run_stack_v4,
    selftest_fused_ce,
    shared_eval_v4,
)
from modeling_agillm3_looped import PRELUDE_N, CORE_N
from rattle_forever_lr_driver import RattleForeverLRDriver, verify_certified_forever_gate
from forever_lr_governor import GovernorConfig, HotloadLRController, IntegratedLoopedLRGovernor
from ab_forever_lr_gov import CycledSmartMixedStreamV2, SCHEDULES, collect_grad_mom_pairs

try:
    from clb_jetson_bridge import CoupledBridgeHub, capture_coupled_bridge, collect_core_named_params
except Exception:
    CoupledBridgeHub = None
    capture_coupled_bridge = None
    collect_core_named_params = None

GOV_STATE_PATH = CONTROL / "lr_governor_state.pt"


def evaluate_v47(step, model, val, dev, chat_val, arith_val, drv, drv_v4, ks, avg, calls, gov_cfg, last_gov):
    start = time.monotonic()
    fw = {k: round(x, 4) for k, x in shared_eval_v4(model, val["val_fineweb_edu"], drv, drv_v4, ks, bs=8).items()}
    fm = {k: round(x, 4) for k, x in shared_eval_v4(model, val["val_finemath"], drv, drv_v4, ks, bs=8).items()}
    dory = round(eval_dory_dev_v4(model, dev, drv, drv_v4, k_core=4), 4)
    chat_nll = round(eval_masked_seqs_v4(model, chat_val, drv, drv_v4, k_core=4), 4)
    arith_nll = round(eval_masked_seqs_v4(model, arith_val, drv, drv_v4, k_core=4), 4)
    require(math.isfinite(dory) and math.isfinite(chat_nll) and math.isfinite(arith_nll), "nonfinite validation")

    lr_m = model.loop_retrofit
    gammas = [round(float(torch.tanh(x).item()), 4) for x in lr_m.gamma_logit[:5]]
    comb_k4 = round(0.5 * (fw["K4"] + fm["K4"]), 4)
    ev = dict(
        event="eval",
        engine="rattle-v47-forever-lr-gov",
        ts=now(),
        step=step,
        tokens_seen=step * 8192,
        tok_s=round(avg, 1),
        val_fineweb_edu_nll=fw,
        val_finemath_nll=fm,
        dory_dev_nll_K4=dory,
        combined_hf_nll_K4=comb_k4,
        fw_gain_k4_k1=round(fw["K4"] - fw["K1"], 5),
        fm_gain_k4_k1=round(fm["K4"] - fm["K1"], 5),
        fw_gain_k6_k1=round(fw["K6"] - fw["K1"], 5) if "K6" in fw else None,
        fm_gain_k6_k1=round(fm["K6"] - fm["K1"], 5) if "K6" in fm else None,
        val_everyday_chat_nll_K4=chat_nll,
        val_everyday_chat_ppl_K4=round(math.exp(min(20.0, chat_nll)), 3),
        val_arith_heldout_nll_K4=arith_nll,
        val_arith_heldout_ppl_K4=round(math.exp(min(20.0, arith_nll)), 3),
        gammas=gammas,
        lr_mode=gov_cfg.mode,
        lr_trunk=round(gov_cfg.lr_trunk, 8),
        lr_loop=round(gov_cfg.lr_loop, 8),
        grad_accum_mult=gov_cfg.grad_accum_mult,
        gov_meta_updates=last_gov.get("meta_updates", 0) if last_gov else 0,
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
    ap = argparse.ArgumentParser(description="AGILLM-3 700M Forever-Training Trainer with Integrated Looped LR Governor + Live LR Hotloading")
    ap.add_argument("--schedule", choices=list(SCHEDULES.keys()), default="turbo")
    ap.add_argument("--lr-mode", choices=("governor", "manual", "hybrid", "wsd"), default="governor")
    ap.add_argument("--k-gov", type=int, default=4)
    ap.add_argument("--lr-trunk", type=float, default=4.2e-5)
    ap.add_argument("--lr-loop", type=float, default=2.8e-4)
    ap.add_argument("--lr-trunk-min", type=float, default=1.2e-5)
    ap.add_argument("--lr-trunk-max", type=float, default=1.0e-4)
    ap.add_argument("--lr-loop-min", type=float, default=6.0e-5)
    ap.add_argument("--lr-loop-max", type=float, default=6.0e-4)
    ap.add_argument("--slew-up-pct", type=float, default=8.0)
    ap.add_argument("--slew-down-pct", type=float, default=18.0)
    ap.add_argument("--grad-accum-mult", type=int, choices=(1, 2, 4), default=4)
    ap.add_argument("--smart-k", type=int, default=1)
    ap.add_argument("--asst-weight", type=float, default=1.35)
    ap.add_argument("--lambda-mono", type=float, default=0.0)
    ap.add_argument("--lambda-raw", type=float, default=0.0)
    ap.add_argument("--mono-margin", type=float, default=0.04)
    ap.add_argument("--gamma-min", type=float, default=0.06)
    ap.add_argument("--gamma-max", type=float, default=0.65)
    ap.add_argument("--nudge-gamma-to-min", action="store_true")
    ap.add_argument("--grad-clip", type=float, default=1.25)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = forever training (loops cleanly over OrderedStream epochs)")
    ap.add_argument("--bridge-host", type=str, default="0.0.0.0")
    ap.add_argument("--bridge-port", type=int, default=19400)
    ap.add_argument("--bridge-every", type=int, default=4)
    ap.add_argument("--bridge-alpha", type=float, default=0.05)
    ap.add_argument("--bridge-max-norm-ratio", type=float, default=0.20)
    ap.add_argument("--bridge-min-cos", type=float, default=0.05)
    ap.add_argument("--bridge-log-jsonl", type=str, default=str(MULTI_DIR / "bridge_live.jsonl"))
    args = ap.parse_args()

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

    drv_gov = RattleForeverLRDriver(HERE / "forever_lr_gov.sm87.cubin")
    require(drv_gov.use_cubin, "Rattle ForeverLR SM87 CUBIN required")
    cert_forever = verify_certified_forever_gate(HERE / "cert_forever_gate")
    require(cert_forever.get("verified"), f"Certified ARM64 forever gate failed: {cert_forever}")

    lg_dir = SMART_DIR / "rattle_loopgain"
    drv_lg = RattleLoopGainDriver(
        lg_dir / "jetson_loopgain.sm87.cubin",
        expected_sha256="6bdee575dd0b15d3266d03301dd53a59a8d12a86ffc0029efd147213ec19503f",
    )
    require(drv_lg.use_cubin, "Rattle LoopGain SM87 CUBIN required")
    verify_certified_arm64_gates(lg_dir)
    selftest_fused_ce(drv_lg=drv_lg)
    gates = verify_inputs()

    base_stream = OrderedStream(Stream())
    last, prev_eval = tv3.history()
    ck = load_checkpoint()
    base = ck["step"]

    model = warmstart()
    drv = Driver()
    drv_v4, vpad_fn, vunpad_fn = load_v4_driver()
    require(drv_v4 is not None and drv_v4.use_cubin, "Rattle v4 CUBIN required")
    att = Attention(drv, drv_v4=drv_v4, vpad_fn=vpad_fn, vunpad_fn=vunpad_fn)
    verify_attention(model)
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

    if args.lambda_mono == 0.0:
        with torch.no_grad():
            p_g = model.loop_retrofit.gamma_logit
            st_g = opt.state.get(id(p_g))
            if st_g is not None and "m" in st_g:
                st_g["m"].data[:5].clamp_(max=0.0)

    if args.nudge_gamma_to_min:
        with torch.no_grad():
            p_g = model.loop_retrofit.gamma_logit
            cur_g = torch.tanh(p_g.detach()[:5].float())
            if float(cur_g.min().item()) < args.gamma_min - 1e-4:
                target_logit = math.atanh(args.gamma_min)
                p_g.data[:5].clamp_(min=target_logit)
                st_g = opt.state.get(id(p_g))
                if st_g is not None:
                    st_g["master"].data[:5].clamp_(min=target_logit)
                    st_g["m"].data[:5].zero_()

    # Build or restore Integrated 700M Recurrent-Looped LR Governor
    gov_cfg = GovernorConfig(
        mode=args.lr_mode,
        k_gov=args.k_gov,
        win_len=16,
        lr_trunk=args.lr_trunk,
        lr_loop=args.lr_loop,
        lr_trunk_min=args.lr_trunk_min,
        lr_trunk_max=args.lr_trunk_max,
        lr_loop_min=args.lr_loop_min,
        lr_loop_max=args.lr_loop_max,
        slew_up_pct=args.slew_up_pct,
        slew_down_pct=args.slew_down_pct,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
        grad_accum_mult=args.grad_accum_mult,
        bridge_min_cos=args.bridge_min_cos,
    )
    gov = IntegratedLoopedLRGovernor(d_model=1024, win_len=16, cfg=gov_cfg).to(model.dev)
    def core_runner(m, x):
        return run_stack_v4(m, x, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=True)

    if GOV_STATE_PATH.is_file():
        try:
            gov.load_exported_state(torch.load(GOV_STATE_PATH, map_location="cpu", weights_only=False))
            print(f"[FOREVER GOV RESTORED] rev={gov.cfg.revision} mode={gov.cfg.mode} lr={gov.cfg.lr_trunk:.2e}/{gov.cfg.lr_loop:.2e}", flush=True)
        except Exception as e:
            print(f"[FOREVER GOV RESTORE WARN] {e}; precalibrating fresh", flush=True)
            gov.precalibrate(model=model, core_runner=core_runner, steps=80)
    else:
        cal = gov.precalibrate(model=model, core_runner=core_runner, steps=80)
        print(f"[FOREVER GOV PRECAL] {cal}", flush=True)

    lr_ctl = HotloadLRController(CONTROL, gov)
    lr_ctl.publish_live(step)

    bench = json.loads((R / "verified-live.json").read_bytes())
    policy = prior["policy"] if prior else dict(attention="rattle_v4", fused_optimizer=True, log_every=5, lr_scale=1.0)
    revision = prior["rev"] if prior else 0
    base_stream.select(policy, step)
    mixed_stream = CycledSmartMixedStreamV2(base_stream, smart_k=args.smart_k, asst_weight=args.asst_weight, use_v2=True, cycle=True)

    available = {**bench["available"], "attention": ["rattle_v4"], "order": [policy.get("order", "packed")],
                 "hotload": "forever-lr-gov-sm87-v1", "changeable": ["log_every", "lr_scale", "plugin"]}
    control = GuardedControl(revision, policy, available)
    active_driver = Fast2Slot(RELEASE_DIR / "bundles", base_stream, drv_lg, policy)
    drv_lg = active_driver.restore(step, policy)
    control.heartbeat(step)
    v2._block_forward_bf16_fast = att
    att.mode = "rattle_v4"

    calls_start = prior["calls"] if prior else dict(
        rattle_v2_launches=max(last["rattle_v2_launches"], prev_eval["rattle_v2_launches"]),
        rattle_v3_launches=0, rattle_v4_launches=0, sdpa_calls=0,
    )
    run_t0 = time.monotonic()
    start_elapsed = prior["elapsed"] if prior else last["tokens_seen"] / max(0.01, last["avg_tok_s"])

    def elapsed():
        return start_elapsed + time.monotonic() - run_t0

    def calls():
        return dict(
            rattle_forever_lr_launches=drv_gov.total_launches,
            rattle_loopgain_launches=calls_start.get("rattle_loopgain_launches", 0) + drv_lg.total_launches,
            rattle_v2_launches=calls_start["rattle_v2_launches"] + drv.launch_count,
            rattle_v3_launches=calls_start["rattle_v3_launches"] + sum(drv.calls.values()),
            rattle_v4_launches=calls_start.get("rattle_v4_launches", 0) + drv_v4.total_launches,
            sdpa_calls=calls_start["sdpa_calls"] + att.sdpa_calls,
        )

    def save_all(s, config, rev_i, roundtrip=False):
        opt.zero_grad()
        control.heartbeat(step, "saving")
        rec = checkpoint(opt, rng, s, best, config, rev_i, gates, elapsed(), calls(), roundtrip)
        tmp_g = GOV_STATE_PATH.with_suffix(".pt.tmp")
        torch.save(gov.export_state(), tmp_g)
        tmp_g.replace(GOV_STATE_PATH)
        return rec

    hub = None
    if args.bridge_port > 0 and CoupledBridgeHub is not None and collect_core_named_params is not None:
        try:
            hub = CoupledBridgeHub(
                host=args.bridge_host,
                port=args.bridge_port,
                core_params=collect_core_named_params(model),
                log_path=Path(args.bridge_log_jsonl),
                alpha=args.bridge_alpha,
                max_norm_ratio=args.bridge_max_norm_ratio,
                min_cos=gov.cfg.bridge_min_cos,
            )
            hub.start()
        except Exception as e:
            print(f"[BRIDGE WARN] {e}", flush=True)
            hub = None

    sched_odd, sched_even = SCHEDULES[args.schedule]
    mono_scale = 1.0
    last_gov = {}
    last_eval_step = step
    last_save_step = step
    print(f"[FOREVER v4.7 START] step={step} mode={gov.cfg.mode} accum_mult={gov.cfg.grad_accum_mult} mix={mixed_stream.mix_name}", flush=True)

    try:
        while not stop_flag and (args.max_steps <= 0 or step < args.max_steps):
            # 1. Step-boundary LR & governor hotload check (micro == 0)
            lr_rcpt = lr_ctl.poll_and_apply(step, micro=0)
            if lr_rcpt is not None:
                print("[LR HOTLOAD]", json.dumps(lr_rcpt), flush=True)
                if hub is not None and lr_rcpt.get("accepted"):
                    hub.min_cos = gov.cfg.bridge_min_cos

            accum_mult = int(gov.cfg.grad_accum_mult)
            lr_t = float(gov.cfg.lr_trunk)
            lr_l = float(gov.cfg.lr_loop)
            cur_gmin = float(gov.cfg.gamma_min)
            cur_gmax = float(gov.cfg.gamma_max)

            opt.param_groups[0]["lr"] = lr_t
            opt.param_groups[1]["lr"] = lr_t
            opt.param_groups[2]["lr"] = lr_l

            t_step = time.monotonic()
            model.train()
            opt.zero_grad()
            step_loss_sum = 0.0
            direct_scale = 1.0 / float(4 * accum_mult)

            for _ in range(accum_mult):
                step += 1
                # Forever-training wrap on base OrderedStream (25,000 steps/epoch)
                stream_step = ((step - 1) % 25000) + 1
                batches, scales, _ = mixed_stream.fetch_micro4(stream_step)
                batches = batches.to(model.dev)
                scales = scales.to(model.dev)
                k_list = sched_odd if (step % 2 == 1) else sched_even
                for m_idx, k_max in enumerate(k_list):
                    loss_m, _ = loopgain_fast_microbatch(
                        model, batches[m_idx], scales[m_idx], drv_v4, k_max,
                        lambda_mono=args.lambda_mono * mono_scale,
                        lambda_raw=args.lambda_raw,
                        mono_margin=args.mono_margin,
                        include_raw=(args.lambda_raw > 0.0),
                        raw_rows=1,
                        ref_rows=2,
                        bptt_window=2,
                        direct_grad_scale=direct_scale,
                        use_bias_relu=True,
                        drv_lg=drv_lg,
                        gamma_min=cur_gmin,
                        gamma_max=cur_gmax,
                    )
                    loss_m.backward()
                    step_loss_sum += float(loss_m.item()) / direct_scale

            avg_loss = step_loss_sum / float(4 * accum_mult)
            tp, lp = collect_grad_mom_pairs(model, opt)
            cos_t, _, _ = drv_gov.grad_mom_cosine(tp)
            cos_l, _, _ = drv_gov.grad_mom_cosine(lp)

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            opt.step()

            with torch.no_grad():
                p_g = model.loop_retrofit.gamma_logit
                st_g = opt.state.get(id(p_g))
                if st_g is not None and "master" in st_g:
                    lo_t = torch.full((5,), math.atanh(cur_gmin), device=model.dev, dtype=torch.float32)
                    hi_t = torch.full((5,), math.atanh(cur_gmax), device=model.dev, dtype=torch.float32)
                    drv_gov.per_slot_gamma_clamp_master_bf16(st_g["master"].data, p_g.data, lo_t, hi_t, n=5)
                gammas_now = [round(float(torch.tanh(x).item()), 4) for x in p_g[:5]]

            last_gov = gov.step_govern(
                model=model,
                step=step,
                loss=avg_loss,
                grad_norm=gn,
                cos_trunk=cos_t,
                cos_loop=cos_l,
                gammas=gammas_now,
                drv_gov=drv_gov,
                core_runner=core_runner,
            )
            mono_scale = last_gov["mono_scale"]
            lr_ctl.publish_live(step, last_gov)

            dt_s = time.monotonic() - t_step
            tok_s = (8192.0 * accum_mult) / max(1e-6, dt_s)
            if step % control.policy.get("log_every", 5) == 0:
                print(
                    f"[STEP {step}] mode={gov.cfg.mode} lr={lr_t:.2e}/{lr_l:.2e} loss={avg_loss:.4f} "
                    f"gn={gn:.3f} cosT={cos_t:+.3f} cosL={cos_l:+.3f} gammas={gammas_now} "
                    f"tok/s={tok_s:.1f} gov={last_gov['gov_ms']:.1f}ms",
                    flush=True,
                )

            # Fast2Slot CUBIN hotload compatibility
            active_driver.after_step(control, step, save_all)

            if step - last_eval_step >= args.eval_every:
                ev = evaluate_v47(step, model, val, dev, chat_val, arith_val, drv, drv_v4, [1, 2, 4, 6], tok_s, calls, gov.cfg, last_gov)
                gov.tracker.record_eval(step, ev["combined_hf_nll_K4"], ev.get("fw_gain_k6_k1") or 0.0)
                if ev["combined_hf_nll_K4"] < best:
                    best = ev["combined_hf_nll_K4"]
                    export_best(model, step, best, {"engine": "rattle-v47-forever-lr-gov"})
                last_eval_step = step

            if step - last_save_step >= args.save_every:
                save_all(step, control.policy, control.rev)
                last_save_step = step
    finally:
        if hub is not None:
            try:
                hub.stop()
            except Exception:
                pass
        save_all(step, control.policy, control.rev)
        lr_ctl.publish_live(step, last_gov)
        control.heartbeat(step, "stopped")
        print(f"[FOREVER v4.7 CLEAN EXIT] saved step={step}", flush=True)


if __name__ == "__main__":
    main()
