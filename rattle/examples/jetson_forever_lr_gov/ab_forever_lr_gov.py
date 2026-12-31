#!/usr/bin/env python3
"""Controlled Matched GPU A/B Benchmark on Jetson AGX Orin:
  Comparing on EXACT same frozen checkpoint (`backup_step13200.pt`, read-only) & EXACT same token budget:
    - Arm A (`control_v45`): Reference stock SmartFast v4.5 cosine (`lr~3.08e-5`, 8K batch, `smart_mix_v1`, pinned `gamma_min=0.06`)
      (can reuse verified baseline or run matched)
    - Arm B (`forever_lr_gov_8k`): Integrated 700M Recurrent-Looped LR Governor (`K_gov=4`, Rattle SM87 CUBINs,
      online Baydin hypergradient + `smart_mix_v2` + `lambda_raw=0` + unpinned per-slot gamma clamp + live hotload test) at 8K batch (50 steps = 409,600 tokens)
    - Arm C (`forever_lr_gov_16k`): Same Integrated 700M Recurrent-Looped LR Governor + 2x larger effective batch
      (16,384 tokens/step, 25 optimizer steps = EXACT SAME 409,600 tokens!) to test noise reduction & higher stable LR!

Zero edits to live `checkpoints/latest_ckpt.pt`, `best_merged_hf`, `status.json`, or `steps.jsonl`!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
SMART_DIR = ROOT / "agy_smartfast_v42_20261231"
SMART_V2_DIR = ROOT / "agy_smartmix_v2_20261231"
V3_DIR = ROOT / "rattle_train_v3_20261230"
RELEASE_DIR = V3_DIR / "standby-fast2-4612d47ef568c85eef"
HERE = Path(__file__).resolve().parent
for _p in (HERE, SMART_DIR, V3_DIR, RELEASE_DIR, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_v3 as tv3
from bench_v3 import warmstart
from gpu_v3 import Attention, Driver, load_v4_driver, require, verify_attention
from ordered_v3 import OrderedStream
from state_v3 import P, R, Stream, load_checkpoint, restore, v2
from rattle_loopgain_driver import RattleLoopGainDriver
from smartfast_v42 import (
    SmartMixedStream,
    eval_dory_dev_v4,
    eval_masked_seqs_v4,
    loopgain_fast_microbatch,
    run_stack_v4,
    shared_eval_v4,
)
from modeling_agillm3_looped import PRELUDE_N, CORE_N

from rattle_forever_lr_driver import RattleForeverLRDriver, verify_certified_forever_gate
from forever_lr_governor import GovernorConfig, HotloadLRController, IntegratedLoopedLRGovernor

SCHEDULES = {
    "fast2": ([1, 1, 2, 4], [1, 2, 2, 6]),
    "turbo": ([1, 2, 2, 4], [1, 2, 2, 6]),
}


class CycledSmartMixedStreamV2:
    """Loads clean smart_mix_v2 (fallback v1) and cycles rows across [3, 7, 11, 15], preserving bridge rows {0, 1}."""

    def __init__(self, base_stream, smart_k: int = 1, asst_weight: float = 1.35, use_v2: bool = True, cycle: bool = True):
        self.base_stream = base_stream
        self.smart_k = smart_k
        self.asst_weight = asst_weight
        self.cycle = cycle

        v2_u32 = SMART_V2_DIR / "smart_mix_v2.u32"
        v2_msk = SMART_V2_DIR / "smart_mix_v2_mask.u8"
        if use_v2 and v2_u32.is_file() and v2_msk.is_file():
            self.mix_name = "smart_mix_v2"
            u32_path, msk_path = v2_u32, v2_msk
        else:
            self.mix_name = "smart_mix_v1"
            u32_path = SMART_DIR / "smart_mix_v1.u32"
            msk_path = SMART_DIR / "smart_mix_v1_mask.u8"

        raw_u32 = torch.fromfile(str(u32_path), shared=False, dtype=torch.int32)
        n_rows = raw_u32.numel() // 513
        self.smart_ids = raw_u32[: n_rows * 513].view(n_rows, 513).to(torch.long)
        raw_msk = torch.fromfile(str(msk_path), shared=False, dtype=torch.uint8)
        self.smart_msk = raw_msk[: n_rows * 513].view(n_rows, 513)
        self.n_smart = n_rows

    def fetch_micro4(self, step: int) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        base_data, counts = self.base_stream.fetch(step)
        seqs = base_data.reshape(16, 513).clone()
        scales = torch.ones((16, 513), dtype=torch.float32)
        k_s = self.smart_k
        if k_s > 0 and self.n_smart > 0:
            ring = [3, 7, 11, 15]
            phase = (step - 1) % 4 if self.cycle else 0
            slots = [ring[(phase + j) % 4] for j in range(k_s)] if self.cycle else [15 - j for j in range(k_s)]
            base_idx = ((step - 1) * k_s) % self.n_smart
            for j, slot in enumerate(slots):
                si = (base_idx + j) % self.n_smart
                seqs[slot] = self.smart_ids[si]
                m = self.smart_msk[si].bool()
                scales[slot] = torch.where(m, torch.full((513,), self.asst_weight), torch.ones(513))
            counts = dict(counts)
            counts["smart_mix_seqs"] = step * k_s
        return seqs.view(4, 4, 513), scales.view(4, 4, 513), counts


@torch.no_grad()
def run_full_eval(model, val, dev, chat_val, arith_val, drv, drv_v4, ks=(1, 2, 4, 6)) -> dict:
    t0 = time.monotonic()
    fw = {k: round(x, 4) for k, x in shared_eval_v4(model, val["val_fineweb_edu"], drv, drv_v4, list(ks), bs=8).items()}
    fm = {k: round(x, 4) for k, x in shared_eval_v4(model, val["val_finemath"], drv, drv_v4, list(ks), bs=8).items()}
    dory = round(eval_dory_dev_v4(model, dev, drv, drv_v4, k_core=4), 4)
    chat_nll = round(eval_masked_seqs_v4(model, chat_val, drv, drv_v4, k_core=4), 4)
    arith_nll = round(eval_masked_seqs_v4(model, arith_val, drv, drv_v4, k_core=4), 4)
    lr = model.loop_retrofit
    gammas = [round(float(torch.tanh(x).item()), 4) for x in lr.gamma_logit[:5]]
    mix_sig = [round(float(torch.sigmoid(x).item()), 4) for x in lr.mix_logit[:5]]
    comb_k4 = round(0.5 * (fw["K4"] + fm["K4"]), 4)
    comb_k6 = round(0.5 * (fw["K6"] + fm["K6"]), 4)
    return {
        "combined_hf_nll_K4": comb_k4,
        "combined_hf_nll_K6": comb_k6,
        "val_fineweb_edu_nll": fw,
        "val_finemath_nll": fm,
        "fw_gain_k4_k1": round(fw["K4"] - fw["K1"], 5),
        "fw_gain_k6_k1": round(fw["K6"] - fw["K1"], 5),
        "fm_gain_k4_k1": round(fm["K4"] - fm["K1"], 5),
        "fm_gain_k6_k1": round(fm["K6"] - fm["K1"], 5),
        "dory_dev_nll_K4": dory,
        "val_everyday_chat_nll_K4": chat_nll,
        "val_arith_heldout_nll_K4": arith_nll,
        "gammas": gammas,
        "mix_sig": mix_sig,
        "eval_s": round(time.monotonic() - t0, 2),
        "gpu_temp_c": v2.gpu_temp_c(),
    }


def collect_grad_mom_pairs(model, opt):
    trunk_pairs = []
    loop_pairs = []
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        st = opt.state.get(id(p))
        if st is None or "m" not in st:
            continue
        if n.startswith("loop_retrofit."):
            loop_pairs.append((p.grad, st["m"]))
        else:
            trunk_pairs.append((p.grad, st["m"]))
    return trunk_pairs, loop_pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "agy_plateau_break_20261231/backup_step13200.pt")
    ap.add_argument("--tokens-steps", type=int, default=48, help="Stream steps of 8,192 tokens each (48 => exact 393,216 tokens matching ab_round2)")
    ap.add_argument("--out", type=Path, default=HERE / "ab_forever_lr_gov_results.json")
    ap.add_argument("--arms", type=str, default="arm1_gov32k_purece_v2,arm2_gov16k_purece_v2")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    drv_gov = RattleForeverLRDriver(HERE / "forever_lr_gov.sm87.cubin")
    require(drv_gov.use_cubin, "Rattle ForeverLR SM87 CUBIN required")
    cert = verify_certified_forever_gate(HERE / "cert_forever_gate")
    if not cert.get("verified"):
        print(f"[WARN] Certified ARM64 gate pending: {cert}", flush=True)

    lg_dir = SMART_DIR / "rattle_loopgain"
    drv_lg = RattleLoopGainDriver(
        lg_dir / "jetson_loopgain.sm87.cubin",
        expected_sha256="6bdee575dd0b15d3266d03301dd53a59a8d12a86ffc0029efd147213ec19503f",
    )
    require(drv_lg.use_cubin, "Rattle LoopGain SM87 CUBIN required")

    model = warmstart()
    drv = Driver()
    drv_v4, vpad_fn, vunpad_fn = load_v4_driver()
    require(drv_v4 is not None and drv_v4.use_cubin, "Rattle v4 CUBIN required")
    att = Attention(drv, drv_v4=drv_v4, vpad_fn=vpad_fn, vunpad_fn=vunpad_fn)
    verify_attention(model)
    v2._block_forward_bf16_fast = att
    att.mode = "rattle_v4"

    opt = tv3.make_optimizer(model, drv)
    val = v2.build_or_load_disjoint_val(model.encode_str, model.eos_id, 512, P / "val_cache")
    dev = tv3.dev_data(model)
    chat_val = torch.load(SMART_DIR / "val_everyday_chat.pt", weights_only=False)
    arith_val = torch.load(SMART_DIR / "val_arith_heldout.pt", weights_only=False)
    base_stream = OrderedStream(Stream())

    def core_runner(m, x):
        return run_stack_v4(m, x, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=True)

    arm_specs: Dict[str, dict] = {
        "arm0_control": dict(
            desc="Stock SmartFast v4.5 cosine (lr~3.08e-5, 8K batch, smart_mix_v1, gamma_min=0.06, mono=0.55, raw=0.20)",
            use_governor=False,
            schedule="fast2",
            use_v2=False,
            cycle_smart=False,
            smart_k=2,
            grad_accum_mult=1,
            lr_trunk_init=3.08e-5,
            lr_loop_init=1.13e-4,
            lr_trunk_max=6.0e-5,
            lr_loop_max=2.2e-4,
            gamma_min=0.06,
            nudge_gamma=0.0,
            lambda_mono=0.55,
            lambda_raw=0.20,
            mono_margin=0.03,
            grad_clip=1.0,
            slew_up_pct=5.0,
        ),
        "arm1_gov32k_purece_v2": dict(
            desc="Integrated 700M Looped LR Governor (K_gov=4, SM87 CUBIN) + 32K BigBatch (4x accum) + Pure Multi-Depth CE (mono=0, raw=0) + smart_mix_v2 + live hotload",
            use_governor=True,
            schedule="turbo",
            use_v2=True,
            cycle_smart=True,
            smart_k=1,
            grad_accum_mult=4,
            lr_trunk_init=4.2e-5,
            lr_loop_init=3.0e-4,
            lr_trunk_max=9.5e-5,
            lr_loop_max=6.0e-4,
            gamma_min=0.06,
            nudge_gamma=0.0,
            lambda_mono=0.0,
            lambda_raw=0.0,
            mono_margin=0.04,
            grad_clip=1.5,
            slew_up_pct=8.0,
        ),
        "arm2_gov16k_purece_v2": dict(
            desc="Integrated 700M Looped LR Governor (K_gov=4, SM87 CUBIN) + 16K Batch (2x accum) + Pure Multi-Depth CE (mono=0, raw=0) + smart_mix_v2",
            use_governor=True,
            schedule="turbo",
            use_v2=True,
            cycle_smart=True,
            smart_k=1,
            grad_accum_mult=2,
            lr_trunk_init=3.6e-5,
            lr_loop_init=2.6e-4,
            lr_trunk_max=8.5e-5,
            lr_loop_max=5.5e-4,
            gamma_min=0.06,
            nudge_gamma=0.0,
            lambda_mono=0.0,
            lambda_raw=0.0,
            mono_margin=0.04,
            grad_clip=1.5,
            slew_up_pct=6.0,
        ),
    }

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = {
        "ckpt": str(args.ckpt),
        "stream_steps": args.tokens_steps,
        "tokens_per_arm": args.tokens_steps * 8192,
        "cubin_sha256": drv_gov.cubin_sha256,
        "cert_arm64": cert,
        "arms": {},
    }

    # Baseline eval once
    rng = random.Random(9001)
    ck = load_checkpoint(args.ckpt, opt)
    base_step, _, prior = restore(ck, opt, rng, exact=True)
    policy = prior["policy"]
    del ck
    base_stream.select(policy, base_step)
    print(f"[AB BASELINE] step={base_step} evaluating initial checkpoint...", flush=True)
    base_eval = run_full_eval(model, val, dev, chat_val, arith_val, drv, drv_v4)
    results["base_step"] = base_step
    results["baseline_eval"] = base_eval
    print(
        f"[AB BASELINE DONE] combK4={base_eval['combined_hf_nll_K4']} fwK4={base_eval['val_fineweb_edu_nll']['K4']} "
        f"fmK4={base_eval['val_finemath_nll']['K4']} chat={base_eval['val_everyday_chat_nll_K4']} "
        f"fw_g61={base_eval['fw_gain_k6_k1']:+.5f} gammas={base_eval['gammas']}",
        flush=True,
    )

    for arm_name in selected:
        spec = arm_specs[arm_name]
        print(f"\n==================== {arm_name} ====================", flush=True)
        print(spec["desc"], flush=True)

        rng = random.Random(9001)
        ck = load_checkpoint(args.ckpt, opt)
        step, _, prior = restore(ck, opt, rng, exact=True)
        policy = prior["policy"]
        del ck
        base_stream.select(policy, step)
        mixed_stream = CycledSmartMixedStreamV2(
            base_stream,
            smart_k=spec["smart_k"],
            asst_weight=1.35,
            use_v2=spec["use_v2"],
            cycle=spec["cycle_smart"],
        )

        # Clear stale positive hinge EMA momentum on gamma_logit[:5] (zero weight discontinuity!)
        if spec["use_governor"] and spec["lambda_mono"] == 0.0:
            with torch.no_grad():
                p_g = model.loop_retrofit.gamma_logit
                st_g = opt.state.get(id(p_g))
                if st_g is not None and "m" in st_g:
                    st_g["m"].data[:5].clamp_(max=0.0)

        # Gentle gamma_logit unpinning (updates BOTH weight and FP32 master, clears stale positive EMA m)
        if spec["nudge_gamma"] > 0.0:
            with torch.no_grad():
                p_g = model.loop_retrofit.gamma_logit
                target_logit = math.atanh(spec["nudge_gamma"])
                p_g.data[:5].clamp_(min=target_logit)
                st_g = opt.state.get(id(p_g))
                if st_g is not None:
                    st_g["master"].data[:5].clamp_(min=target_logit)
                    st_g["m"].data[:5].zero_()

        gov = None
        ctl = None
        tmp_ctl_dir = None
        cal_info = None
        hotload_verified = False
        if spec["use_governor"]:
            cfg = GovernorConfig(
                mode="governor",
                k_gov=4,
                win_len=16,
                lr_trunk=spec["lr_trunk_init"],
                lr_loop=spec["lr_loop_init"],
                lr_trunk_min=1.5e-5,
                lr_trunk_max=spec["lr_trunk_max"],
                lr_loop_min=6.0e-5,
                lr_loop_max=spec["lr_loop_max"],
                slew_up_pct=spec.get("slew_up_pct", 6.0),
                slew_down_pct=18.0,
                gamma_min=spec["gamma_min"],
                gamma_max=0.65,
                grad_accum_mult=spec["grad_accum_mult"],
            )
            gov = IntegratedLoopedLRGovernor(d_model=1024, win_len=16, cfg=cfg).to(model.dev)
            cal_info = gov.precalibrate(model=model, core_runner=core_runner, steps=80)
            gov.tracker.record_eval(step, base_eval["combined_hf_nll_K4"], base_eval["fw_gain_k6_k1"])
            tmp_ctl_dir = tempfile.TemporaryDirectory(prefix=f"ab-ctl-{arm_name}-")
            ctl = HotloadLRController(Path(tmp_ctl_dir.name), gov)
            ctl.publish_live(step)
            print(f"  [GOV PRECAL] {cal_info} mix={mixed_stream.mix_name}", flush=True)

        sched_odd, sched_even = SCHEDULES[spec["schedule"]]
        accum_mult = spec["grad_accum_mult"]
        total_opt_steps = args.tokens_steps // accum_mult
        stream_cursor = step

        losses: List[float] = []
        gnorms: List[float] = []
        tok_rates: List[float] = []
        lr_trace: List[dict] = []
        gov_ms_list: List[float] = []
        t_arm0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()

        mono_scale = 1.0
        for opt_idx in range(1, total_opt_steps + 1):
            t_s = time.monotonic()
            model.train()
            opt.zero_grad()

            # Test live step-boundary LR hotloading mid-run on arm1 (at opt_idx == 6 -> tune max cap & slew)
            if ctl is not None and arm_name == "arm1_gov32k_purece_v2" and opt_idx == 6:
                (Path(tmp_ctl_dir.name) / "lr_hotload.json").write_text(json.dumps({
                    "revision": gov.cfg.revision + 1,
                    "after_step": stream_cursor,
                    "set": {"lr_trunk_max": 1.0e-4, "slew_up_pct": 8.5},
                }))
            if ctl is not None:
                rcpt = ctl.poll_and_apply(stream_cursor, micro=0)
                if rcpt and rcpt.get("accepted"):
                    hotload_verified = True
                    print(f"  [LIVE HOTLOAD APPLIED] step={stream_cursor} rev={rcpt['revision']} patch={rcpt['applied']}", flush=True)

            # Set optimizer LRs
            if gov is not None:
                lr_t = gov.cfg.lr_trunk
                lr_l = gov.cfg.lr_loop
                cur_gmin = gov.cfg.gamma_min
                cur_gmax = gov.cfg.gamma_max
            else:
                mult = tv3.training_multiplier(stream_cursor)
                lr_t = mult * 6.0e-5
                lr_l = mult * 2.0e-4
                cur_gmin = spec["gamma_min"]
                cur_gmax = 0.65

            opt.param_groups[0]["lr"] = lr_t
            opt.param_groups[1]["lr"] = lr_t
            opt.param_groups[2]["lr"] = lr_l

            step_loss_sum = 0.0
            direct_scale = 1.0 / float(4 * accum_mult)
            for am in range(accum_mult):
                stream_cursor += 1
                batches, scales, _ = mixed_stream.fetch_micro4(stream_cursor)
                batches = batches.to(model.dev)
                scales = scales.to(model.dev)
                k_list = sched_odd if (stream_cursor % 2 == 1) else sched_even
                for m_idx, k_max in enumerate(k_list):
                    loss_m, _ = loopgain_fast_microbatch(
                        model, batches[m_idx], scales[m_idx], drv_v4, k_max,
                        lambda_mono=spec["lambda_mono"] * mono_scale,
                        lambda_raw=spec["lambda_raw"],
                        mono_margin=spec["mono_margin"],
                        include_raw=(spec["lambda_raw"] > 0.0),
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

            # Measure real Baydin hypergradient cosine alignment BEFORE opt.step() via SM87 CUBIN!
            cos_t = cos_l = 0.0
            if gov is not None:
                tp, lp = collect_grad_mom_pairs(model, opt)
                cos_t, _, _ = drv_gov.grad_mom_cosine(tp)
                cos_l, _, _ = drv_gov.grad_mom_cosine(lp)

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), spec["grad_clip"]).item())
            opt.step()

            # Clamp loop gates via Rattle SM87 per-slot CUBIN
            with torch.no_grad():
                p_g = model.loop_retrofit.gamma_logit
                st_g = opt.state.get(id(p_g))
                if st_g is not None and "master" in st_g:
                    lo_t = torch.full((5,), math.atanh(cur_gmin), device=model.dev, dtype=torch.float32)
                    hi_t = torch.full((5,), math.atanh(cur_gmax), device=model.dev, dtype=torch.float32)
                    drv_gov.per_slot_gamma_clamp_master_bf16(st_g["master"].data, p_g.data, lo_t, hi_t, n=5)
                gammas_now = [round(float(torch.tanh(x).item()), 4) for x in p_g[:5]]

            # Run Integrated 700M Recurrent-Looped LR Governor for next step!
            gov_info = None
            if gov is not None:
                gov_info = gov.step_govern(
                    model=model,
                    step=stream_cursor,
                    loss=avg_loss,
                    grad_norm=gn,
                    cos_trunk=cos_t,
                    cos_loop=cos_l,
                    gammas=gammas_now,
                    drv_gov=drv_gov,
                    core_runner=core_runner,
                )
                mono_scale = gov_info["mono_scale"]
                gov_ms_list.append(gov_info["gov_ms"])
                if ctl is not None and opt_idx % 5 == 0:
                    ctl.publish_live(stream_cursor, gov_info)

            dt_s = time.monotonic() - t_s
            tok_s = (8192.0 * accum_mult) / max(1e-6, dt_s)
            losses.append(avg_loss)
            gnorms.append(gn)
            tok_rates.append(tok_s)
            lr_trace.append({
                "opt_idx": opt_idx,
                "stream_step": stream_cursor,
                "lr_trunk": round(lr_t, 8),
                "lr_loop": round(lr_l, 8),
                "loss": round(avg_loss, 4),
                "gn": round(gn, 3),
                "cos_t": round(cos_t, 4),
                "cos_l": round(cos_l, 4),
                "gammas": gammas_now,
            })
            if opt_idx in (1, total_opt_steps) or opt_idx % max(1, total_opt_steps // 4) == 0:
                extra = f" cosT={cos_t:+.3f} cosL={cos_l:+.3f} gov={gov_info['gov_ms']:.1f}ms" if gov_info else ""
                print(
                    f"  [{arm_name} {opt_idx:02d}/{total_opt_steps}] sstep={stream_cursor} lr={lr_t:.2e}/{lr_l:.2e} "
                    f"loss={avg_loss:.4f} gn={gn:.3f} tok/s={tok_s:.1f} gammas={gammas_now}{extra}",
                    flush=True,
                )

        train_s = time.monotonic() - t_arm0
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        ev = run_full_eval(model, val, dev, chat_val, arith_val, drv, drv_v4)
        if tmp_ctl_dir is not None:
            tmp_ctl_dir.cleanup()

        delta = {
            "combined_hf_nll_K4": round(ev["combined_hf_nll_K4"] - base_eval["combined_hf_nll_K4"], 5),
            "combined_hf_nll_K6": round(ev["combined_hf_nll_K6"] - base_eval["combined_hf_nll_K6"], 5),
            "fw_K4": round(ev["val_fineweb_edu_nll"]["K4"] - base_eval["val_fineweb_edu_nll"]["K4"], 5),
            "fm_K4": round(ev["val_finemath_nll"]["K4"] - base_eval["val_finemath_nll"]["K4"], 5),
            "dory_K4": round(ev["dory_dev_nll_K4"] - base_eval["dory_dev_nll_K4"], 5),
            "chat_K4": round(ev["val_everyday_chat_nll_K4"] - base_eval["val_everyday_chat_nll_K4"], 5),
            "arith_K4": round(ev["val_arith_heldout_nll_K4"] - base_eval["val_arith_heldout_nll_K4"], 5),
            "fw_gain_k6_k1_delta": round(ev["fw_gain_k6_k1"] - base_eval["fw_gain_k6_k1"], 5),
            "fm_gain_k6_k1_delta": round(ev["fm_gain_k6_k1"] - base_eval["fm_gain_k6_k1"], 5),
        }
        med_tok = sorted(tok_rates)[len(tok_rates) // 2]
        results["arms"][arm_name] = {
            "spec": spec,
            "mix_used": mixed_stream.mix_name,
            "opt_steps": total_opt_steps,
            "end_stream_step": stream_cursor,
            "train_s": round(train_s, 2),
            "median_tok_s": round(med_tok, 1),
            "mean_gov_ms": round(sum(gov_ms_list) / len(gov_ms_list), 2) if gov_ms_list else 0.0,
            "peak_gb": round(peak_gb, 2),
            "hotload_verified": hotload_verified,
            "precalibration": cal_info,
            "eval": ev,
            "delta_vs_base": delta,
            "lr_trace_summary": {
                "start_lr_trunk": lr_trace[0]["lr_trunk"],
                "end_lr_trunk": lr_trace[-1]["lr_trunk"],
                "min_lr_trunk": min(r["lr_trunk"] for r in lr_trace),
                "max_lr_trunk": max(r["lr_trunk"] for r in lr_trace),
                "start_lr_loop": lr_trace[0]["lr_loop"],
                "end_lr_loop": lr_trace[-1]["lr_loop"],
                "mean_cos_t": round(sum(r["cos_t"] for r in lr_trace) / len(lr_trace), 4),
                "mean_cos_l": round(sum(r["cos_l"] for r in lr_trace) / len(lr_trace), 4),
            },
            "lr_trace": lr_trace,
        }
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"[ARM DONE {arm_name}] combK4={ev['combined_hf_nll_K4']} (d={delta['combined_hf_nll_K4']:+.5f}) | "
            f"fwK4={ev['val_fineweb_edu_nll']['K4']} (d={delta['fw_K4']:+.5f}) | "
            f"fmK4={ev['val_finemath_nll']['K4']} (d={delta['fm_K4']:+.5f}) | "
            f"chat={ev['val_everyday_chat_nll_K4']} (d={delta['chat_K4']:+.5f}) | "
            f"fw_g61={ev['fw_gain_k6_k1']:+.5f} fm_g61={ev['fm_gain_k6_k1']:+.5f} | "
            f"gammas={ev['gammas']} | med_tok/s={med_tok:.1f} gov_ms={results['arms'][arm_name]['mean_gov_ms']}",
            flush=True,
        )

    print("\n=== ALL ARMS COMPLETE ===", flush=True)
    print(f"Saved receipt to {args.out}", flush=True)


if __name__ == "__main__":
    main()
