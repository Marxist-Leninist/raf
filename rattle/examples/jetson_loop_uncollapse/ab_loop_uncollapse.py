#!/usr/bin/env python3
"""Controlled matched 48-stream-step GPU A/B for AGILLM-3 700M Loop-Uncollapse Fix.

Matched 1:1 to ab_plateau_break (arm0_control) and ab_round2_noisefloor (arm3/arm4/arm5):
  - Exact same backup_step13200.pt checkpoint, exact 48 stream steps (13201..13248, 393,216 tok),
    exact CycledSmartMixedStream data, exact fast2 depth schedule + bptt_window=2 (~1,750 tok/s).
  - Separates scalar gate logits (gamma_logit, mix_logit) into a dedicated lr_gates group after
    restore (and re-merges back to exact 3-group ABI) so ln_rec/loop_cond_up stay at safe lr_loop.
  - Compares 3 clean arms:
      1. arm_u1_8k_seqmono  : 8K stock cosine lr + seq-mean mono(0.55) + projected clamp
      2. arm_u2_32k_seqmono : 32K BigBatch (lr=3.1e-5, 1:1 w/ arm3) + seq-mean mono(0.55) + projected clamp
      3. arm_u3_32k_purece  : 32K BigBatch (lr=3.1e-5, 1:1 w/ arm3) + pure CE (mono=0.0) + projected clamp
"""
from __future__ import annotations
import argparse, gc, json, math, random, statistics, sys, time
from pathlib import Path
from typing import Dict, List
import torch

ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
SMART_DIR = ROOT / "agy_smartfast_v42_20261231"
V3_DIR = ROOT / "rattle_train_v3_20261230"
PLATEAU_DIR = ROOT / "agy_plateau_break_20261231"
THIS_DIR = Path(__file__).resolve().parent
for p in (THIS_DIR, PLATEAU_DIR, SMART_DIR, V3_DIR, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import train_v3 as tv3
from bench_v3 import warmstart
from gpu_v3 import Attention, Driver, load_v4_driver, require, verify_attention
from ordered_v3 import OrderedStream
from state_v3 import P, Stream, load_checkpoint, restore, v2
from smartfast_v42 import eval_dory_dev_v4, eval_masked_seqs_v4, shared_eval_v4
from ab_plateau_break import CycledSmartMixedStream, SCHEDULES as _BASE_SCHEDULES
SCHEDULES = {**_BASE_SCHEDULES, "deep2": ([1, 2, 4, 6], [1, 2, 4, 6]), "fast2_k6": ([1, 1, 2, 6], [1, 2, 4, 6])}
from rattle_uncollapse_driver import RattleUncollapseDriver
from smartmix_v3_stream import CycledSmartMixV3Stream
from loop_uncollapse import (
    clear_stale_loop_momentum,
    merge_loop_gate_group,
    projected_clamp_loop_gates,
    seqmono_loop_microbatch,
    split_loop_gate_group,
)


@torch.no_grad()
def full_eval_all_k(model, val, dev, chat_val, arith_val, drv, drv_v4, ks=(1, 2, 3, 4, 5, 6)) -> dict:
    t0 = time.monotonic()
    fw = {k: round(x, 4) for k, x in shared_eval_v4(model, val["val_fineweb_edu"], drv, drv_v4, list(ks), bs=8).items()}
    fm = {k: round(x, 4) for k, x in shared_eval_v4(model, val["val_finemath"], drv, drv_v4, list(ks), bs=8).items()}
    dory = round(eval_dory_dev_v4(model, dev, drv, drv_v4, k_core=4), 4)
    chat = round(eval_masked_seqs_v4(model, chat_val, drv, drv_v4, k_core=4), 4)
    arith = round(eval_masked_seqs_v4(model, arith_val, drv, drv_v4, k_core=4), 4)
    lr = model.loop_retrofit
    gammas = [round(float(torch.tanh(x).item()), 4) for x in lr.gamma_logit[:5]]
    mix_sig = [round(float(torch.sigmoid(x).item()), 4) for x in lr.mix_logit[:5]]
    fw_mono = all(fw[f"K{k+1}"] <= fw[f"K{k}"] + 1e-6 for k in range(1, 6))
    fm_mono = all(fm[f"K{k+1}"] <= fm[f"K{k}"] + 1e-6 for k in range(1, 6))
    return {
        "combined_hf_nll_K4": round(0.5 * (fw["K4"] + fm["K4"]), 4),
        "combined_hf_nll_K6": round(0.5 * (fw["K6"] + fm["K6"]), 4),
        "val_fineweb_edu_nll": fw,
        "val_finemath_nll": fm,
        "fw_gain_k4_k1": round(fw["K4"] - fw["K1"], 5),
        "fw_gain_k6_k1": round(fw["K6"] - fw["K1"], 5),
        "fm_gain_k4_k1": round(fm["K4"] - fm["K1"], 5),
        "fm_gain_k6_k1": round(fm["K6"] - fm["K1"], 5),
        "fw_monotone_k1_k6": fw_mono,
        "fm_monotone_k1_k6": fm_mono,
        "dory_dev_nll_K4": dory,
        "val_everyday_chat_nll_K4": chat,
        "val_arith_heldout_nll_K4": arith,
        "gammas": gammas,
        "mix_sig": mix_sig,
        "eval_s": round(time.monotonic() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=PLATEAU_DIR / "backup_step13200.pt")
    ap.add_argument("--stream-steps", type=int, default=48)
    ap.add_argument("--arms", default="arm_u1_8k_seqmono,arm_u2_32k_seqmono,arm_u3_32k_purece")
    ap.add_argument("--out", type=Path, default=THIS_DIR / "ab_uncollapse_results.json")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = warmstart()
    drv = Driver()
    drv_v4, vpad_fn, vunpad_fn = load_v4_driver()
    require(drv_v4 is not None and drv_v4.use_cubin, "Rattle v4 CUBIN required")
    att = Attention(drv, drv_v4=drv_v4, vpad_fn=vpad_fn, vunpad_fn=vunpad_fn)
    verify_attention(model)
    v2._block_forward_bf16_fast = att
    att.mode = "rattle_v4"

    drv_uc = RattleUncollapseDriver(THIS_DIR / "rattle_uncollapse_sm87.cubin")
    opt = tv3.make_optimizer(model, drv)
    val = v2.build_or_load_disjoint_val(model.encode_str, model.eos_id, 512, P / "val_cache")
    dev = tv3.dev_data(model)
    chat_val = torch.load(SMART_DIR / "val_everyday_chat.pt", weights_only=False)
    arith_val = torch.load(SMART_DIR / "val_arith_heldout.pt", weights_only=False)
    base_stream = OrderedStream(Stream())

    arm_specs: Dict[str, dict] = {
        "arm_u1_8k_seqmono": dict(
            desc="Stock 8K + stock cosine lr (~3.08e-5) + lr_loop=2e-4 + lr_gates=6e-4 + seq-mean mono(0.55) + bptt2 + projected clamp",
            outer_accum=1, use_fixed_lr=False, lr_trunk_base=0.00006, lr_loop=0.00020, lr_gates=0.00060,
            schedule="fast2", lambda_seq_mono=0.55, mono_margin=0.03, bptt_window=2,
            smart_k=1, cycle_smart=True, asst_weight=1.35, grad_clip=2.0, gamma_min=0.06, gamma_max=0.65,
        ),
        "arm_u2_32k_seqmono": dict(
            desc="4x BigBatch 32K (12 upd) + lr_trunk=3.1e-5 + lr_loop=3e-4 + lr_gates=2.5e-3 + seq-mean mono(0.55) + bptt2 + projected clamp",
            outer_accum=4, use_fixed_lr=True, lr_trunk_base=0.000031, lr_loop=0.00028, lr_gates=0.00250,
            schedule="fast2", lambda_seq_mono=0.55, mono_margin=0.03, bptt_window=2,
            smart_k=1, cycle_smart=True, asst_weight=1.35, grad_clip=2.0, gamma_min=0.06, gamma_max=0.65,
        ),
        "arm_u3_32k_purece": dict(
            desc="4x BigBatch 32K (12 upd) + lr_trunk=3.1e-5 + lr_loop=3e-4 + lr_gates=2.5e-3 + pure CE (mono=0.0) + bptt2 + projected clamp",
            outer_accum=4, use_fixed_lr=True, lr_trunk_base=0.000031, lr_loop=0.00028, lr_gates=0.00250,
            schedule="fast2", lambda_seq_mono=0.0, mono_margin=0.03, bptt_window=2,
            smart_k=1, cycle_smart=True, asst_weight=1.35, grad_clip=2.0, gamma_min=0.06, gamma_max=0.65,
        ),
        "arm_u4_32k_deep_purece": dict(
            desc="4x BigBatch 32K (12 upd) + lr_trunk=3.1e-5 + lr_loop=2.8e-4 + lr_gates=2.5e-3 + pure CE (mono=0.0) + deep2 [1,2,4,6] + bptt2 + projected clamp",
            outer_accum=4, use_fixed_lr=True, lr_trunk_base=0.000031, lr_loop=0.00028, lr_gates=0.00250,
            schedule="deep2", lambda_seq_mono=0.0, mono_margin=0.03, bptt_window=2,
            smart_k=1, cycle_smart=True, asst_weight=1.35, grad_clip=2.0, gamma_min=0.06, gamma_max=0.65,
        ),
        "arm_u5_32k_sm87_v3chat": dict(
            desc="v4.6.2 cand A: 32K (lr=3.1e-5) + SM87 CUBIN seq-mean mono(0.55) + clean smart_mix_v3 (1/16, u=0.25, a=1.80) + fast2 + bptt2",
            outer_accum=4, use_fixed_lr=True, lr_trunk_base=0.000031, lr_loop=0.00028, lr_gates=0.00250,
            schedule="fast2", lambda_seq_mono=0.55, mono_margin=0.03, bptt_window=2,
            smart_k=1, cycle_smart=True, smart_mix_ver=3, user_weight=0.25, asst_weight=1.80,
            grad_clip=2.0, gamma_min=0.06, gamma_max=0.65, use_sm87_uc=True,
        ),
        "arm_u6_32k_sm87_v3chat_fast2k6": dict(
            desc="v4.6.2 cand B: 32K (lr=3.1e-5) + SM87 CUBIN seq-mean mono(0.55) + clean smart_mix_v3 (1/16, u=0.25, a=1.80) + fast2_k6 [1,1,2,6]/[1,2,4,6] + bptt2",
            outer_accum=4, use_fixed_lr=True, lr_trunk_base=0.000031, lr_loop=0.00028, lr_gates=0.00250,
            schedule="fast2_k6", lambda_seq_mono=0.55, mono_margin=0.03, bptt_window=2,
            smart_k=1, cycle_smart=True, smart_mix_ver=3, user_weight=0.25, asst_weight=1.80,
            grad_clip=2.0, gamma_min=0.06, gamma_max=0.65, use_sm87_uc=True,
        ),
    }

    rng = random.Random(9001)
    ck = load_checkpoint(args.ckpt, opt)
    base_step, _, prior = restore(ck, opt, rng, exact=True)
    del ck
    base_sd_keys = sorted(model.state_dict().keys())
    cached_base = None
    if args.out.exists():
        try:
            _p = json.loads(args.out.read_text())
            if _p.get("base_step") == base_step and "baseline" in _p:
                cached_base = _p["baseline"]
        except Exception:
            pass
    if cached_base is not None:
        base_eval = cached_base
        print(f"[UNCOLLAPSE AB] Reusing exact baseline step={base_step} from {args.out}", flush=True)
    else:
        print(f"[UNCOLLAPSE AB] Evaluating baseline step={base_step} K=1..6 (state_dict_tensors={len(base_sd_keys)})...", flush=True)
        base_eval = full_eval_all_k(model, val, dev, chat_val, arith_val, drv, drv_v4)
    print(
        f"[BASELINE] combK4={base_eval['combined_hf_nll_K4']} combK6={base_eval['combined_hf_nll_K6']} "
        f"fw_g61={base_eval['fw_gain_k6_k1']:+.5f} fm_g61={base_eval['fm_gain_k6_k1']:+.5f} "
        f"gammas={base_eval['gammas']} mix={base_eval['mix_sig']}", flush=True,
    )
    prev_arms = {}
    if args.out.exists():
        try:
            prev = json.loads(args.out.read_text())
            if prev.get("base_step") == base_step and prev.get("stream_steps") == args.stream_steps:
                prev_arms = prev.get("arms", {})
        except Exception:
            pass
    results = {
        "ckpt": str(args.ckpt), "base_step": base_step, "stream_steps": args.stream_steps,
        "state_dict_tensors": len(base_sd_keys), "baseline": base_eval, "arms": prev_arms,
    }

    for arm_name in [a.strip() for a in args.arms.split(",") if a.strip()]:
        spec = arm_specs[arm_name]
        print(f"\n==================== {arm_name} ====================\n{spec['desc']}", flush=True)
        merge_loop_gate_group(opt)
        rng = random.Random(9001)
        gc.collect(); torch.cuda.empty_cache()
        ck = load_checkpoint(args.ckpt, opt)
        step, _, prior = restore(ck, opt, rng, exact=True)
        policy = prior["policy"]; del ck; gc.collect()
        base_stream.select(policy, step)
        if spec.get("smart_mix_ver", 1) == 3:
            mixed_stream = CycledSmartMixV3Stream(
                base_stream, smart_seqs_per_step=spec["smart_k"],
                user_weight=spec.get("user_weight", 0.25), asst_weight=spec["asst_weight"], cycle=spec["cycle_smart"],
            )
        else:
            mixed_stream = CycledSmartMixedStream(
                base_stream, SMART_DIR, smart_seqs_per_step=spec["smart_k"],
                asst_weight=spec["asst_weight"], cycle=spec["cycle_smart"],
            )
        uc_drv = drv_uc if spec.get("use_sm87_uc", False) else None
        uc_launches_start = uc_drv.total_launches if uc_drv is not None else 0
        clear_stale_loop_momentum(model, opt)
        split_loop_gate_group(model, opt, lr_gates=spec["lr_gates"])
        sched_odd, sched_even = SCHEDULES[spec["schedule"]]
        oa = spec["outer_accum"]; n_upd = args.stream_steps // oa; dscale = 0.25 / float(oa)
        torch.cuda.reset_peak_memory_stats()
        toks_list: List[float] = []
        t_arm0 = time.monotonic(); s_step = step
        for upd in range(1, n_upd + 1):
            t0 = time.monotonic(); model.train(); opt.zero_grad(); opt.fused = True
            lr_tr = spec["lr_trunk_base"] if spec["use_fixed_lr"] else (tv3.training_multiplier(s_step) * policy["lr_scale"] * spec["lr_trunk_base"])
            opt.param_groups[0]["lr"] = lr_tr
            opt.param_groups[1]["lr"] = lr_tr
            opt.param_groups[2]["lr"] = spec["lr_loop"]
            opt.param_groups[3]["lr"] = spec["lr_gates"]
            mb_losses = []
            for _a in range(oa):
                s_step += 1
                batches, scales, _ = mixed_stream.fetch_micro4(s_step)
                batches = batches.to(model.dev, non_blocking=True); scales = scales.to(model.dev, non_blocking=True)
                ks_step = sched_even if (s_step % 2 == 0) else sched_odd
                for mb_idx in range(4):
                    loss, _ = seqmono_loop_microbatch(
                        model, batches[mb_idx], scales[mb_idx], drv_v4,
                        k_max=ks_step[mb_idx], lambda_seq_mono=spec["lambda_seq_mono"],
                        mono_margin=spec["mono_margin"], direct_grad_scale=dscale,
                        use_bias_relu=True, bptt_window=spec["bptt_window"], drv_uc=uc_drv,
                    )
                    mb_losses.append(loss.detach()); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], spec["grad_clip"], error_if_nonfinite=True)
            require(math.isfinite(float(gn.item())), f"nonfinite grad in {arm_name}")
            opt.step()
            projected_clamp_loop_gates(model, gamma_min=spec["gamma_min"], gamma_max=spec["gamma_max"], opt=opt, drv_uc=uc_drv)
            torch.cuda.synchronize()
            if (v2.gpu_temp_c() or 0) >= 91.0:
                time.sleep(3.0)
            toks_s = (8192.0 * oa) / max(1e-3, time.monotonic() - t0); toks_list.append(toks_s)
            if upd == 1 or upd % max(1, n_upd // 4) == 0 or upd == n_upd:
                gm = [round(float(torch.tanh(x).item()), 4) for x in model.loop_retrofit.gamma_logit[:5]]
                mx = [round(float(torch.sigmoid(x).item()), 4) for x in model.loop_retrofit.mix_logit[:5]]
                print(f"  [{arm_name} upd {upd:02d}/{n_upd:02d}] s={s_step} lr={lr_tr:.2e} loss={float(torch.stack(mb_losses).sum()):.4f} gn={float(gn):.3f} tok/s={toks_s:.1f} temp={v2.gpu_temp_c()}C gammas={gm} mix={mx}", flush=True)
        merge_loop_gate_group(opt)
        schema_ok = (sorted(model.state_dict().keys()) == base_sd_keys) and (len(opt.param_groups) == 3)
        ev = full_eval_all_k(model, val, dev, chat_val, arith_val, drv, drv_v4)
        st_g = opt.state.get(id(model.loop_retrofit.gamma_logit), {})
        m_g = [round(float(x), 6) for x in st_g["m"][:5].float().tolist()] if "m" in st_g else []
        d4 = round(ev["combined_hf_nll_K4"] - base_eval["combined_hf_nll_K4"], 5)
        d6 = round(ev["combined_hf_nll_K6"] - base_eval["combined_hf_nll_K6"], 5)
        results["arms"][arm_name] = {
            "spec": spec, "train_s": round(time.monotonic() - t_arm0, 1),
            "median_tok_s": round(statistics.median(toks_list), 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            "schema_abi_ok": schema_ok, "sm87_uc_launches": (uc_drv.total_launches - uc_launches_start if uc_drv is not None else 0), "gamma_m": m_g, "eval": ev, "delta_combK4": d4, "delta_combK6": d6,
        }
        print(
            f"[ARM DONE {arm_name}] combK4={ev['combined_hf_nll_K4']} (d={d4:+.5f}) | combK6={ev['combined_hf_nll_K6']} (d={d6:+.5f}) | "
            f"fw_g61={ev['fw_gain_k6_k1']:+.5f} fm_g61={ev['fm_gain_k6_k1']:+.5f} | dory={ev['dory_dev_nll_K4']} chat={ev['val_everyday_chat_nll_K4']} arith={ev['val_arith_heldout_nll_K4']} | "
            f"gammas={ev['gammas']} mix={ev['mix_sig']} m={m_g} | med_tok/s={results['arms'][arm_name]['median_tok_s']} | vram={results['arms'][arm_name]['peak_vram_gb']}GB | schema_ok={schema_ok}",
            flush=True,
        )
        args.out.write_text(json.dumps(results, indent=2))
    print(f"\n=== ALL UNCOLLAPSE ARMS COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
