#!/usr/bin/env python3
"""Matched 48-stream-step (393,216 tok) GPU A/B for SF46.3 Integrated 700M Recurrent-Looped Forever-Training LR Governor.

Exact 1:1 comparison against arm_u5_32k_sm87_v3chat (combK4=4.1346, chat=3.1724) from backup_step13200.pt.
Only difference: AGILLM-3 700M's OWN 12-layer recurrent core (blocks[8..19] + loop_retrofit, K_gov=4)
governs (lr_trunk, lr_loop, lr_gates, mono_scale) online via Baydin hypergradient cos(g_t, m_{t-1})
+ Rattle SM87 forever_lr_gov.sm87.cubin + HotloadLRController.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
UNCOL_DIR = Path(__file__).resolve().parent
FOREVER_GOV_DIR = ROOT / "agy_forever_lr_gov_20261231"
SMART_DIR = ROOT / "agy_smartfast_v42_20261231"
V3_DIR = ROOT / "rattle_train_v3_20261230"
RELEASE_DIR = V3_DIR / "standby-fast2-4612d47ef568c85eef"
for _p in (UNCOL_DIR, FOREVER_GOV_DIR, SMART_DIR, V3_DIR, RELEASE_DIR, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_v3 as tv3
from bench_v3 import warmstart
from gpu_v3 import Attention, Driver, load_v4_driver
from ordered_v3 import OrderedStream
from state_v3 import P, Stream, load_checkpoint, restore, v2
from smartfast_v42 import CORE_N, PRELUDE_N, run_stack_v4
from ab_loop_uncollapse import full_eval_all_k
from loop_uncollapse import (
    clear_stale_loop_momentum,
    merge_loop_gate_group,
    projected_clamp_loop_gates,
    seqmono_loop_microbatch,
    split_loop_gate_group,
)
from rattle_uncollapse_driver import RattleUncollapseDriver
from smartmix_v3_stream import CycledSmartMixV3Stream
from forever_lr_governor import GovernorConfig, HotloadLRController, IntegratedLoopedLRGovernor
from rattle_forever_lr_driver import RattleForeverLRDriver
from train_v463_sm87_uncollapsed_lrgov import collect_grad_mom_pairs_v463


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "agy_plateau_break_20261231/backup_step13200.pt")
    ap.add_argument("--stream-steps", type=int, default=48)
    ap.add_argument("--out", type=Path, default=UNCOL_DIR / "ab_uncollapse_results.json")
    ap.add_argument("--arm-name", default="arm_u7_32k_sm87_v3chat_lrgov")
    ap.add_argument("--k-gov", type=int, default=4)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    drv_uc = RattleUncollapseDriver()
    assert drv_uc.cubin_sha256, "Rattle Uncollapse SM87 CUBIN required"
    drv_gov = RattleForeverLRDriver(FOREVER_GOV_DIR / "forever_lr_gov.sm87.cubin")
    assert drv_gov.use_cubin, "Rattle ForeverLR SM87 CUBIN required"

    base_stream = OrderedStream(Stream())
    model = warmstart()
    drv = Driver()
    drv_v4, vpad_fn, vunpad_fn = load_v4_driver()
    assert drv_v4 is not None and drv_v4.use_cubin
    att = Attention(drv, drv_v4=drv_v4, vpad_fn=vpad_fn, vunpad_fn=vunpad_fn)
    opt = tv3.make_optimizer(model, drv)

    val = v2.build_or_load_disjoint_val(model.encode_str, model.eos_id, 512, P / "val_cache")
    dev = tv3.dev_data(model)
    chat_val = torch.load(SMART_DIR / "val_everyday_chat.pt", weights_only=False)
    arith_val = torch.load(SMART_DIR / "val_arith_heldout.pt", weights_only=False)

    results = json.loads(args.out.read_text(encoding="utf-8"))
    base_eval = results["baseline"]
    expected_tensors = int(results["state_dict_tensors"])

    rng = random.Random(9001)
    ck = load_checkpoint(args.ckpt, opt)
    step, _, _ = restore(ck, opt, rng, exact=True)
    del ck

    clear_stale_loop_momentum(model, opt)
    base_gate_lr = 2.5e-3
    base_loop_lr = 2.8e-4
    split_loop_gate_group(model, opt, lr_gates=base_gate_lr)

    gov_cfg = GovernorConfig(
        mode="governor",
        k_gov=args.k_gov,
        win_len=16,
        lr_trunk=3.1e-5,
        lr_loop=base_loop_lr,
        lr_trunk_min=1.2e-5,
        lr_trunk_max=6.5e-5,
        lr_loop_min=8.0e-5,
        lr_loop_max=6.0e-4,
        slew_up_pct=5.0,
        slew_down_pct=15.0,
        gamma_min=0.06,
        gamma_max=0.65,
        grad_accum_mult=4,
        bridge_min_cos=0.015,
    )
    gov = IntegratedLoopedLRGovernor(d_model=1024, win_len=16, cfg=gov_cfg).to(model.dev)

    def core_runner(m, x):
        return run_stack_v4(m, x, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=True)

    cal = gov.precalibrate(model=model, core_runner=core_runner, steps=80)
    print(f"[PRECAL] {cal}", flush=True)

    mixed_stream = CycledSmartMixV3Stream(
        base_stream, smart_seqs_per_step=1, user_weight=0.25, asst_weight=1.80, cycle=True
    )

    sched_odd, sched_even = ([1, 1, 2, 4], [1, 2, 2, 6])
    outer_accum = 4
    n_updates = args.stream_steps // outer_accum
    mono_scale = 1.0

    att.sdpa_calls = 0
    drv_uc.total_launches = 0
    drv_gov.total_launches = 0
    torch.cuda.reset_peak_memory_stats()

    t_arm = time.monotonic()
    tok_s_list = []
    lr_trace = []

    print(f"\n==================== {args.arm_name} ====================", flush=True)
    print("v4.6.3: 32K + Integrated 700M Recurrent-Core LR Governor (K_gov=4) + SM87 ForeverLR & Uncollapse CUBINs + SmartMix-v3 (1/16)", flush=True)

    for upd in range(1, n_updates + 1):
        t0 = time.monotonic()
        opt.zero_grad()
        lr_t = float(gov.cfg.lr_trunk)
        lr_l = float(gov.cfg.lr_loop)
        lr_g = max(4.0e-4, min(3.0e-3, base_gate_lr * (lr_l / base_loop_lr)))
        opt.param_groups[0]["lr"] = lr_t
        opt.param_groups[1]["lr"] = lr_t
        opt.param_groups[2]["lr"] = lr_l
        opt.param_groups[3]["lr"] = lr_g

        upd_loss = 0.0
        for _ in range(outer_accum):
            next_step = step + 1
            batches, scales, _ = mixed_stream.fetch_micro4(next_step)
            batches = batches.to(model.dev, non_blocking=True)
            scales = scales.to(model.dev, non_blocking=True)
            ks_step = sched_even if (next_step % 2 == 0) else sched_odd
            for mb_idx in range(4):
                km = ks_step[mb_idx]
                loss, _dn = seqmono_loop_microbatch(
                    model, batches[mb_idx], scales[mb_idx], drv_v4,
                    k_max=km, lambda_seq_mono=0.55 * mono_scale, mono_margin=0.03,
                    direct_grad_scale=0.25, use_bias_relu=True, bptt_window=2, drv_uc=drv_uc,
                )
                upd_loss += 0.25 * float(_dn[f"k{km}"])
                loss.backward()
            step = next_step

        inv_s = 1.0 / float(outer_accum)
        for g in opt.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    p.grad.mul_(inv_s)
        upd_loss *= inv_s

        tp, lp = collect_grad_mom_pairs_v463(opt)
        cos_t, _, _ = drv_gov.grad_mom_cosine(tp)
        cos_l, _, _ = drv_gov.grad_mom_cosine(lp)

        gn = float(torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"] if p.grad is not None],
            2.0, error_if_nonfinite=True,
        ).float().item())
        opt.step()
        opt.step_count = step
        projected_clamp_loop_gates(model, gamma_min=0.06, gamma_max=0.65, opt=opt, drv_uc=drv_uc)

        gammas_now = [round(float(torch.tanh(x).item()), 4) for x in model.loop_retrofit.gamma_logit[:5]]
        last_gov = gov.step_govern(
            model=model, step=step, loss=upd_loss, grad_norm=gn,
            cos_trunk=cos_t, cos_loop=cos_l, gammas=gammas_now,
            drv_gov=drv_gov, core_runner=core_runner,
        )
        mono_scale = float(last_gov["mono_scale"])
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        tok_s = (8192.0 * outer_accum) / max(1e-6, dt)
        tok_s_list.append(tok_s)
        lr_trace.append({
            "upd": upd, "step": step,
            "lr_t_used": round(lr_t, 8), "lr_t_next": round(last_gov["lr_trunk"], 8),
            "lr_l_next": round(last_gov["lr_loop"], 8),
            "cos_t": last_gov["cos_trunk"], "cos_l": last_gov["cos_loop"],
            "mono_scale": last_gov["mono_scale"], "gov_ms": last_gov["gov_ms"],
        })
        if upd in (1, 3, 6, 9, 12):
            mix_now = [round(float(torch.sigmoid(x).item()), 4) for x in model.loop_retrofit.mix_logit[:5]]
            print(
                f"  [{args.arm_name} upd {upd:02d}/{n_updates}] s={step} lr={lr_t:.2e}->{last_gov['lr_trunk']:.2e} "
                f"cos={cos_t:+.3f}/{cos_l:+.3f} gov={last_gov['gov_ms']:.1f}ms loss={upd_loss:.4f} gn={gn:.3f} "
                f"tok/s={tok_s:.1f} temp={v2.gpu_temp_c():.1f}C gammas={gammas_now} mix={mix_now}",
                flush=True,
            )

    train_s = time.monotonic() - t_arm
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    merge_loop_gate_group(opt)
    schema_abi_ok = (len(opt.param_groups) == 3) and (len(model.state_dict()) == expected_tensors)
    st_exp = gov.export_state()
    gov2 = IntegratedLoopedLRGovernor(d_model=1024, win_len=16, cfg=GovernorConfig()).to(model.dev)
    gov2.load_exported_state(st_exp)
    sidecar_ok = (abs(gov2.cfg.lr_trunk - gov.cfg.lr_trunk) < 1e-12) and (gov2.meta_updates == gov.meta_updates)

    with tempfile.TemporaryDirectory(prefix="v463-hotload-test-") as td:
        ctl = HotloadLRController(Path(td), gov2)
        ctl.publish_live(step)
        (Path(td) / "lr_hotload.json").write_text(json.dumps({
            "revision": gov2.cfg.revision + 1, "after_step": step,
            "set": {"mode": "manual", "lr_trunk": 4.0e-5},
        }))
        r1 = ctl.poll_and_apply(step, micro=0)
        (Path(td) / "lr_hotload.json").write_text(json.dumps({
            "revision": gov2.cfg.revision + 1, "after_step": step,
            "set": {"mode": "governor"},
        }))
        r2 = ctl.poll_and_apply(step, micro=0)
        hotload_ok = bool(r1 and r1.get("accepted") and r2 and r2.get("accepted") and gov2.cfg.mode == "governor")

    st_g = opt.state.get(id(model.loop_retrofit.gamma_logit))
    gamma_m = [round(float(x), 6) for x in st_g["m"].data[:5].cpu().tolist()] if st_g else []

    ev = full_eval_all_k(model, val, dev, chat_val, arith_val, drv, drv_v4)
    d_k4 = round(ev["combined_hf_nll_K4"] - base_eval["combined_hf_nll_K4"], 5)
    d_k6 = round(ev["combined_hf_nll_K6"] - base_eval["combined_hf_nll_K6"], 5)

    rec = {
        "spec": {
            "desc": "v4.6.3: 32K + Integrated 700M Recurrent-Core LR Governor (K_gov=4) + SM87 ForeverLR & Uncollapse CUBINs + SmartMix-v3 (1/16, u=0.25, a=1.80) + fast2 + bptt2",
            "outer_accum": 4, "schedule": "fast2", "lambda_seq_mono": 0.55,
            "smart_mix_ver": 3, "user_weight": 0.25, "asst_weight": 1.80,
            "k_gov": args.k_gov, "lr_trunk_init": 3.1e-5, "lr_trunk_min": 1.2e-5, "lr_trunk_max": 6.5e-5,
            "slew_up_pct": 5.0, "slew_down_pct": 15.0, "use_sm87_uc": True, "use_sm87_gov": True,
        },
        "train_s": round(train_s, 1),
        "median_tok_s": round(statistics.median(tok_s_list), 1),
        "peak_vram_gb": peak_gb,
        "schema_abi_ok": schema_abi_ok,
        "sidecar_roundtrip_ok": sidecar_ok,
        "hotload_anti_self_lock_ok": hotload_ok,
        "sdpa_calls": int(att.sdpa_calls),
        "sm87_uc_launches": int(drv_uc.total_launches),
        "sm87_gov_launches": int(drv_gov.total_launches),
        "sm87_gov_launches_by_kernel": dict(drv_gov.launches_by_kernel),
        "gov_meta_updates": int(gov.meta_updates),
        "gov_precal": cal,
        "lr_trace": lr_trace,
        "gamma_m": gamma_m,
        "eval": ev,
        "delta_combK4": d_k4,
        "delta_combK6": d_k6,
    }
    results["arms"][args.arm_name] = rec
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(
        f"[ARM DONE {args.arm_name}] combK4={ev['combined_hf_nll_K4']:.4f} (d={d_k4:+.5f}) "
        f"| combK6={ev['combined_hf_nll_K6']:.4f} (d={d_k6:+.5f}) "
        f"| dory={ev['dory_dev_nll_K4']:.4f} chat={ev['val_everyday_chat_nll_K4']:.4f} arith={ev['val_arith_heldout_nll_K4']:.4f} "
        f"| gammas={ev['gammas']} | sdpa={att.sdpa_calls} | sm87_uc={drv_uc.total_launches} sm87_gov={drv_gov.total_launches} "
        f"| vram={peak_gb:.2f}GB | abi={schema_abi_ok} sidecar={sidecar_ok} hotload={hotload_ok}",
        flush=True,
    )


if __name__ == "__main__":
    main()
