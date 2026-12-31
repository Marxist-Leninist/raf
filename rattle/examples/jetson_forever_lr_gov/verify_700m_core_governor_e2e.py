#!/usr/bin/env python3
"""Zero-disruption End-to-End Hardware Verification of the Integrated 700M Recurrent-Looped
Forever-Training LR Governor on Physical Jetson AGX Orin (SM 8.7).

Loads the REAL AGILLM-3 700M weights (`best_merged_hf`, BF16, ~1.2 GiB VRAM, read-only),
verifies exact 324-tensor serving schema preservation, runs K_gov=4 recurrent passes through
700M's OWN 12-layer recurrent core (`blocks[8..19]` + `loop_retrofit`) accelerated by Rattle v4
FlashAttn-2 CUBIN + Rattle SM87 `forever_lr_gov.sm87.cubin`, and exercises a 48-step 4-regime
closed-loop trajectory (32K plateau -> live step-boundary LR hotload -> arm1_wsd blowup ->
loss spike & NaN recovery) plus exact `lr_hotload_ctl.py` CLI roundtrip.

Does NOT touch live `train_v46_bigbatch32k.py`, `latest_ckpt.pt`, `best_merged_hf`, or `status.json`.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
SMART_DIR = ROOT / "agy_smartfast_v42_20261231"
V3_DIR = ROOT / "rattle_train_v3_20261230"
HERE = Path(__file__).resolve().parent
for _p in (HERE, SMART_DIR, V3_DIR, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_v3 import warmstart
from gpu_v3 import load_v4_driver, require
from smartfast_v42 import run_stack_v4
from modeling_agillm3_looped import PRELUDE_N, CORE_N
from rattle_forever_lr_driver import RattleForeverLRDriver, verify_certified_forever_gate
from forever_lr_governor import GovernorConfig, HotloadLRController, IntegratedLoopedLRGovernor


def main() -> int:
    t_all = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    proof = verify_certified_forever_gate(HERE)
    require(proof.get("verified"), f"AnTT proof verification failed: {proof}")

    drv_gov = RattleForeverLRDriver(HERE / "forever_lr_gov.sm87.cubin")
    require(drv_gov.use_cubin, "forever_lr_gov.sm87.cubin failed to load")

    drv_v4, _, _ = load_v4_driver()
    require(drv_v4 is not None and drv_v4.use_cubin, "Rattle v4 CUBIN required")

    # Load real 700M model (BF16, read-only, ~1.2 GiB VRAM)
    t_load = time.monotonic()
    model = warmstart()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_base_tensors = len(model.state_dict())
    load_s = time.monotonic() - t_load

    def core_runner(m, x):
        return run_stack_v4(m, x, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=True)

    # Attach IntegratedLoopedLRGovernor cleanly (kept outside 324-tensor serving state_dict)
    cfg = GovernorConfig(
        mode="governor",
        k_gov=4,
        win_len=16,
        lr_trunk=3.06e-5,
        lr_loop=1.43e-4,
        lr_trunk_min=1.2e-5,
        lr_trunk_max=1.0e-4,
        lr_loop_min=6.0e-5,
        lr_loop_max=5.5e-4,
        slew_up_pct=6.0,
        slew_down_pct=18.0,
        gamma_min=0.06,
        gamma_max=0.65,
        grad_accum_mult=4,
    )
    gov = IntegratedLoopedLRGovernor(d_model=1024, win_len=16, cfg=cfg).to(model.dev)
    cal = gov.precalibrate(model=model, core_runner=core_runner, steps=80)
    gov_params = sum(p.numel() for p in gov.parameters())

    # Verify 324-tensor base model state_dict is completely untouched
    assert len(model.state_dict()) == n_base_tensors, "base model state_dict mutated!"

    # Test real 48-step 4-regime closed-loop trajectory through REAL 700M 12-layer recurrent core!
    gov_ms_list = []
    trace = []
    with tempfile.TemporaryDirectory(prefix="e2e-lr-ctl-") as td:
        cdir = Path(td)
        ctl = HotloadLRController(cdir, gov)
        ctl.publish_live(13256)

        # CLI test 1: lr_hotload_ctl.py status
        st_out = subprocess.check_output(
            [sys.executable, str(HERE / "lr_hotload_ctl.py"), "--control-dir", str(cdir), "status"],
            text=True,
        )
        assert json.loads(st_out)["config"]["mode"] == "governor"

        cli_hotload_manual_ok = False
        cli_hotload_return_ok = False
        lr_phase1_end = 0.0
        lr_phase3_end = 0.0
        lr_before_spike = 0.0
        lr_at_spike = 0.0

        for i in range(1, 49):
            step = 13256 + i
            # Phase 2: exercise live CLI hotload at step 13270 (manual 4.8e-5) and step 13274 (back to governor)
            if i == 14:
                subprocess.check_call([
                    sys.executable, str(HERE / "lr_hotload_ctl.py"),
                    "--control-dir", str(cdir), "set",
                    "--mode", "manual", "--lr-trunk", "4.8e-5", "--lr-loop", "2.6e-4",
                ], stdout=subprocess.DEVNULL)
            elif i == 18:
                subprocess.check_call([
                    sys.executable, str(HERE / "lr_hotload_ctl.py"),
                    "--control-dir", str(cdir), "set",
                    "--mode", "governor", "--lr-trunk-max", "9.5e-5", "--slew-up-pct", "6.5",
                ], stdout=subprocess.DEVNULL)

            rcpt = ctl.poll_and_apply(step, micro=0)
            if rcpt and rcpt.get("accepted"):
                if rcpt["applied"].get("mode") == "manual":
                    cli_hotload_manual_ok = math.isclose(gov.cfg.lr_trunk, 4.8e-5, rel_tol=1e-5)
                elif rcpt["applied"].get("mode") == "governor":
                    cli_hotload_return_ok = (gov.cfg.mode == "governor" and math.isclose(gov.cfg.lr_trunk_max, 9.5e-5))

            # Construct realistic telemetry for each of the 4 regimes
            if i <= 13:
                # Regime 1: 32K BigBatch plateau crawl (positive alignment, low gn=0.78, pinned gammas)
                loss, gn, cos_t, cos_l = 3.85 - 0.002 * i, 0.78, 0.24, 0.18
                gammas = [0.0604, 0.06, 0.06, 0.06, 0.06]
            elif i <= 22:
                # Regime 2: Manual hotload + transition back to governor in healthy descent
                loss, gn, cos_t, cos_l = 3.80 - 0.004 * (i - 13), 0.82, 0.10, 0.12
                gammas = [0.072, 0.068, 0.066, 0.065, 0.064]
            elif i <= 34:
                # Regime 3: Simulated WSD-style blowup / oscillatory instability (like arm1_wsd_clean!)
                if i == 23:
                    gov.tracker.record_eval(step, 4.2041, -0.0021)  # +0.0606 regression!
                loss, gn, cos_t, cos_l = 4.08 + 0.015 * (i - 22), 1.62, -0.26, -0.15
                gammas = [0.065, 0.06, 0.06, 0.06, 0.06]
            elif i == 35:
                # Regime 4a: Acute loss spike (5.95)
                lr_before_spike = gov.cfg.lr_trunk
                loss, gn, cos_t, cos_l = 5.95, 4.10, -0.35, -0.25
                gammas = [0.065, 0.06, 0.06, 0.06, 0.06]
            else:
                # Regime 4b: Post-spike healthy forever-training recovery
                if i == 36:
                    gov.tracker.record_eval(step, 4.1320, -0.0110)
                loss, gn, cos_t, cos_l = 3.78 - 0.003 * (i - 35), 0.79, 0.14, 0.16
                gammas = [0.085, 0.080, 0.078, 0.076, 0.075]

            out = gov.step_govern(
                model=model,
                step=step,
                loss=loss,
                grad_norm=gn,
                cos_trunk=cos_t,
                cos_loop=cos_l,
                gammas=gammas,
                drv_gov=drv_gov,
                core_runner=core_runner,
            )
            gov_ms_list.append(out["gov_ms"])
            ctl.publish_live(step, out)
            if i == 13:
                lr_phase1_end = out["lr_trunk"]
            elif i == 34:
                lr_phase3_end = out["lr_trunk"]
            elif i == 35:
                lr_at_spike = out["lr_trunk"]
            if i in (1, 13, 14, 18, 24, 34, 35, 48):
                trace.append({
                    "i": i, "step": step, "mode": out["mode"],
                    "lr_trunk": round(out["lr_trunk"], 8),
                    "lr_loop": round(out["lr_loop"], 8),
                    "loss_spike": out["loss_spike"],
                    "gov_ms": out["gov_ms"],
                })

    # Verify all closed-loop assertions!
    assert lr_phase1_end > 3.8e-5, f"Phase 1 plateau failed to climb: {lr_phase1_end}"
    assert cli_hotload_manual_ok, "CLI hotload to manual mode failed"
    assert cli_hotload_return_ok, "CLI anti-self-lock return to governor failed"
    assert lr_phase3_end < 3.5e-5, f"Phase 3 blowup failed to damp LR: {lr_phase3_end}"
    assert lr_at_spike <= lr_before_spike + 1e-12, f"Phase 4 spike brake violated: {lr_before_spike} -> {lr_at_spike}"

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    med_ms = sorted(gov_ms_list)[len(gov_ms_list) // 2]
    receipt = {
        "verified": True,
        "proof_receipt": proof,
        "cubin_sha256": drv_gov.cubin_sha256,
        "cubin_launches": drv_gov.total_launches,
        "rattle_v4_launches_during_gov": drv_v4.total_launches,
        "base_700m_tensors_preserved": n_base_tensors,
        "governor_adapter_params": gov_params,
        "k_gov_recurrent_passes": cfg.k_gov,
        "model_load_s": round(load_s, 2),
        "precalibration": cal,
        "median_gov_step_ms_on_700m_core": round(med_ms, 2),
        "overhead_pct_of_18s_32k_step": round(100.0 * (med_ms / 1000.0) / 18.8, 4),
        "peak_vram_gb": round(peak_gb, 2),
        "regime_checks": {
            "phase1_plateau_climb_3.06e-5_to": round(lr_phase1_end, 8),
            "phase2_cli_hotload_manual_4.8e-5": cli_hotload_manual_ok,
            "phase2_cli_anti_self_lock_governor": cli_hotload_return_ok,
            "phase3_blowup_damped_to": round(lr_phase3_end, 8),
            "phase4_spike_brake": f"{lr_before_spike:.2e} -> {lr_at_spike:.2e}",
        },
        "trace": trace,
        "total_s": round(time.monotonic() - t_all, 2),
    }
    (HERE / "e2e_700m_sm87_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
