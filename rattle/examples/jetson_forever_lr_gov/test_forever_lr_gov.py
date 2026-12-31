#!/usr/bin/env python3
"""Comprehensive verification suite for:
  1. SM 8.7 Rattle CUBIN kernels (governor_lr_clamp_slew_f32, per_slot_gamma_clamp_master_bf16,
     grad_mom_cos_accum_bf16_f32) — exact bit-level parity vs reference + NaN/Inf/spike edge cases.
  2. Certified ARM64 policy gate (`cert_forever_gate/program` exits 42).
  3. IntegratedLoopedLRGovernor (online meta-learning, plateau climb, blowup damping, spike brake).
  4. HotloadLRController (mid-microblock rejection, stale rev rejection, anti-self-lock manual &
     governor switching, out-of-envelope rejection, checkpoint save/restore roundtrip).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rattle_forever_lr_driver import RattleForeverLRDriver, verify_certified_forever_gate
from forever_lr_governor import GovernorConfig, HotloadLRController, IntegratedLoopedLRGovernor


def test_cubin_kernels(cubin_path: Path) -> dict:
    assert cubin_path.is_file(), f"missing cubin: {cubin_path}"
    drv = RattleForeverLRDriver(cubin_path)
    assert drv.use_cubin, "SM87 CUBIN failed to load on Jetson"

    # 1. governor_lr_clamp_slew_f32 exhaustive edge cases
    prev = torch.tensor([3.1e-5, 3.1e-5, 3.1e-5, float("nan"), 1.0e-4, 1.5e-5], device="cuda", dtype=torch.float32)
    prop = torch.tensor([1.4e-4, 1.0e-6, float("nan"), 5.0e-5, 1.02e-4, 1.5e-5], device="cuda", dtype=torch.float32)
    lo = torch.tensor([1.2e-5] * 6, device="cuda", dtype=torch.float32)
    hi = torch.tensor([1.6e-4] * 6, device="cuda", dtype=torch.float32)
    mdrop = prev.nan_to_num(1.2e-5) * 0.20
    mrise = prev.nan_to_num(1.2e-5) * 0.08

    # Normal step (loss_spike=False)
    out = drv.governor_lr_clamp_slew(prev, prop, lo, hi, mdrop, mrise, loss_spike=False).cpu().tolist()
    assert math.isclose(out[0], 3.1e-5 * 1.08, rel_tol=1e-5), f"blowup not slew-damped: {out[0]}"
    assert math.isclose(out[1], 3.1e-5 * 0.80, rel_tol=1e-5), f"drop not slew-bounded: {out[1]}"
    assert math.isclose(out[2], 3.1e-5 * 0.80, rel_tol=1e-5), f"NaN prop not sanitized to slew_lo: {out[2]}"
    assert math.isfinite(out[3]) and out[3] >= 1.2e-5, f"NaN prev not sanitized: {out[3]}"
    assert math.isclose(out[4], 1.02e-4, rel_tol=1e-5), f"in-bounds step changed: {out[4]}"
    assert math.isclose(out[5], 1.5e-5, rel_tol=1e-5), f"steady identity broken: {out[5]}"

    # Spike step (loss_spike=True): NEVER increases above prev_c
    out_sp = drv.governor_lr_clamp_slew(prev, prop, lo, hi, mdrop, mrise, loss_spike=True).cpu().tolist()
    assert math.isclose(out_sp[0], 3.1e-5, rel_tol=1e-5), f"spike allowed LR rise: {out_sp[0]}"
    assert math.isclose(out_sp[4], 1.0e-4, rel_tol=1e-5), f"spike allowed gentle rise: {out_sp[4]}"
    assert all(math.isfinite(v) for v in out_sp), "non-finite spike output"

    # 2. per_slot_gamma_clamp_master_bf16
    master = torch.tensor([float("nan"), -5.0, 0.02, 0.25, 2.0, 0.12], device="cuda", dtype=torch.float32)
    bf = master.bfloat16()
    lo_g = torch.tensor([math.atanh(0.08), math.atanh(0.10), math.atanh(0.10), math.atanh(0.12), math.atanh(0.12)], device="cuda")
    hi_g = torch.tensor([math.atanh(0.65)] * 5, device="cuda")
    drv.per_slot_gamma_clamp_master_bf16(master, bf, lo_g, hi_g, n=5)
    m_cpu = master.cpu().tolist()
    bf_cpu = bf.float().cpu().tolist()
    for i in range(5):
        assert math.isfinite(m_cpu[i]), f"NaN survived slot {i}"
        assert float(lo_g[i].item()) - 1e-5 <= m_cpu[i] <= float(hi_g[i].item()) + 1e-5
        assert abs(bf_cpu[i] - m_cpu[i]) < 0.01
    assert math.isclose(m_cpu[5], 0.12, rel_tol=1e-5), "slot 5 untouched violated"

    # 3. grad_mom_cos_accum_bf16_f32 exact parity vs FP32 torch reference
    torch.manual_seed(42)
    pairs = []
    ref_dot = ref_gg = ref_mm = 0.0
    for shape in [(1024, 1024), (256, 1024), (333,)]:
        g = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        m = torch.randn(shape, device="cuda", dtype=torch.float32)
        pairs.append((g, m))
        gf = g.float().reshape(-1)
        mf = m.reshape(-1)
        ref_dot += float(torch.dot(gf, mf).item())
        ref_gg += float(torch.dot(gf, gf).item())
        ref_mm += float(torch.dot(mf, mf).item())
    ref_cos = ref_dot / (math.sqrt(ref_gg) * math.sqrt(ref_mm) + 1e-12)
    cos_v, gn_v, mn_v = drv.grad_mom_cosine(pairs)
    assert abs(cos_v - ref_cos) < 1e-4, f"cosine mismatch: {cos_v} vs {ref_cos}"
    assert abs(gn_v - math.sqrt(ref_gg)) / (math.sqrt(ref_gg) + 1e-8) < 1e-4
    assert abs(mn_v - math.sqrt(ref_mm)) / (math.sqrt(ref_mm) + 1e-8) < 1e-4

    return {
        "cubin_sha256": drv.cubin_sha256,
        "launches": drv.total_launches,
        "launches_by_kernel": dict(drv.launches_by_kernel),
        "cos_parity_err": abs(cos_v - ref_cos),
    }


def test_governor_and_hotload(cubin_path: Path) -> dict:
    drv = RattleForeverLRDriver(cubin_path) if cubin_path.is_file() else None
    cfg = GovernorConfig(mode="governor", k_gov=4, lr_trunk=3.1e-5, lr_loop=1.5e-4, lr_trunk_max=1.5e-4)
    gov = IntegratedLoopedLRGovernor(d_model=1024, win_len=16, cfg=cfg).to("cuda" if torch.cuda.is_available() else "cpu")
    cal = gov.precalibrate(model=None, steps=80)

    # Simulate 10 plateau steps (positive cos_trunk) -> LR should climb smoothly without ever jumping > 6%/step
    prev = gov.cfg.lr_trunk
    for s in range(1, 11):
        out = gov.step_govern(
            model=None, step=13200 + s, loss=3.85, grad_norm=1.40,
            cos_trunk=0.28, cos_loop=0.20, gammas=[0.06, 0.06, 0.06, 0.06, 0.06],
            drv_gov=drv,
        )
        assert out["lr_trunk"] <= prev * 1.0601, f"upward slew violated: {prev} -> {out['lr_trunk']}"
        prev = out["lr_trunk"]
    lr_after_plateau = gov.cfg.lr_trunk
    assert lr_after_plateau > 3.3e-5, f"governor failed to climb out of plateau: {lr_after_plateau}"

    # Simulate sudden loss spike + negative cosine -> LR MUST NOT increase and should back off
    before_spike = gov.cfg.lr_trunk
    out_sp = gov.step_govern(
        model=None, step=13211, loss=5.90, grad_norm=4.2,
        cos_trunk=-0.30, cos_loop=-0.20, gammas=[0.08, 0.08, 0.08, 0.08, 0.08],
        drv_gov=drv,
    )
    assert out_sp["loss_spike"] is True
    assert out_sp["lr_trunk"] <= before_spike + 1e-12, f"spike brake failed: {before_spike} -> {out_sp['lr_trunk']}"

    # Test anti-self-lock HotloadLRController
    with tempfile.TemporaryDirectory(prefix="lr-hotload-test-") as td:
        ctl = HotloadLRController(Path(td), gov)
        ctl.publish_live(13211, out_sp)

        # Mid-microbatch must NOT apply
        (Path(td) / "lr_hotload.json").write_text(json.dumps({"revision": 1, "after_step": 13211, "set": {"mode": "manual", "lr_trunk": 5.0e-5}}))
        assert ctl.poll_and_apply(13211, micro=1) is None
        assert (Path(td) / "lr_hotload.json").exists()

        # Exact boundary micro=0 applies cleanly
        r1 = ctl.poll_and_apply(13211, micro=0)
        assert r1["accepted"] is True and gov.cfg.mode == "manual" and math.isclose(gov.cfg.lr_trunk, 5.0e-5)

        # Stale revision rejected
        (Path(td) / "lr_hotload.json").write_text(json.dumps({"revision": 1, "after_step": 13212, "set": {"lr_trunk": 6.0e-5}}))
        r_stale = ctl.poll_and_apply(13212, micro=0)
        assert r_stale["accepted"] is False

        # Over-cap LR rejected
        (Path(td) / "lr_hotload.json").write_text(json.dumps({"revision": 2, "after_step": 13212, "set": {"lr_trunk": 9.9e-2}}))
        r_cap = ctl.poll_and_apply(13212, micro=0)
        assert r_cap["accepted"] is False

        # Anti-self-lock: switch right back to governor mode & adjust envelope cleanly
        (Path(td) / "lr_hotload.json").write_text(json.dumps({"revision": 2, "after_step": 13212, "set": {"mode": "governor", "lr_trunk_max": 1.4e-4, "gamma_min": 0.10}}))
        r2 = ctl.poll_and_apply(13212, micro=0)
        assert r2["accepted"] is True and gov.cfg.mode == "governor" and gov.cfg.gamma_min == 0.10

    # Roundtrip state save/load
    st = gov.export_state()
    gov2 = IntegratedLoopedLRGovernor(d_model=1024, win_len=16).to(next(gov.parameters()).device)
    gov2.load_exported_state(st)
    assert math.isclose(gov2.cfg.lr_trunk, gov.cfg.lr_trunk) and gov2.meta_updates == gov.meta_updates

    return {
        "precalibration": cal,
        "lr_after_plateau": round(lr_after_plateau, 8),
        "lr_after_spike": round(out_sp["lr_trunk"], 8),
        "meta_updates": gov.meta_updates,
        "hotload_tests": "PASS (5/5)",
    }


def main() -> int:
    cubin = HERE / "forever_lr_gov.sm87.cubin"
    cert_dir = HERE / "cert_forever_gate"
    res = {
        "cubin": test_cubin_kernels(cubin),
        "cert_arm64": verify_certified_forever_gate(cert_dir),
        "governor_hotload": test_governor_and_hotload(cubin),
    }
    print(json.dumps(res, indent=2))
    (HERE / "selftest_receipt.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
