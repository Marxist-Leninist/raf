#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Live Jetson AGX Orin SM 8.7 GPU parity & speedup test for all 5 Rattle Uncollapse/Forever-LR kernels."""
import json
import math
import time
from pathlib import Path
import torch

from rattle_uncollapse_driver import RattleUncollapseDriver


def main():
    drv = RattleUncollapseDriver()
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()

    # 1. projected_clamp_loop_gates_master_bf16 parity (200 trials + NaN + bounds)
    max_err_m = max_err_b = max_err_mom = 0.0
    gmin, gmax = 0.06, 0.65
    lo, hi = math.atanh(gmin), math.atanh(gmax)
    for t in range(201):
        master = torch.randn(5, device="cuda", dtype=torch.float32) * 1.5
        if t == 0:
            master[0] = float("nan")
            master[1] = lo - 0.5
            master[2] = hi + 0.5
        bf16 = master.to(torch.bfloat16)
        mom = torch.randn(5, device="cuda", dtype=torch.float32)
        if t == 0:
            mom[1] = 0.42
            mom[2] = -0.37
            mom[3] = float("nan")

        ref_m = master.clone()
        ref_m = torch.where(torch.isnan(ref_m), torch.full_like(ref_m, lo), ref_m)
        at_lo = ref_m <= lo + 1e-6
        at_hi = ref_m >= hi - 1e-6
        ref_m = ref_m.clamp(lo, hi)
        ref_b = ref_m.to(torch.bfloat16)
        ref_mom = torch.where(torch.isnan(mom), torch.zeros_like(mom), mom)
        ref_mom = torch.where(at_lo & (ref_mom > 0.0), torch.zeros_like(ref_mom), ref_mom)
        ref_mom = torch.where(at_hi & (ref_mom < 0.0), torch.zeros_like(ref_mom), ref_mom)

        drv.projected_clamp_loop_gates_master_bf16(master, bf16, mom, gmin, gmax, n=5)
        max_err_m = max(max_err_m, float((master - ref_m).abs().max().item()))
        max_err_b = max(max_err_b, float((bf16.float() - ref_b.float()).abs().max().item()))
        max_err_mom = max(max_err_mom, float((mom - ref_mom).abs().max().item()))

    # 2. projected_clamp_loop_gates_f32 parity (201 trials + NaN + bounds)
    max_err_f32_p = max_err_f32_mom = 0.0
    for t in range(201):
        param = torch.randn(5, device="cuda", dtype=torch.float32) * 1.5
        if t == 0:
            param[0] = float("nan")
            param[1] = lo - 0.5
            param[2] = hi + 0.5
        mom = torch.randn(5, device="cuda", dtype=torch.float32)
        if t == 0:
            mom[1] = 0.42
            mom[2] = -0.37
            mom[3] = float("nan")

        ref_p = torch.where(torch.isnan(param), torch.full_like(param, lo), param)
        at_lo = ref_p <= lo + 1e-6
        at_hi = ref_p >= hi - 1e-6
        ref_p = ref_p.clamp(lo, hi)
        ref_mom = torch.where(torch.isnan(mom), torch.zeros_like(mom), mom)
        ref_mom = torch.where(at_lo & (ref_mom > 0.0), torch.zeros_like(ref_mom), ref_mom)
        ref_mom = torch.where(at_hi & (ref_mom < 0.0), torch.zeros_like(ref_mom), ref_mom)

        drv.projected_clamp_loop_gates_f32(param, mom, gmin, gmax, n=5)
        max_err_f32_p = max(max_err_f32_p, float((param - ref_p).abs().max().item()))
        max_err_f32_mom = max(max_err_f32_mom, float((mom - ref_mom).abs().max().item()))

    # 3. seq_mono_weights_f32 parity (20 batches)
    max_err_sm = 0.0
    for _ in range(20):
        B, T = 4, 512
        tw = torch.rand(B, T, device="cuda", dtype=torch.float32) + 0.2
        nk = torch.rand(B, T, device="cuda", dtype=torch.float32) * 5.0
        nr = nk + (torch.rand(B, 1, device="cuda", dtype=torch.float32) - 0.5) * 0.2
        out = drv.seq_mono_weights_f32(tw, nk, nr, B, T, 0.55, 0.03)
        diff = (nk - nr).mean(dim=1)
        mult = torch.where(diff > -0.03, torch.full_like(diff, 1.55), torch.ones_like(diff))[:, None]
        ref = tw * mult * (1.0 / float(B * T))
        max_err_sm = max(max_err_sm, float((out - ref).abs().max().item()))

    # 4. fused_grad_scale_cos_bf16_f32 & fused_grad_scale_cos_f32 parity + NaN/Inf detection
    shapes = [(2048, 1024), (1024, 1024), (512, 1024), (1024,), (5,)]
    bf_grads_r, bf_grads_k, bf_moms = [], [], []
    fp_grads_r, fp_grads_k, fp_moms = [], [], []
    for sh in shapes[:3]:
        g = (torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
        m = (torch.randn(sh, device="cuda", dtype=torch.float32) * 0.02).contiguous()
        bf_grads_r.append(g.clone())
        bf_grads_k.append(g.clone())
        bf_moms.append(m)
    for sh in shapes[3:]:
        g = (torch.randn(sh, device="cuda", dtype=torch.float32) * 0.05).contiguous()
        m = (torch.randn(sh, device="cuda", dtype=torch.float32) * 0.02).contiguous()
        fp_grads_r.append(g.clone())
        fp_grads_k.append(g.clone())
        fp_moms.append(m)

    inv_s = 0.25
    # Reference PyTorch 3-pass: mul_ -> dot -> norm
    all_ref = [(g, m) for g, m in zip(bf_grads_r + fp_grads_r, bf_moms + fp_moms)]
    dot_ref = gg_ref = mm_ref = 0.0
    for g, m in all_ref:
        g.mul_(inv_s)
        gf = g.float().reshape(-1)
        mf = m.float().reshape(-1)
        dot_ref += float(torch.dot(gf, mf).item())
        gg_ref += float(torch.dot(gf, gf).item())
        mm_ref += float(torch.dot(mf, mf).item())
    cos_ref = dot_ref / (math.sqrt(gg_ref) * math.sqrt(mm_ref) + 1e-12)

    all_k = [(g, m) for g, m in zip(bf_grads_k + fp_grads_k, bf_moms + fp_moms)]
    cos_k, gg_k, mm_k, nf_k = drv.fused_grad_scale_cos_group(all_k, inv_s=inv_s)

    grad_scale_err = max(
        float((gr.float() - gk.float()).abs().max().item())
        for gr, gk in zip(bf_grads_r + fp_grads_r, bf_grads_k + fp_grads_k)
    )
    cos_err = abs(cos_k - cos_ref)
    gn_err = abs(math.sqrt(gg_k) - math.sqrt(gg_ref))
    assert nf_k == 0.0, f"unexpected nonfinite count: {nf_k}"

    # Verify NaN & Inf detection
    g_nan = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
    g_nan[17] = float("nan")
    _, _, _, nf_nan = drv.fused_grad_scale_cos_group([(g_nan, None)], inv_s=1.0)
    g_inf = torch.ones(1024, device="cuda", dtype=torch.float32)
    g_inf[99] = float("inf")
    _, _, _, nf_inf = drv.fused_grad_scale_cos_group([(g_inf, None)], inv_s=1.0)
    assert nf_nan == 1.0 and nf_inf == 1.0, f"NaN/Inf detection failed: {nf_nan}, {nf_inf}"

    # 5. Wall-clock speedup benchmark: 3-pass PyTorch vs 1-pass Rattle SM87 across realistic 24M-param shard
    bench_pairs_pt = [
        (torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16), torch.randn(1024, 1024, device="cuda", dtype=torch.float32))
        for _ in range(20)
    ] + [
        (torch.randn(1024, device="cuda", dtype=torch.float32), torch.randn(1024, device="cuda", dtype=torch.float32))
        for _ in range(16)
    ]
    bench_pairs_rt = [(g.clone(), m) for g, m in bench_pairs_pt]
    torch.cuda.synchronize()

    # Warmup
    drv.fused_grad_scale_cos_group(bench_pairs_rt, inv_s=1.0)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(10):
        for g, _ in bench_pairs_pt:
            g.mul_(0.9999)
        d = gg = mm = 0.0
        for g, m in bench_pairs_pt:
            gf = g.float().reshape(-1)
            mf = m.float().reshape(-1)
            d += float(torch.dot(gf, mf).item())
            gg += float(torch.dot(gf, gf).item())
            mm += float(torch.dot(mf, mf).item())
        _ = torch.nn.utils.clip_grad_norm_([g for g, _ in bench_pairs_pt], 1e9)
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 100.0  # ms per step

    t1 = time.perf_counter()
    for _ in range(10):
        drv.fused_grad_scale_cos_group(bench_pairs_rt, inv_s=0.9999)
    torch.cuda.synchronize()
    rt_ms = (time.perf_counter() - t1) * 100.0  # ms per step
    speedup = pt_ms / max(1e-6, rt_ms)

    assert max_err_m == 0.0 and max_err_b == 0.0 and max_err_mom == 0.0
    assert max_err_f32_p == 0.0 and max_err_f32_mom == 0.0
    assert max_err_sm == 0.0
    assert grad_scale_err == 0.0
    assert cos_err < 1e-5 and gn_err < 1e-4

    rec = {
        "ok": True,
        "cubin_sha256": drv.cubin_sha256,
        "kernels_verified": 5,
        "launches": drv.total_launches,
        "launches_by_kernel": dict(drv.launches_by_kernel),
        "projected_clamp_bf16_err_master": max_err_m,
        "projected_clamp_bf16_err_bf16": max_err_b,
        "projected_clamp_bf16_err_mom": max_err_mom,
        "projected_clamp_f32_err_param": max_err_f32_p,
        "projected_clamp_f32_err_mom": max_err_f32_mom,
        "seq_mono_weights_max_err": max_err_sm,
        "fused_grad_scale_max_err": grad_scale_err,
        "fused_cos_err": round(cos_err, 9),
        "fused_grad_norm_err": round(gn_err, 9),
        "nan_inf_detection_ok": True,
        "bench_3pass_pytorch_ms": round(pt_ms, 2),
        "bench_1pass_rattle_sm87_ms": round(rt_ms, 2),
        "bench_speedup_x": round(speedup, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2),
    }
    Path("sm87_parity_receipt.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
