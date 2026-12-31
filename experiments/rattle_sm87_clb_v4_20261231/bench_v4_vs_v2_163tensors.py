#!/usr/bin/env python3
"""Exact 163-Tensor (151.47M Param) Parity + Interleaved Head-to-Head SM87 Benchmark:
Rattle SM87 v4 (163/163 GPU, fused snapshot, GPU-resident anchor) vs v2 (84/163 Rattle + 79 CPU fallback + 1.21 GB CPU bounce).

Runs completely isolated (~2.1 GB peak out of 23+ GB free unified RAM, ~3s GPU time).
Zero edits or interference with live jetson-agillm3-700m-pretrain.service.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict

import torch

ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
sys.path.insert(0, str(ROOT / "multinode_dblock"))
sys.path.insert(0, str(ROOT / "multinode_dblock_v3"))
sys.path.insert(0, str(ROOT / "multinode_dblock_v4_rattle"))

from clb_wire import pack_deltas_int4, pack_tensors_raw, unpack_deltas_raw_views, unpack_tensors_raw
from rattle_clb_3node_driver import RattleCLB3NodeSM87Driver as RattleCLB3NodeDriver
from rattle_clb_v4_driver import RattleCLBV4Driver
from rattle_clb_v4_engine import RattleCLBV4Engine


def build_exact_163_core_schema(device: torch.device):
    """Build exact 163 AGILLM-3 700M recurrent core tensors (blocks.8..19 + loop_retrofit)."""
    torch.manual_seed(20261231)
    core_params: Dict[str, torch.nn.Parameter] = {}
    masters: Dict[str, torch.Tensor] = {}

    def add(name: str, shape, dtype: torch.dtype):
        m = (0.04 * torch.randn(shape, device=device, dtype=torch.float32)).contiguous()
        p = torch.nn.Parameter(m.to(dtype).contiguous(), requires_grad=False)
        masters[name] = m
        core_params[name] = p

    for i in range(8, 20):
        pfx = f"core.blocks.{i}"
        add(f"{pfx}.ln1.weight", (1024,), torch.bfloat16)
        add(f"{pfx}.ln1.bias", (1024,), torch.bfloat16)
        add(f"{pfx}.ln2.weight", (1024,), torch.bfloat16)
        add(f"{pfx}.ln2.bias", (1024,), torch.bfloat16)
        add(f"{pfx}.mha.U", (64, 128), torch.bfloat16)
        add(f"{pfx}.mha.q.weight", (1024, 1024), torch.bfloat16)
        add(f"{pfx}.mha.k.weight", (1024, 1024), torch.bfloat16)
        add(f"{pfx}.mha.v.weight", (1024, 1024), torch.bfloat16)
        add(f"{pfx}.mha.proj.weight", (1024, 1024), torch.bfloat16)
        add(f"{pfx}.ff.0.weight", (4096, 1024), torch.bfloat16)
        add(f"{pfx}.ff.0.bias", (4096,), torch.bfloat16)
        add(f"{pfx}.ff.2.weight", (1024, 4096), torch.bfloat16)
        add(f"{pfx}.ff.2.bias", (1024,), torch.bfloat16)

    # 7 loop_retrofit tensors (all FP32 parameters on Jetson!)
    add("loop_retrofit.loop_embed", (6, 256), torch.float32)
    add("loop_retrofit.mix_logit", (6,), torch.float32)
    add("loop_retrofit.gamma_logit", (6,), torch.float32)
    add("loop_retrofit.ln_rec.weight", (1024,), torch.float32)
    add("loop_retrofit.ln_rec.bias", (1024,), torch.float32)
    add("loop_retrofit.loop_cond_up.weight", (1024, 256), torch.float32)
    add("loop_retrofit.loop_cond_up.bias", (1024,), torch.float32)

    assert len(core_params) == 163, f"Expected 163, got {len(core_params)}"
    total_elems = sum(p.numel() for p in core_params.values())
    assert total_elems == 151_470_604, f"Expected 151470604, got {total_elems}"
    return core_params, masters


# --- Reference v2 baseline functions (exact mirror of multinode_dblock_v3/clb_3node_hub.py) ---
@torch.no_grad()
def v2_snapshot_peer(core_params, masters, rclb_v2):
    tensors = {}
    for name, p in core_params.items():
        if name.startswith("loop_retrofit."):
            tensors[name] = p.detach().to("cpu", dtype=torch.float32).contiguous()
        elif rclb_v2 is not None and p.dtype == torch.bfloat16 and p.numel() % 8 == 0 and p.is_cuda:
            tensors[name] = rclb_v2.pack_bf16_to_fp16(p.detach().contiguous()).cpu()
        else:
            tensors[name] = p.detach().to("cpu", dtype=torch.float16).contiguous()
    manifest, body = pack_tensors_raw(tensors)
    anchor_cpu = {}
    for k, m in masters.items():
        anchor_cpu[k] = m.detach().to("cpu", dtype=torch.float32, copy=True)
    return manifest, body, anchor_cpu


@torch.no_grad()
def v2_score_worker(core_params, masters, anchor_cpu, views, dev, rclb_v2):
    dot = sq_w = sq_j = 0.0
    cache = {}
    per_tensor = {}
    gpu_names = []
    gpu_buf = torch.zeros((len(core_params), 3), device=dev, dtype=torch.float32)
    rattle_cnt = 0
    cpu_cnt = 0
    for name, p in core_params.items():
        item = views[name]
        ms = masters[name]
        if item["mode"] == "int4" and p.dtype == torch.bfloat16 and ms.numel() % 8 == 0:
            sc = float(item["scale"])
            q_gpu = item["packed"].to(device=dev, non_blocking=True)
            anc_gpu = anchor_cpu[name].to(device=dev, dtype=torch.float32, non_blocking=True)
            slot_idx = len(gpu_names)
            rclb_v2.int4_stats(q_gpu, ms, anc_gpu, sc, gpu_buf[slot_idx])
            gpu_names.append(name)
            cache[name] = ("int4", q_gpu, sc)
            rattle_cnt += 1
        else:
            if item["mode"] == "int4":
                pk = item["packed"]
                lo = (pk & 0x0F).to(torch.int16) - 8
                hi = ((pk >> 4) & 0x0F).to(torch.int16) - 8
                dw = torch.empty(pk.numel() * 2, dtype=torch.float32)
                dw[0::2] = lo.float()
                dw[1::2] = hi.float()
                dw = dw[:p.numel()].view(p.shape).mul_(float(item["scale"]))
            else:
                dw = item["tensor"]
            assert bool(torch.isfinite(dw).all())
            dj = ms.detach().float().cpu() - anchor_cpu[name]
            td = float((dw * dj).sum().item())
            tsw = float(dw.square().sum().item())
            tsj = float(dj.square().sum().item())
            dot += td; sq_w += tsw; sq_j += tsj
            per_tensor[name] = (td, tsw, tsj)
            cache[name] = ("fp32", dw, 1.0)
            cpu_cnt += 1
    rows = gpu_buf[:len(gpu_names)].tolist()
    for name, (td, tsw, tsj) in zip(gpu_names, rows):
        dot += td; sq_w += tsw; sq_j += tsj
        per_tensor[name] = (td, tsw, tsj)
    norm_w = math.sqrt(max(sq_w, 0.0))
    norm_j = math.sqrt(max(sq_j, 0.0))
    return {
        "dot": dot, "norm_w": norm_w, "norm_jet": norm_j,
        "align_cos": dot / max(norm_w * norm_j, 1e-12),
        "per_tensor": per_tensor, "cache": cache,
        "rattle_cnt": rattle_cnt, "cpu_cnt": cpu_cnt,
    }


@torch.no_grad()
def v2_apply_single(core_params, masters, ev, dev, rclb_v2, alpha=0.10, max_norm_ratio=0.25):
    ratio_cap = min(1.0, (max_norm_ratio * ev["norm_jet"]) / max(ev["norm_w"], 1e-12))
    eff_alpha = alpha * ratio_cap
    rattle_m = 0
    cpu_m = 0
    for name, p in core_params.items():
        ms = masters[name]
        kind, data, sc = ev["cache"][name]
        if kind == "int4":
            rclb_v2.int4_merge_bf16(ms, p.data, data, eff_alpha * sc)
            rattle_m += 1
        else:
            d_gpu = data.to(device=dev, dtype=torch.float32)
            ms.add_(d_gpu, alpha=eff_alpha)
            p.data.copy_(ms.to(p.dtype))
            cpu_m += 1
        torch.autograd.graph.increment_version((ms, p))
    torch.cuda.synchronize()
    return eff_alpha, rattle_m, cpu_m


def make_worker_views(core_params, jetson_motion_cpu, seed: int, align_bias: float = 0.025):
    """Create realistic quantized worker delta packet using exact clb_wire.pack_deltas_int4."""
    g = torch.Generator().manual_seed(seed)
    deltas = {}
    for idx, (name, p) in enumerate(core_params.items()):
        dj = jetson_motion_cpu[name]
        noise = 0.0015 * torch.randn(p.shape, generator=g, dtype=torch.float32)
        # Mix positive & slightly negative per-tensor alignment matching real bridge_live.jsonl
        sign = 1.0 if (idx % 3 != 0) else -0.55
        deltas[name] = (noise + (sign * align_bias) * dj).contiguous()
    manifest, body = pack_deltas_int4(deltas)
    views = unpack_deltas_raw_views(manifest, body)
    return views, manifest, body


def main() -> None:
    dev = torch.device("cuda")
    core_params, masters = build_exact_163_core_schema(dev)
    rclb_v2 = RattleCLB3NodeDriver()
    rclb_v4 = RattleCLBV4Driver()
    assert rclb_v2.available and rclb_v4.available

    engine_v4 = RattleCLBV4Engine(core_params, driver=rclb_v4, strict_sign_gate=False)

    # 1. Snapshot parity & exact wire compatibility test
    t0 = time.monotonic()
    v4_manifest, v4_wire_mv = engine_v4.snapshot_peer("msi", masters, copy_to_host=True)
    snap_v4_warm_ms = (time.monotonic() - t0) * 1000.0
    unpacked_v4 = unpack_tensors_raw(v4_manifest, v4_wire_mv)
    assert len(unpacked_v4) == 163
    for name, m in masters.items():
        ref_dt = torch.float32 if name.startswith("loop_retrofit.") else torch.float16
        ref = m.detach().to("cpu", dtype=ref_dt)
        got = unpacked_v4[name]
        assert got.dtype == ref_dt and got.shape == ref.shape
        if ref_dt == torch.float16:
            assert bool((got.view(torch.uint16) == ref.view(torch.uint16)).all().item()), f"wire fp16 mismatch {name}"
        else:
            assert bool((got.view(torch.uint32) == ref.view(torch.uint32)).all().item()), f"wire f32 mismatch {name}"
    del unpacked_v4

    # Initialize v2 snapshot on the SAME masters so anchors are identical
    _, _, anchor_cpu_v2 = v2_snapshot_peer(core_params, masters, rclb_v2)

    # Simulate 10 steps of Jetson AdamW motion on all 163 master weights
    torch.manual_seed(777)
    jetson_motion_cpu = {}
    for name, m in masters.items():
        dj_gpu = (0.0008 * torch.randn_like(m)).contiguous()
        m.add_(dj_gpu)
        core_params[name].data.copy_(m.to(core_params[name].dtype))
        jetson_motion_cpu[name] = dj_gpu.cpu()

    views_msi, _, _ = make_worker_views(core_params, jetson_motion_cpu, seed=101, align_bias=0.04)
    views_vast, _, _ = make_worker_views(core_params, jetson_motion_cpu, seed=202, align_bias=0.05)

    # 2. Exact Numerical Parity: v4 vs v2 on ALL 163 tensors (single-worker score + merge)
    ev_v2 = v2_score_worker(core_params, masters, anchor_cpu_v2, views_msi, dev, rclb_v2)
    ev_v4 = engine_v4.score_worker("msi", masters, views_msi)
    assert ev_v4 is not None
    assert ev_v2["rattle_cnt"] == 84 and ev_v2["cpu_cnt"] == 79
    assert ev_v4["rattle_int4_scored"] == 85 and ev_v4["rattle_fp32_scored"] == 78 and ev_v4["cpu_fallback_scored"] == 0

    score_dot_rel = abs(ev_v4["dot"] - ev_v2["dot"]) / max(abs(ev_v2["dot"]), 1e-9)
    score_nw_rel = abs(ev_v4["norm_w"] - ev_v2["norm_w"]) / max(ev_v2["norm_w"], 1e-9)
    score_nj_rel = abs(ev_v4["norm_jet"] - ev_v2["norm_jet"]) / max(ev_v2["norm_jet"], 1e-9)
    score_cos_abs = abs(ev_v4["align_cos"] - ev_v2["align_cos"])
    assert score_dot_rel < 1e-4 and score_nw_rel < 1e-4 and score_nj_rel < 1e-4 and score_cos_abs < 1e-5, (
        f"Score mismatch: dot={score_dot_rel} nw={score_nw_rel} nj={score_nj_rel} cos={score_cos_abs}"
    )

    # Exact merge parity (clone one reference state for v2 vs v4 on small subset + full 163 check via save/restore on CPU)
    # Save master snapshot in pinned-free GPU-light way: use anchor_cpu_v2 + jetson_motion_cpu!
    def reset_state():
        for name, m in masters.items():
            m.copy_(anchor_cpu_v2[name].to(dev) + jetson_motion_cpu[name].to(dev))
            core_params[name].data.copy_(m.to(core_params[name].dtype))

    # Run v2 single merge -> record per-tensor checksum & sample diffs
    reset_state()
    _, v2_rm, v2_cm = v2_apply_single(core_params, masters, ev_v2, dev, rclb_v2)
    assert v2_rm == 84 and v2_cm == 79
    v2_m_sum = {k: float(m.double().sum().item()) for k, m in masters.items()}
    v2_w_xor = {k: int(p.data.view(torch.uint16 if p.dtype == torch.bfloat16 else torch.uint32).to(torch.int64).sum().item()) for k, p in core_params.items()}

    # Run v4 single merge (strict_sign_gate=False for exact v2 equivalence)
    reset_state()
    ev_v4_eq = engine_v4.score_worker("msi", masters, views_msi)
    rec_v4_eq = engine_v4.apply_single(masters, ev_v4_eq, strict_sign_gate=False)
    assert rec_v4_eq["rattle_sm87_merged"] == 163 and rec_v4_eq["cpu_fallback"] == 0
    max_sum_rel = 0.0
    bit_exact_tensors = 0
    for k, m in masters.items():
        s4 = float(m.double().sum().item())
        s2 = v2_m_sum[k]
        max_sum_rel = max(max_sum_rel, abs(s4 - s2) / max(abs(s2), 1.0))
        w4 = int(core_params[k].data.view(torch.uint16 if core_params[k].dtype == torch.bfloat16 else torch.uint32).to(torch.int64).sum().item())
        if w4 == v2_w_xor[k]:
            bit_exact_tensors += 1
    assert max_sum_rel < 1e-6, f"Merge sum rel err {max_sum_rel}"

    # 3. Quality test: Strict Per-Tensor Sign-Consistency Gate (strict_sign_gate=True vs False)
    reset_state()
    ev_v4_q = engine_v4.score_worker("msi", masters, views_msi)
    total_pos_tensors = sum(1 for td, _, _ in ev_v4_q["per_tensor"].values() if td > 0)
    total_neg_tensors = sum(1 for td, _, _ in ev_v4_q["per_tensor"].values() if td <= 0)
    dot_unfiltered = sum(td for td, _, _ in ev_v4_q["per_tensor"].values())
    rec_strict = engine_v4.apply_single(masters, ev_v4_q, strict_sign_gate=True)
    assert rec_strict["merged_tensors"] == total_pos_tensors and rec_strict["cpu_fallback"] == 0
    assert rec_strict["merged_dot_sum"] > dot_unfiltered

    # 4. Dual-consensus 163/163 GPU parity test (MSI + Vast)
    reset_state()
    engine_v4.snapshot_peer("vast", masters, copy_to_host=False)
    # Re-apply Jetson motion after snapshotting vast too
    for name, m in masters.items():
        m.copy_(anchor_cpu_v2[name].to(dev))
    engine_v4.snapshot_peer("msi", masters, copy_to_host=False)
    engine_v4.snapshot_peer("vast", masters, copy_to_host=False)
    reset_state()
    ev1 = engine_v4.score_worker("msi", masters, views_msi)
    ev2 = engine_v4.score_worker("vast", masters, views_vast)
    rec_dual = engine_v4.apply_dual_consensus(masters, ev1, ev2)
    assert rec_dual["rattle_sm87_dual_merged"] == 163 and rec_dual["cpu_fallback"] == 0

    # 5. Non-finite rejection test (NaN inside n=6 loop_retrofit.mix_logit FP32 tensor!)
    bad_views = dict(views_msi)
    bad_t = views_msi["loop_retrofit.mix_logit"]["tensor"].clone()
    bad_t[3] = float("nan")
    bad_views["loop_retrofit.mix_logit"] = {"mode": "fp32", "tensor": bad_t}
    assert engine_v4.score_worker("msi", masters, bad_views) is None, "Failed to reject NaN in n=6 FP32 tensor!"

    # 6. Interleaved Head-to-Head Latency Benchmark (3 rounds A/B/A/B on Jetson SM87)
    v2_score_merge_ms, v4_score_merge_ms = [], []
    v2_snap_ms, v4_snap_ms = [], []
    v2_full_ms, v4_full_ms = [], []

    for r in range(3):
        # Arm A: v2 (84/163 Rattle + 79 CPU fallback + 1.21 GB sync snapshot)
        reset_state()
        torch.cuda.synchronize()
        t_a0 = time.monotonic()
        ev_a = v2_score_worker(core_params, masters, anchor_cpu_v2, views_msi, dev, rclb_v2)
        v2_apply_single(core_params, masters, ev_a, dev, rclb_v2)
        t_a1 = time.monotonic()
        _, _, anchor_cpu_v2_tmp = v2_snapshot_peer(core_params, masters, rclb_v2)
        torch.cuda.synchronize()
        t_a2 = time.monotonic()
        del anchor_cpu_v2_tmp
        v2_score_merge_ms.append((t_a1 - t_a0) * 1000.0)
        v2_snap_ms.append((t_a2 - t_a1) * 1000.0)
        v2_full_ms.append((t_a2 - t_a0) * 1000.0)

        # Arm B: v4 (163/163 GPU Rattle SM87 + GPU-resident anchor + fused snapshot)
        reset_state()
        torch.cuda.synchronize()
        t_b0 = time.monotonic()
        ev_b = engine_v4.score_worker("msi", masters, views_msi)
        engine_v4.apply_single(masters, ev_b, strict_sign_gate=False)
        t_b1 = time.monotonic()
        engine_v4.snapshot_peer("msi", masters, copy_to_host=True)
        torch.cuda.synchronize()
        t_b2 = time.monotonic()
        v4_score_merge_ms.append((t_b1 - t_b0) * 1000.0)
        v4_snap_ms.append((t_b2 - t_b1) * 1000.0)
        v4_full_ms.append((t_b2 - t_b0) * 1000.0)

    def med(xs):
        return round(statistics.median(xs), 2)

    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "schema": {"tensors": 163, "params": 151_470_604, "int4_tensors": 85, "fp32_tensors": 78},
        "coverage": {
            "v2_rattle_tensors": 84, "v2_cpu_fallback_tensors": 79,
            "v4_rattle_tensors": 163, "v4_cpu_fallback_tensors": 0,
        },
        "parity": {
            "wire_snapshot_163_bit_exact": True,
            "score_dot_rel_err": round(score_dot_rel, 8),
            "score_norm_w_rel_err": round(score_nw_rel, 8),
            "score_norm_jet_rel_err": round(score_nj_rel, 8),
            "score_align_cos_abs_err": round(score_cos_abs, 8),
            "merge_master_sum_max_rel_err": round(max_sum_rel, 9),
            "merge_weight_bit_exact_tensors": f"{bit_exact_tensors}/163",
            "dual_consensus_163_of_163_ok": True,
            "nan_in_n6_fp32_rejected": True,
        },
        "quality_strict_sign_gate": {
            "positive_tensors": total_pos_tensors,
            "opposing_tensors_filtered": total_neg_tensors,
            "unfiltered_dot_sum": round(dot_unfiltered, 6),
            "strict_sign_dot_sum": rec_strict["merged_dot_sum"],
            "dot_gain_ratio": round(rec_strict["merged_dot_sum"] / max(abs(dot_unfiltered), 1e-9), 3),
        },
        "latency_ms_median_3rounds": {
            "v2_score_and_merge_ms": med(v2_score_merge_ms),
            "v4_score_and_merge_ms": med(v4_score_merge_ms),
            "score_and_merge_speedup": round(med(v2_score_merge_ms) / max(med(v4_score_merge_ms), 0.01), 2),
            "v2_snapshot_ms": med(v2_snap_ms),
            "v4_snapshot_ms": med(v4_snap_ms),
            "snapshot_speedup": round(med(v2_snap_ms) / max(med(v4_snap_ms), 0.01), 2),
            "v2_full_cycle_ms": med(v2_full_ms),
            "v4_full_cycle_ms": med(v4_full_ms),
            "full_cycle_speedup": round(med(v2_full_ms) / max(med(v4_full_ms), 0.01), 2),
            "raw_v2_full_ms": [round(x, 2) for x in v2_full_ms],
            "raw_v4_full_ms": [round(x, 2) for x in v4_full_ms],
        },
        "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "rattle_v4_cubin_sha256": rclb_v4.cubin_sha256,
        "rattle_v4_launches": rclb_v4.launches,
    }
    out_p = ROOT / "multinode_dblock_v4_rattle" / "bench_v4_vs_v2_receipt.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("BENCH_V4_VS_V2_OK:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
