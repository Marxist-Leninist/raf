#!/usr/bin/env python3
"""Rattle SM87 v4 100%-GPU (163/163 Tensors) Multi-Node Merge & Snapshot Engine.

Drop-in high-speed, formally verified engine for AGILLM-3 700M 3-node training
(Jetson AGX Orin + MSI RTX 2060 + Vast GTX 1660S).

Key upgrades over multinode_dblock_v3/clb_3node_hub.py (v2):
  1. 163/163 (100%) GPU Rattle SM87 coverage: eliminates all 79 CPU fallback tensors
     (72 blocks.8..19 LN/bias FP32 + 6 loop_retrofit FP32 including n=6 + 1 INT4-FP32 loop_cond_up).
  2. Zero GPU->CPU->GPU 606 MB anchor bounce: stores exact FP32 peer anchors in a single
     16B-aligned GPU slab per peer (605.9 MB/peer, exact FP32 precision for dj = master - anchor).
  3. Fused single-pass snapshot: reads FP32 master ONCE to write BOTH GPU anchor AND flat
     wire buffer (exact wire-compatible with clb_wire.unpack_tensors_raw; zero pack_tensors_raw
     303 MB CPU concatenation copy).
  4. Single GPU->CPU readback per merge: ONE 163x3 (1.9 KB) .tolist() instead of 237+ .item() stalls.
  5. Optional strict per-tensor positive-alignment gate (strict_sign_gate=True): filters out
     individual opposing tensors (td <= 0) even inside globally positive rounds so every merged
     tensor satisfies <delta_merged, delta_jetson> > 0.
  6. InlineBridgeCapture helper: reuses (h_pre, h_step1, h_star) directly from microbatch 3
     during fast2 training (eliminates the redundant k_bridge=4/6 forward pass every 4 steps).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from rattle_clb_v4_driver import DEFAULT_V4_DIR, RattleCLBV4Driver


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


class PeerGPUSlab:
    """Contiguous GPU-resident exact-FP32 anchor slab + flat wire buffer for one worker peer."""

    def __init__(
        self,
        ordered_specs: List[Tuple[str, Tuple[int, ...], int, bool]],
        device: torch.device,
    ) -> None:
        # ordered_specs: [(name, shape, numel, wire_is_fp16), ...]
        self.device = device
        self.specs = ordered_specs
        self.anchor_slices: Dict[str, torch.Tensor] = {}
        self.wire_slices: Dict[str, torch.Tensor] = {}
        self.manifest: List[dict] = []

        # 1. Exact FP32 anchor slab on GPU (every slice 16B = 4-float aligned for v4 loads)
        anc_offsets: List[Tuple[str, int, int]] = []
        anc_cursor = 0
        for name, _shape, n, _is_fp16 in ordered_specs:
            anc_cursor = _align_up(anc_cursor, 4)
            anc_offsets.append((name, anc_cursor, n))
            anc_cursor += n
        self.anchor_slab = torch.empty(anc_cursor, device=device, dtype=torch.float32)
        for name, off, n in anc_offsets:
            self.anchor_slices[name] = self.anchor_slab[off : off + n]

        # 2. Exact flat wire byte buffer (matches clb_wire.pack_tensors_raw / unpack_tensors_raw)
        wire_offsets: List[Tuple[str, Tuple[int, ...], int, bool, int, int]] = []
        byte_cursor = 0
        for name, shape, n, is_fp16 in ordered_specs:
            bsize = n * (2 if is_fp16 else 4)
            wire_offsets.append((name, shape, n, is_fp16, byte_cursor, bsize))
            self.manifest.append({
                "name": name,
                "shape": list(shape),
                "dtype": "fp16" if is_fp16 else "fp32",
                "offset": byte_cursor,
                "nbytes": bsize,
            })
            byte_cursor += bsize
        self.total_wire_bytes = byte_cursor
        self.wire_slab_gpu = torch.empty(byte_cursor, device=device, dtype=torch.uint8)
        self.wire_host_pinned = torch.empty(byte_cursor, device="cpu", dtype=torch.uint8, pin_memory=True)
        for name, _shape, n, is_fp16, boff, bsize in wire_offsets:
            dt = torch.float16 if is_fp16 else torch.float32
            self.wire_slices[name] = self.wire_slab_gpu[boff : boff + bsize].view(dt)


class RattleCLBV4Engine:
    """100%-GPU (163/163 tensors) Rattle SM87 v4 multi-node scoring, merge, and snapshot engine."""

    def __init__(
        self,
        core_params: Dict[str, torch.nn.Parameter],
        driver: Optional[RattleCLBV4Driver] = None,
        v4_dir=DEFAULT_V4_DIR,
        alpha: float = 0.10,
        max_norm_ratio: float = 0.25,
        min_cos: float = 0.0,
        per_tensor_floor: float = -0.025,
        per_tensor_min_cos: float = 0.01,
        consensus_boost: float = 1.25,
        strict_sign_gate: bool = False,
    ) -> None:
        self.core_params = core_params
        self.drv = driver or RattleCLBV4Driver(v4_dir)
        if not self.drv.available:
            raise RuntimeError("RattleCLBV4Driver unavailable; build and verify v4 CUBIN first")
        first_p = next(iter(core_params.values()))
        self.device = first_p.device
        self.alpha = float(alpha)
        self.max_norm_ratio = float(max_norm_ratio)
        self.min_cos = float(min_cos)
        self.per_tensor_floor = float(per_tensor_floor)
        self.per_tensor_min_cos = float(per_tensor_min_cos)
        self.consensus_boost = float(consensus_boost)
        self.strict_sign_gate = bool(strict_sign_gate)

        # Canonical wire ordering: blocks (fp16, 16B aligned) first, loop_retrofit (f32, 4B aligned) second
        fp16_specs = []
        f32_specs = []
        for name, p in core_params.items():
            is_fp16 = not name.startswith("loop_retrofit.")
            spec = (name, tuple(p.shape), int(p.numel()), is_fp16)
            (fp16_specs if is_fp16 else f32_specs).append(spec)
        self.ordered_specs = fp16_specs + f32_specs
        self.ordered_names = [s[0] for s in self.ordered_specs]
        self.name_to_idx = {n: i for i, n in enumerate(self.ordered_names)}

        # Reusable GPU scratch for stats (163 x 3 = 1.9 KB) and dual-peer dot (3 floats)
        self._stats_buf = torch.zeros((len(self.ordered_names), 3), device=self.device, dtype=torch.float32)
        self._peer_buf = torch.zeros(3, device=self.device, dtype=torch.float32)

        # Reusable GPU staging slabs for incoming worker deltas (eliminates per-merge cudaMalloc!)
        self._peer_slabs: Dict[str, PeerGPUSlab] = {}
        self._int4_stage_bytes = sum((n + 1) // 2 for _, _, n, _ in self.ordered_specs if n > 4096)
        self._fp32_stage_elems = sum(n for _, _, n, _ in self.ordered_specs if n <= 4096)
        self._delta_stage: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def ensure_peer(self, worker_id: str) -> PeerGPUSlab:
        if worker_id not in self._peer_slabs:
            self._peer_slabs[worker_id] = PeerGPUSlab(self.ordered_specs, self.device)
            # Pre-allocate reusable per-peer delta staging buffers on GPU
            i4_buf = torch.empty(max(16, _align_up(self._int4_stage_bytes, 16)), device=self.device, dtype=torch.uint8)
            f32_buf = torch.empty(max(16, _align_up(self._fp32_stage_elems, 4)), device=self.device, dtype=torch.float32)
            self._delta_stage[worker_id] = (i4_buf, f32_buf)
        return self._peer_slabs[worker_id]

    @torch.no_grad()
    def snapshot_peer(
        self,
        worker_id: str,
        masters: Dict[str, torch.Tensor],
        copy_to_host: bool = True,
    ) -> Tuple[List[dict], Optional[memoryview]]:
        """Single-pass Rattle SM87 fused snapshot: master(f32) -> GPU anchor(f32) + flat wire buffer.

        Zero 606 MB GPU->CPU anchor copy. Zero pack_tensors_raw 303 MB CPU concat copy.
        """
        slab = self.ensure_peer(worker_id)
        for name, _shape, _n, _is_fp16 in self.ordered_specs:
            ms = masters[name]
            self.drv.snapshot_master(slab.anchor_slices[name], slab.wire_slices[name], ms)
        if not copy_to_host:
            return slab.manifest, None
        slab.wire_host_pinned.copy_(slab.wire_slab_gpu, non_blocking=True)
        torch.cuda.synchronize()
        return slab.manifest, memoryview(slab.wire_host_pinned.numpy())

    @torch.no_grad()
    def score_worker(
        self,
        worker_id: str,
        masters: Dict[str, torch.Tensor],
        views: Dict[str, dict],
    ) -> Optional[dict]:
        """100%-GPU (163/163 tensors) scoring via Rattle SM87 int4_stats + fp32_stats.

        Zero GPU->CPU master copies. Only ONE 1.9 KB readback for all 163 tensors.
        """
        slab = self.ensure_peer(worker_id)
        i4_stage, f32_stage = self._delta_stage[worker_id]
        self._stats_buf.zero_()

        cache: Dict[str, Tuple[str, torch.Tensor, float, int]] = {}
        i4_cur = 0
        f32_cur = 0
        int4_count = 0
        fp32_count = 0

        # Batch all small FP32 CPU deltas into one contiguous host copy -> 1 single H2D transfer
        fp32_items: List[Tuple[int, str, torch.Tensor, int]] = []
        for idx, name in enumerate(self.ordered_names):
            item = views.get(name)
            if item is None:
                return None
            ms = masters[name]
            n = ms.numel()
            if item["mode"] == "int4":
                sc = float(item["scale"])
                if not math.isfinite(sc):
                    return None
                pk_cpu = item["packed"]
                nb = pk_cpu.numel()
                i4_cur = _align_up(i4_cur, 16)
                q_gpu = i4_stage[i4_cur : i4_cur + nb]
                q_gpu.copy_(pk_cpu, non_blocking=True)
                i4_cur += nb
                self.drv.int4_stats(q_gpu, ms, slab.anchor_slices[name], sc, self._stats_buf[idx])
                cache[name] = ("int4", q_gpu, sc, n)
                int4_count += 1
            else:
                dt_cpu = item["tensor"].reshape(-1)
                if dt_cpu.dtype != torch.float32:
                    dt_cpu = dt_cpu.float()
                fp32_items.append((idx, name, dt_cpu, n))

        if fp32_items:
            flat_cpu = torch.cat([t for _, _, t, _ in fp32_items], dim=0)
            total_f32 = flat_cpu.numel()
            f32_slice = f32_stage[:total_f32]
            f32_slice.copy_(flat_cpu, non_blocking=True)
            for idx, name, _t, n in fp32_items:
                d_gpu = f32_slice[f32_cur : f32_cur + n]
                f32_cur += n
                self.drv.fp32_stats(d_gpu, masters[name], slab.anchor_slices[name], self._stats_buf[idx])
                cache[name] = ("fp32", d_gpu, 1.0, n)
                fp32_count += 1

        # ONE single 1.9 KB sync + readback for all 163 tensors
        rows = self._stats_buf.tolist()
        dot = 0.0
        sq_w = 0.0
        sq_j = 0.0
        per_tensor: Dict[str, Tuple[float, float, float]] = {}
        for name, (td, tsw, tsj) in zip(self.ordered_names, rows):
            if not (math.isfinite(td) and math.isfinite(tsw) and math.isfinite(tsj)):
                return None
            dot += td
            sq_w += tsw
            sq_j += tsj
            per_tensor[name] = (td, tsw, tsj)

        if not all(math.isfinite(v) for v in (dot, sq_w, sq_j)):
            return None
        norm_w = math.sqrt(max(sq_w, 0.0))
        norm_j = math.sqrt(max(sq_j, 0.0))
        align_cos = dot / max(norm_w * norm_j, 1e-12)
        return {
            "dot": dot,
            "norm_w": norm_w,
            "norm_jet": norm_j,
            "align_cos": align_cos,
            "per_tensor": per_tensor,
            "cache": cache,
            "rattle_int4_scored": int4_count,
            "rattle_fp32_scored": fp32_count,
            "cpu_fallback_scored": 0,
        }

    @torch.no_grad()
    def compute_peer_cos(self, cache1: dict, cache2: dict) -> float:
        """100%-GPU (163/163 tensors) peer-to-peer alignment cosine via Rattle SM87."""
        self._peer_buf.zero_()
        for name in self.ordered_names:
            c1 = cache1[name]
            c2 = cache2[name]
            if c1[0] == "int4" and c2[0] == "int4":
                self.drv.int4_peer_dot(c1[1], c2[1], c1[2], c2[2], self._peer_buf, c1[3])
            else:
                assert c1[0] == "fp32" and c2[0] == "fp32"
                self.drv.fp32_peer_dot(c1[1], c2[1], self._peer_buf)
        dot12, sq1, sq2 = self._peer_buf.tolist()
        return dot12 / max(math.sqrt(max(sq1, 1e-24)) * math.sqrt(max(sq2, 1e-24)), 1e-12)

    @torch.no_grad()
    def apply_single(
        self,
        masters: Dict[str, torch.Tensor],
        ev: dict,
        strict_sign_gate: Optional[bool] = None,
    ) -> dict:
        """100%-GPU (163/163 tensors) Rattle SM87 single-worker merge (zero CPU fallback)."""
        t0 = time.monotonic()
        use_strict = self.strict_sign_gate if strict_sign_gate is None else bool(strict_sign_gate)
        norm_w, norm_j, align_cos = ev["norm_w"], ev["norm_jet"], ev["align_cos"]
        if norm_j < 1e-6 or norm_w < 1e-12:
            return {"event": "delta_skipped_no_jetson_motion", "merged_tensors": 0, "rattle_sm87_merged": 0, "cpu_fallback": 0}

        per_tensor_mode = False
        if align_cos < self.min_cos:
            if align_cos < self.per_tensor_floor:
                return {"event": "delta_skipped_misaligned", "align_cos": round(align_cos, 4), "merged_tensors": 0, "rattle_sm87_merged": 0, "cpu_fallback": 0}
            per_tensor_mode = True

        ratio_cap = min(1.0, (self.max_norm_ratio * norm_j) / max(norm_w, 1e-12))
        eff_alpha = self.alpha * ratio_cap * (0.5 if per_tensor_mode else 1.0)
        merged = 0
        rattle_int4 = 0
        rattle_fp32 = 0
        merged_dot_sum = 0.0

        for name in self.ordered_names:
            td, tsw, tsj = ev["per_tensor"][name]
            tcos = td / max(math.sqrt(max(tsw, 1e-24)) * math.sqrt(max(tsj, 1e-24)), 1e-12)
            if per_tensor_mode:
                if td <= 0.0 or tsj <= 1e-12 or tcos < self.per_tensor_min_cos:
                    continue
            elif use_strict:
                if td <= 0.0 or tsj <= 1e-12:
                    continue
            p = self.core_params[name]
            ms = masters[name]
            kind, data, sc, _n = ev["cache"][name]
            if kind == "int4":
                self.drv.int4_merge(ms, p.data, data, eff_alpha * sc)
                rattle_int4 += 1
            else:
                self.drv.fp32_merge(ms, p.data, data, eff_alpha)
                rattle_fp32 += 1
            torch.autograd.graph.increment_version((ms, p))
            merged += 1
            merged_dot_sum += td

        torch.cuda.synchronize()
        merge_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "event": "delta_per_tensor_merged" if per_tensor_mode else ("delta_sign_consistent_merged" if use_strict else "delta_merged"),
            "merged_tensors": merged,
            "rattle_sm87_merged": rattle_int4 + rattle_fp32,
            "rattle_int4_merged": rattle_int4,
            "rattle_fp32_merged": rattle_fp32,
            "cpu_fallback": 0,
            "align_cos": round(align_cos, 5),
            "merged_dot_sum": round(merged_dot_sum, 6),
            "eff_alpha": round(eff_alpha, 5),
            "merge_ms": merge_ms,
        }

    @torch.no_grad()
    def apply_dual_consensus(
        self,
        masters: Dict[str, torch.Tensor],
        ev1: dict,
        ev2: dict,
    ) -> dict:
        """100%-GPU (163/163 tensors) Rattle SM87 dual-worker consensus merge."""
        t0 = time.monotonic()
        peer_cos = self.compute_peer_cos(ev1["cache"], ev2["cache"])
        boost = self.consensus_boost if peer_cos > 0.0 else 1.0
        a1 = min(0.50, self.alpha * boost * min(1.0, (self.max_norm_ratio * ev1["norm_jet"]) / max(ev1["norm_w"], 1e-12)))
        a2 = min(0.50, self.alpha * boost * min(1.0, (self.max_norm_ratio * ev2["norm_jet"]) / max(ev2["norm_w"], 1e-12)))
        r_i4 = 0
        r_f32 = 0
        for name in self.ordered_names:
            p = self.core_params[name]
            ms = masters[name]
            c1 = ev1["cache"][name]
            c2 = ev2["cache"][name]
            if c1[0] == "int4" and c2[0] == "int4":
                self.drv.int4_dual_merge(ms, p.data, c1[1], c2[1], a1 * c1[2], a2 * c2[2])
                r_i4 += 1
            else:
                self.drv.fp32_dual_merge(ms, p.data, c1[1], c2[1], a1, a2)
                r_f32 += 1
            torch.autograd.graph.increment_version((ms, p))
        torch.cuda.synchronize()
        return {
            "event": "delta_dual_consensus_merged",
            "merged_tensors": r_i4 + r_f32,
            "rattle_sm87_dual_merged": r_i4 + r_f32,
            "rattle_int4_dual": r_i4,
            "rattle_fp32_dual": r_f32,
            "cpu_fallback": 0,
            "peer_cos": round(peer_cos, 5),
            "consensus_boost": boost,
            "eff_alpha": (round(a1, 5), round(a2, 5)),
            "merge_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }


class InlineBridgeCapture:
    """Zero-extra-forward bridge latent capture from fast2 microbatch 3 (K=4 or K=6).

    Replaces the separate capture_coupled_bridge() forward pass (~0.60s every 4 steps)
    by copying detached [:2] slices of (h_pre, h_step1, h_star) directly into reusable
    pinned host FP16 buffers on the existing CUDA stream (~1.5 ms total).
    """

    def __init__(self, batch_rows: int = 2, seq_len: int = 512, hidden: int = 1024) -> None:
        shape = (batch_rows, seq_len, hidden)
        self.h_pre_cpu = torch.empty(shape, dtype=torch.float16, pin_memory=True)
        self.h_s1_cpu = torch.empty(shape, dtype=torch.float16, pin_memory=True)
        self.h_star_cpu = torch.empty(shape, dtype=torch.float16, pin_memory=True)
        self.ready_k: Optional[int] = None
        self.ready_step: int = -1

    @torch.no_grad()
    def record(self, step: int, k_core: int, h_pre: torch.Tensor, h_s1: torch.Tensor, h_star: torch.Tensor) -> None:
        r = min(self.h_pre_cpu.size(0), h_pre.size(0))
        t = min(self.h_pre_cpu.size(1), h_pre.size(1))
        self.h_pre_cpu[:r, :t].copy_(h_pre[:r, :t].detach().to(torch.float16), non_blocking=True)
        self.h_s1_cpu[:r, :t].copy_(h_s1[:r, :t].detach().to(torch.float16), non_blocking=True)
        self.h_star_cpu[:r, :t].copy_(h_star[:r, :t].detach().to(torch.float16), non_blocking=True)
        self.ready_k = int(k_core)
        self.ready_step = int(step)

    def consume(self) -> Optional[Tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.ready_k is None:
            return None
        torch.cuda.synchronize()
        out = (self.ready_step, self.ready_k, self.h_pre_cpu.clone(), self.h_s1_cpu.clone(), self.h_star_cpu.clone())
        self.ready_k = None
        return out
