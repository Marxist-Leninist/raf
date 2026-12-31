#!/usr/bin/env python3
"""Rattle SM87 v4 100%-GPU (163/163 Tensors) Multi-Node CUDA Driver API wrapper.

Loads and verifies `rattle_clb_v4_sm87.sm87.cubin` (15 formally proved, zero-spill SM87 kernels).
Zero fallback to CPU for any of the 163 AGILLM-3 700M recurrent-core tensors (85 INT4 + 78 FP32,
covering both BF16 and FP32 parameter dtypes and arbitrary non-multiple-of-8 lengths like n=6).
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

import torch

DEFAULT_V4_DIR = Path(
    "/mnt/jetson-ssd/agillm3-700m-looped-pretrain/multinode_dblock_v4_rattle/rattle_clb_v4"
)

EXPECTED_KERNELS = (
    "rattle_clb_int4_stats_sm87",
    "rattle_clb_fp32_stats_sm87",
    "rattle_clb_int4_merge_bf16_sm87",
    "rattle_clb_int4_merge_f32_sm87",
    "rattle_clb_fp32_merge_bf16_sm87",
    "rattle_clb_fp32_merge_f32_sm87",
    "rattle_clb_int4_peer_dot_sm87",
    "rattle_clb_fp32_peer_dot_sm87",
    "rattle_clb_int4_dual_merge_bf16_sm87",
    "rattle_clb_int4_dual_merge_f32_sm87",
    "rattle_clb_fp32_dual_merge_bf16_sm87",
    "rattle_clb_fp32_dual_merge_f32_sm87",
    "rattle_clb_snapshot_master_fp16_sm87",
    "rattle_clb_snapshot_master_f32_sm87",
    "rattle_clb_pack_bf16_to_fp16_sm87",
)


class RattleCLBV4Driver:
    """Verified ctypes libcuda driver for all 15 Rattle SM87 v4 multi-node kernels."""

    def __init__(
        self,
        base_dir: Path | str = DEFAULT_V4_DIR,
        expected_sha256: Optional[str] = None,
    ) -> None:
        self.base = Path(base_dir)
        cubin_p = self.base / "rattle_clb_v4_sm87.sm87.cubin"
        receipt_p = self.base / "rattle_clb_v4_receipt.json"
        self.available = False
        self.cubin_sha256: Optional[str] = None
        self.launches = 0
        self.launches_by_kernel: Dict[str, int] = {k: 0 for k in EXPECTED_KERNELS}
        self._fns: Dict[str, C.c_void_p] = {}
        self._mod = None
        self._lib = None
        self._buf = None
        self.receipt: Dict = {}

        if not (cubin_p.is_file() and receipt_p.is_file()):
            return
        rec = json.loads(receipt_p.read_text(encoding="utf-8"))
        data = cubin_p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != rec.get("cubin_sha256"):
            raise RuntimeError(f"Rattle v4 CUBIN SHA mismatch: {sha} != {rec.get('cubin_sha256')}")
        if expected_sha256 and sha != expected_sha256:
            raise RuntimeError(f"Rattle v4 CUBIN pin mismatch: {sha} != {expected_sha256}")
        if (
            rec.get("antt_clean_rc") != 0
            or rec.get("antt_holes") != 0
            or rec.get("antt_axioms") != 0
            or rec.get("total_register_spills") != 0
        ):
            raise RuntimeError(f"Rattle v4 receipt failed formal verification gate: {rec}")

        torch.cuda.init()
        _ = torch.empty(1, device="cuda")
        lib = C.CDLL("libcuda.so.1")
        buf = C.create_string_buffer(data, len(data))
        mod = C.c_void_p()
        rc = lib.cuModuleLoadData(C.byref(mod), C.cast(buf, C.c_void_p))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed rc={rc}")
        for name in EXPECTED_KERNELS:
            fn = C.c_void_p()
            rc = lib.cuModuleGetFunction(C.byref(fn), mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            self._fns[name] = fn
        self._lib = lib
        self._buf = buf
        self._mod = mod
        self.cubin_sha256 = sha
        self.receipt = rec
        self.available = True

    def _launch(self, name: str, grid_x: int, block_x: int, args: list) -> None:
        arr = (C.c_void_p * len(args))(*[C.addressof(a) for a in args])
        stream = C.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        rc = self._lib.cuLaunchKernel(
            self._fns[name], int(grid_x), 1, 1, int(block_x), 1, 1, 0, stream, arr, None
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
        self.launches += 1
        self.launches_by_kernel[name] += 1

    @staticmethod
    def _ok16(t: torch.Tensor) -> bool:
        return t.is_cuda and t.is_contiguous() and (t.data_ptr() % 16 == 0)

    def int4_stats(
        self,
        q_packed_gpu: torch.Tensor,
        master_f32_gpu: torch.Tensor,
        anchor_f32_gpu: torch.Tensor,
        scale: float,
        out3_f32_gpu: torch.Tensor,
    ) -> None:
        n = master_f32_gpu.numel()
        assert n % 8 == 0 and self._ok16(master_f32_gpu) and self._ok16(anchor_f32_gpu)
        assert q_packed_gpu.is_cuda and q_packed_gpu.is_contiguous() and q_packed_gpu.numel() * 2 >= n
        bp = out3_f32_gpu.data_ptr()
        grid = (n // 8 + 255) // 256
        self._launch(
            "rattle_clb_int4_stats_sm87",
            grid,
            256,
            [
                C.c_uint64(bp),
                C.c_uint64(bp + 4),
                C.c_uint64(bp + 8),
                C.c_uint64(q_packed_gpu.data_ptr()),
                C.c_uint64(master_f32_gpu.data_ptr()),
                C.c_uint64(anchor_f32_gpu.data_ptr()),
                C.c_float(float(scale)),
                C.c_uint32(n),
            ],
        )

    def fp32_stats(
        self,
        delta_f32_gpu: torch.Tensor,
        master_f32_gpu: torch.Tensor,
        anchor_f32_gpu: torch.Tensor,
        out3_f32_gpu: torch.Tensor,
    ) -> None:
        n = master_f32_gpu.numel()
        assert delta_f32_gpu.is_cuda and delta_f32_gpu.is_contiguous() and delta_f32_gpu.dtype == torch.float32
        assert master_f32_gpu.is_cuda and master_f32_gpu.is_contiguous() and anchor_f32_gpu.is_cuda and anchor_f32_gpu.is_contiguous()
        bp = out3_f32_gpu.data_ptr()
        grid = (n + 255) // 256
        self._launch(
            "rattle_clb_fp32_stats_sm87",
            grid,
            256,
            [
                C.c_uint64(bp),
                C.c_uint64(bp + 4),
                C.c_uint64(bp + 8),
                C.c_uint64(delta_f32_gpu.data_ptr()),
                C.c_uint64(master_f32_gpu.data_ptr()),
                C.c_uint64(anchor_f32_gpu.data_ptr()),
                C.c_uint32(n),
            ],
        )

    def int4_merge(
        self,
        master_f32_gpu: torch.Tensor,
        weight_gpu: torch.Tensor,
        q_packed_gpu: torch.Tensor,
        alpha_scale: float,
    ) -> None:
        n = master_f32_gpu.numel()
        assert n % 8 == 0 and self._ok16(master_f32_gpu) and self._ok16(weight_gpu)
        fn = (
            "rattle_clb_int4_merge_bf16_sm87"
            if weight_gpu.dtype == torch.bfloat16
            else "rattle_clb_int4_merge_f32_sm87"
        )
        grid = (n // 8 + 255) // 256
        self._launch(
            fn,
            grid,
            256,
            [
                C.c_uint64(master_f32_gpu.data_ptr()),
                C.c_uint64(weight_gpu.data_ptr()),
                C.c_uint64(q_packed_gpu.data_ptr()),
                C.c_float(float(alpha_scale)),
                C.c_uint32(n),
            ],
        )

    def fp32_merge(
        self,
        master_f32_gpu: torch.Tensor,
        weight_gpu: torch.Tensor,
        delta_f32_gpu: torch.Tensor,
        alpha: float,
    ) -> None:
        n = master_f32_gpu.numel()
        assert delta_f32_gpu.is_cuda and delta_f32_gpu.is_contiguous() and delta_f32_gpu.dtype == torch.float32
        fn = (
            "rattle_clb_fp32_merge_bf16_sm87"
            if weight_gpu.dtype == torch.bfloat16
            else "rattle_clb_fp32_merge_f32_sm87"
        )
        grid = (n + 255) // 256
        self._launch(
            fn,
            grid,
            256,
            [
                C.c_uint64(master_f32_gpu.data_ptr()),
                C.c_uint64(weight_gpu.data_ptr()),
                C.c_uint64(delta_f32_gpu.data_ptr()),
                C.c_float(float(alpha)),
                C.c_uint32(n),
            ],
        )

    def int4_peer_dot(
        self,
        q1_gpu: torch.Tensor,
        q2_gpu: torch.Tensor,
        sc1: float,
        sc2: float,
        out3_f32_gpu: torch.Tensor,
        n: int,
    ) -> None:
        assert n % 8 == 0
        bp = out3_f32_gpu.data_ptr()
        grid = (n // 8 + 255) // 256
        self._launch(
            "rattle_clb_int4_peer_dot_sm87",
            grid,
            256,
            [
                C.c_uint64(bp),
                C.c_uint64(bp + 4),
                C.c_uint64(bp + 8),
                C.c_uint64(q1_gpu.data_ptr()),
                C.c_uint64(q2_gpu.data_ptr()),
                C.c_float(float(sc1)),
                C.c_float(float(sc2)),
                C.c_uint32(n),
            ],
        )

    def fp32_peer_dot(
        self,
        d1_gpu: torch.Tensor,
        d2_gpu: torch.Tensor,
        out3_f32_gpu: torch.Tensor,
    ) -> None:
        n = d1_gpu.numel()
        bp = out3_f32_gpu.data_ptr()
        grid = (n + 255) // 256
        self._launch(
            "rattle_clb_fp32_peer_dot_sm87",
            grid,
            256,
            [
                C.c_uint64(bp),
                C.c_uint64(bp + 4),
                C.c_uint64(bp + 8),
                C.c_uint64(d1_gpu.data_ptr()),
                C.c_uint64(d2_gpu.data_ptr()),
                C.c_uint32(n),
            ],
        )

    def int4_dual_merge(
        self,
        master_f32_gpu: torch.Tensor,
        weight_gpu: torch.Tensor,
        q1_gpu: torch.Tensor,
        q2_gpu: torch.Tensor,
        a1: float,
        a2: float,
    ) -> None:
        n = master_f32_gpu.numel()
        assert n % 8 == 0 and self._ok16(master_f32_gpu) and self._ok16(weight_gpu)
        fn = (
            "rattle_clb_int4_dual_merge_bf16_sm87"
            if weight_gpu.dtype == torch.bfloat16
            else "rattle_clb_int4_dual_merge_f32_sm87"
        )
        grid = (n // 8 + 255) // 256
        self._launch(
            fn,
            grid,
            256,
            [
                C.c_uint64(master_f32_gpu.data_ptr()),
                C.c_uint64(weight_gpu.data_ptr()),
                C.c_uint64(q1_gpu.data_ptr()),
                C.c_uint64(q2_gpu.data_ptr()),
                C.c_float(float(a1)),
                C.c_float(float(a2)),
                C.c_uint32(n),
            ],
        )

    def fp32_dual_merge(
        self,
        master_f32_gpu: torch.Tensor,
        weight_gpu: torch.Tensor,
        d1_gpu: torch.Tensor,
        d2_gpu: torch.Tensor,
        a1: float,
        a2: float,
    ) -> None:
        n = master_f32_gpu.numel()
        fn = (
            "rattle_clb_fp32_dual_merge_bf16_sm87"
            if weight_gpu.dtype == torch.bfloat16
            else "rattle_clb_fp32_dual_merge_f32_sm87"
        )
        grid = (n + 255) // 256
        self._launch(
            fn,
            grid,
            256,
            [
                C.c_uint64(master_f32_gpu.data_ptr()),
                C.c_uint64(weight_gpu.data_ptr()),
                C.c_uint64(d1_gpu.data_ptr()),
                C.c_uint64(d2_gpu.data_ptr()),
                C.c_float(float(a1)),
                C.c_float(float(a2)),
                C.c_uint32(n),
            ],
        )

    def snapshot_master(
        self,
        out_anchor_f32_gpu: torch.Tensor,
        out_wire_gpu: torch.Tensor,
        master_f32_gpu: torch.Tensor,
    ) -> None:
        n = master_f32_gpu.numel()
        if out_wire_gpu.dtype == torch.float16 and n % 8 == 0 and self._ok16(master_f32_gpu) and self._ok16(out_anchor_f32_gpu) and self._ok16(out_wire_gpu):
            grid = (n // 8 + 255) // 256
            self._launch(
                "rattle_clb_snapshot_master_fp16_sm87",
                grid,
                256,
                [
                    C.c_uint64(out_anchor_f32_gpu.data_ptr()),
                    C.c_uint64(out_wire_gpu.data_ptr()),
                    C.c_uint64(master_f32_gpu.data_ptr()),
                    C.c_uint32(n),
                ],
            )
        else:
            assert out_wire_gpu.dtype == torch.float32
            grid = (n + 255) // 256
            self._launch(
                "rattle_clb_snapshot_master_f32_sm87",
                grid,
                256,
                [
                    C.c_uint64(out_anchor_f32_gpu.data_ptr()),
                    C.c_uint64(out_wire_gpu.data_ptr()),
                    C.c_uint64(master_f32_gpu.data_ptr()),
                    C.c_uint32(n),
                ],
            )

    def pack_bf16_to_fp16(self, x_bf16_gpu: torch.Tensor) -> torch.Tensor:
        n = x_bf16_gpu.numel()
        assert n % 8 == 0 and self._ok16(x_bf16_gpu) and x_bf16_gpu.dtype == torch.bfloat16
        out = torch.empty_like(x_bf16_gpu, dtype=torch.float16)
        grid = (n // 8 + 255) // 256
        self._launch(
            "rattle_clb_pack_bf16_to_fp16_sm87",
            grid,
            256,
            [
                C.c_uint64(out.data_ptr()),
                C.c_uint64(x_bf16_gpu.data_ptr()),
                C.c_uint32(n),
            ],
        )
        return out
