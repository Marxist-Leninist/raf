#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Native Rattle SM87 CUDA Driver API wrapper for AGILLM-3 700M Loop-Uncollapse & Forever-LR CUBIN.

Loads rattle_uncollapse_sm87.cubin directly via libcuda.so (0 spills, 0 stack across all 5 kernels):
  1. projected_clamp_loop_gates_master_bf16 : FP32 master + BF16 mirror NaN-safe clamp & projected Adam m
  2. seq_mono_weights_f32                   : Block-reduced sequence-mean monotonic hinge weights
  3. projected_clamp_loop_gates_f32         : Native FP32 loop-gate NaN-safe clamp & projected Adam m
  4. fused_grad_scale_cos_bf16_f32          : Single-pass grad*=inv_s + (dot(g,m), ||g||^2, ||m||^2, nonfinite) [BF16]
  5. fused_grad_scale_cos_f32               : Single-pass grad*=inv_s + (dot(g,m), ||g||^2, ||m||^2, nonfinite) [FP32]
"""
from __future__ import annotations
import ctypes
import hashlib
import math
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple
import torch


class RattleUncollapseDriver:
    KERNELS = (
        "projected_clamp_loop_gates_master_bf16",
        "seq_mono_weights_f32",
        "projected_clamp_loop_gates_f32",
        "fused_grad_scale_cos_bf16_f32",
        "fused_grad_scale_cos_f32",
    )

    def __init__(self, cubin_path: Optional[Path] = None, expected_sha256: Optional[str] = None):
        self.cubin_path = (
            Path(cubin_path)
            if cubin_path is not None
            else (Path(__file__).resolve().parent / "rattle_uncollapse_sm87.cubin")
        )
        raw = self.cubin_path.read_bytes()
        self.cubin_sha256 = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and self.cubin_sha256 != expected_sha256:
            raise RuntimeError(f"CUBIN sha256 mismatch: {self.cubin_sha256} != {expected_sha256}")
        self.use_cubin = True
        self.total_launches = 0
        self.launches_by_kernel: Dict[str, int] = {k: 0 for k in self.KERNELS}

        _ = torch.empty(1, device="cuda")
        self._cuda = ctypes.CDLL("libcuda.so.1")
        self._mod = ctypes.c_void_p()
        rc = self._cuda.cuModuleLoadData(ctypes.byref(self._mod), ctypes.c_char_p(raw))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed rc={rc}")
        self._fns: Dict[str, ctypes.c_void_p] = {}
        for name in self.KERNELS:
            fn = ctypes.c_void_p()
            rc = self._cuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            self._fns[name] = fn

    def _launch(self, name: str, gx: int, bx: int, params: list) -> None:
        ptrs = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self._cuda.cuLaunchKernel(
            self._fns[name],
            ctypes.c_uint(gx), ctypes.c_uint(1), ctypes.c_uint(1),
            ctypes.c_uint(bx), ctypes.c_uint(1), ctypes.c_uint(1),
            ctypes.c_uint(0), stream, ptrs, ctypes.c_void_p(0),
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
        self.total_launches += 1
        self.launches_by_kernel[name] += 1

    @torch.no_grad()
    def projected_clamp_loop_gates_master_bf16(
        self,
        master_f32: torch.Tensor,
        param_bf16: torch.Tensor,
        mom_f32: Optional[torch.Tensor],
        gamma_min: float = 0.06,
        gamma_max: float = 0.65,
        n: int = 5,
    ) -> None:
        assert master_f32.is_cuda and master_f32.dtype == torch.float32 and master_f32.is_contiguous()
        assert param_bf16.is_cuda and param_bf16.dtype == torch.bfloat16 and param_bf16.is_contiguous()
        assert 0.0 < gamma_min < gamma_max < 1.0
        lo, hi = float(math.atanh(gamma_min)), float(math.atanh(gamma_max))
        mom_ptr = 0
        if mom_f32 is not None:
            assert mom_f32.is_cuda and mom_f32.dtype == torch.float32 and mom_f32.is_contiguous()
            mom_ptr = int(mom_f32.data_ptr())
        self._launch(
            "projected_clamp_loop_gates_master_bf16",
            1, 32,
            [
                ctypes.c_uint64(int(master_f32.data_ptr())),
                ctypes.c_uint64(int(param_bf16.data_ptr())),
                ctypes.c_uint64(mom_ptr),
                ctypes.c_float(lo),
                ctypes.c_float(hi),
                ctypes.c_uint32(int(n)),
            ],
        )

    @torch.no_grad()
    def projected_clamp_loop_gates_f32(
        self,
        param_f32: torch.Tensor,
        mom_f32: Optional[torch.Tensor],
        gamma_min: float = 0.06,
        gamma_max: float = 0.65,
        n: int = 5,
    ) -> None:
        """Native single-warp SM87 clamp + projected-Adam boundary m clearing for FP32 loop gates."""
        assert param_f32.is_cuda and param_f32.dtype == torch.float32 and param_f32.is_contiguous()
        assert 0.0 < gamma_min < gamma_max < 1.0
        lo, hi = float(math.atanh(gamma_min)), float(math.atanh(gamma_max))
        mom_ptr = 0
        if mom_f32 is not None:
            assert mom_f32.is_cuda and mom_f32.dtype == torch.float32 and mom_f32.is_contiguous()
            mom_ptr = int(mom_f32.data_ptr())
        self._launch(
            "projected_clamp_loop_gates_f32",
            1, 32,
            [
                ctypes.c_uint64(int(param_f32.data_ptr())),
                ctypes.c_uint64(mom_ptr),
                ctypes.c_float(lo),
                ctypes.c_float(hi),
                ctypes.c_uint32(int(n)),
            ],
        )

    @torch.no_grad()
    def seq_mono_weights_f32(
        self,
        tw: torch.Tensor,
        nll_k: torch.Tensor,
        nll_ref: torch.Tensor,
        B: int,
        T: int,
        lam: float,
        margin: float,
    ) -> torch.Tensor:
        tw_c = tw.contiguous()
        nk_c = nll_k.contiguous()
        nr_c = nll_ref.contiguous()
        assert tw_c.is_cuda and tw_c.dtype == torch.float32 and tw_c.numel() == B * T
        assert nk_c.is_cuda and nk_c.dtype == torch.float32 and nk_c.numel() == B * T
        assert nr_c.is_cuda and nr_c.dtype == torch.float32 and nr_c.numel() == B * T
        out_w = torch.empty_like(tw_c)
        inv_N = 1.0 / float(B * T)
        self._launch(
            "seq_mono_weights_f32",
            int(B), 256,
            [
                ctypes.c_uint64(int(out_w.data_ptr())),
                ctypes.c_uint64(int(tw_c.data_ptr())),
                ctypes.c_uint64(int(nk_c.data_ptr())),
                ctypes.c_uint64(int(nr_c.data_ptr())),
                ctypes.c_uint32(int(T)),
                ctypes.c_float(float(lam)),
                ctypes.c_float(float(margin)),
                ctypes.c_float(inv_N),
            ],
        )
        return out_w

    @torch.no_grad()
    def fused_grad_scale_cos_group(
        self,
        pairs: Iterable[Tuple[torch.Tensor, Optional[torch.Tensor]]],
        inv_s: float = 1.0,
    ) -> Tuple[float, float, float, float]:
        """Single-pass SM87 kernel over (grad, optional mom_f32) pairs:
        Scales grad *= inv_s in-place (when inv_s != 1.0) and returns exact (cos(g, m), gg_sum, mm_sum, nonfinite_count).
        Eliminates separate mul_, PyTorch FP32 torch.dot, and redundant clip_grad_norm_ DRAM reads.
        """
        accum = torch.zeros((4,), device="cuda", dtype=torch.float32)
        acc_ptr = int(accum.data_ptr())
        inv_f = float(inv_s)
        launched = False
        for g, m in pairs:
            if g is None or g.numel() == 0:
                continue
            n = int(g.numel())
            block = 256
            grid = min(256, (n + block - 1) // block)
            mom_ok = (m is not None and m.is_cuda and m.dtype == torch.float32 and m.is_contiguous() and m.numel() == n)
            mom_ptr = int(m.data_ptr()) if mom_ok else 0
            if g.is_cuda and g.is_contiguous() and g.dtype == torch.bfloat16:
                self._launch(
                    "fused_grad_scale_cos_bf16_f32",
                    grid, block,
                    [
                        ctypes.c_uint64(int(g.data_ptr())),
                        ctypes.c_uint64(mom_ptr),
                        ctypes.c_uint64(acc_ptr),
                        ctypes.c_float(inv_f),
                        ctypes.c_uint32(n),
                    ],
                )
                launched = True
            elif g.is_cuda and g.is_contiguous() and g.dtype == torch.float32:
                self._launch(
                    "fused_grad_scale_cos_f32",
                    grid, block,
                    [
                        ctypes.c_uint64(int(g.data_ptr())),
                        ctypes.c_uint64(mom_ptr),
                        ctypes.c_uint64(acc_ptr),
                        ctypes.c_float(inv_f),
                        ctypes.c_uint32(n),
                    ],
                )
                launched = True
            else:
                if inv_f != 1.0:
                    g.mul_(inv_f)
                gf = g.float().reshape(-1)
                accum[1] += torch.dot(gf, gf)
                if not torch.isfinite(gf).all():
                    accum[3] += 1.0
                if m is not None and m.numel() == n:
                    mf = m.float().reshape(-1)
                    accum[0] += torch.dot(gf, mf)
                    accum[2] += torch.dot(mf, mf)
                launched = True
        if not launched:
            return 0.0, 0.0, 0.0, 0.0
        dot_v, gg_v, mm_v, nf_v = [float(x) for x in accum.cpu().tolist()]
        gn = math.sqrt(max(0.0, gg_v))
        mn = math.sqrt(max(0.0, mm_v))
        cos_v = dot_v / (gn * mn + 1e-12) if (gn > 0.0 and mn > 0.0) else 0.0
        cos_v = max(-1.0, min(1.0, cos_v)) if math.isfinite(cos_v) else 0.0
        return cos_v, gg_v, mm_v, nf_v
