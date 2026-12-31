#!/usr/bin/env python3
"""Native Rattle SM87 CUDA Driver API wrapper for AGILLM-3 700M Loop-Uncollapse CUBIN.

Loads rattle_uncollapse_sm87.cubin directly via libcuda.so (0 spills, 0 stack):
  - projected_clamp_loop_gates_master_bf16
  - seq_mono_weights_f32
"""
from __future__ import annotations
import ctypes, hashlib, math
from pathlib import Path
from typing import Dict, Optional
import torch


class RattleUncollapseDriver:
    def __init__(self, cubin_path: Optional[Path] = None, expected_sha256: Optional[str] = None):
        self.cubin_path = Path(cubin_path) if cubin_path is not None else (Path(__file__).resolve().parent / "rattle_uncollapse_sm87.cubin")
        raw = self.cubin_path.read_bytes()
        self.cubin_sha256 = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and self.cubin_sha256 != expected_sha256:
            raise RuntimeError(f"CUBIN sha256 mismatch: {self.cubin_sha256} != {expected_sha256}")
        self.total_launches = 0
        self.launches_by_kernel: Dict[str, int] = {
            "projected_clamp_loop_gates_master_bf16": 0,
            "seq_mono_weights_f32": 0,
        }
        # Ensure PyTorch initializes primary CUDA context on current device first
        _ = torch.empty(1, device="cuda")
        self._cuda = ctypes.CDLL("libcuda.so.1")
        self._mod = ctypes.c_void_p()
        rc = self._cuda.cuModuleLoadData(ctypes.byref(self._mod), ctypes.c_char_p(raw))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed rc={rc}")
        self._fns: Dict[str, ctypes.c_void_p] = {}
        for name in self.launches_by_kernel:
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
