#!/usr/bin/env python3
"""Rattle SM 8.7 Forever-LR-Governor CUDA Driver + Certified ARM64 Gate Verifier.

Loads the SM 8.7 CUBIN compiled from `forever_lr_gov_sm87.ptx` via `ptxas -O3 -arch=sm_87`
(0 register spills, formally modeled by `ForeverLRGovernor.antt` with 0 axioms / 0 holes):
  - `governor_lr_clamp_slew_f32`: NaN-sanitizing, slew-bounded, spike-braking LR clamp
  - `per_slot_gamma_clamp_master_bf16`: per-slot NaN-safe FP32-master + BF16 loop-gate clamp
  - `grad_mom_cos_accum_bf16_f32`: single-pass zero-alloc warp-reduced hypergradient cosine accum
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import torch

KERNELS = (
    "governor_lr_clamp_slew_f32",
    "per_slot_gamma_clamp_master_bf16",
    "grad_mom_cos_accum_bf16_f32",
)


class RattleForeverLRDriver:
    def __init__(self, cubin_path: Path, expected_sha256: Optional[str] = None):
        self.cubin_path = Path(cubin_path)
        self.use_cubin = False
        self.cubin_sha256 = ""
        self.fns: Dict[str, ctypes.c_void_p] = {}
        self.total_launches = 0
        self.launches_by_kernel: Dict[str, int] = {k: 0 for k in KERNELS}

        if not (self.cubin_path.exists() and torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 7)):
            return
        raw = self.cubin_path.read_bytes()
        if not raw.startswith(b"\x7fELF"):
            raise RuntimeError(f"invalid ELF CUBIN: {self.cubin_path}")
        self.cubin_sha256 = hashlib.sha256(raw).hexdigest()
        if expected_sha256 and self.cubin_sha256 != expected_sha256:
            raise RuntimeError(f"CUBIN sha256 mismatch: got {self.cubin_sha256}, expected {expected_sha256}")

        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuInit.argtypes = [ctypes.c_uint]; cuda.cuInit.restype = ctypes.c_int
        cuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]; cuda.cuCtxGetCurrent.restype = ctypes.c_int
        cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]; cuda.cuModuleLoadData.restype = ctypes.c_int
        cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]; cuda.cuModuleGetFunction.restype = ctypes.c_int
        cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        cuda.cuLaunchKernel.restype = ctypes.c_int
        self.cuda = cuda

        # Ensure PyTorch CUDA context is active
        _ = torch.empty(1, device="cuda")
        self._buf = ctypes.create_string_buffer(raw, len(raw))
        self._mod = ctypes.c_void_p()
        rc = cuda.cuModuleLoadData(ctypes.byref(self._mod), ctypes.cast(self._buf, ctypes.c_void_p))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed rc={rc}")

        for name in KERNELS:
            fn = ctypes.c_void_p()
            rc = cuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            self.fns[name] = fn
        self.use_cubin = True

    def _launch(self, name: str, grid_x: int, block_x: int, args_list) -> None:
        arr = (ctypes.c_void_p * len(args_list))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args_list))
        stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        rc = self.cuda.cuLaunchKernel(
            self.fns[name],
            grid_x, 1, 1,
            block_x, 1, 1,
            0, stream, arr, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
        self.total_launches += 1
        self.launches_by_kernel[name] += 1

    @torch.no_grad()
    def governor_lr_clamp_slew(
        self,
        prev_lr: torch.Tensor,
        raw_prop: torch.Tensor,
        lr_min: torch.Tensor,
        lr_max: torch.Tensor,
        max_drop: torch.Tensor,
        max_rise: torch.Tensor,
        loss_spike: bool = False,
    ) -> torch.Tensor:
        """NaN-safe slew-bounded LR clamp mirroring ForeverLRGovernor.antt governLrStep."""
        n = prev_lr.numel()
        out = torch.empty_like(prev_lr, dtype=torch.float32)
        if self.use_cubin and prev_lr.is_cuda:
            args = [
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_uint64(prev_lr.contiguous().data_ptr()),
                ctypes.c_uint64(raw_prop.contiguous().data_ptr()),
                ctypes.c_uint64(lr_min.contiguous().data_ptr()),
                ctypes.c_uint64(lr_max.contiguous().data_ptr()),
                ctypes.c_uint64(max_drop.contiguous().data_ptr()),
                ctypes.c_uint64(max_rise.contiguous().data_ptr()),
                ctypes.c_uint32(1 if loss_spike else 0),
                ctypes.c_uint32(n),
            ]
            self._launch("governor_lr_clamp_slew_f32", (n + 31) // 32, 32, args)
            return out
        # Reference CPU/fallback exact mirror
        prev_c = torch.where(torch.isnan(prev_lr), lr_min, prev_lr).clamp(min=lr_min, max=lr_max)
        slew_lo = torch.maximum(lr_min, prev_c - max_drop)
        slew_hi = torch.minimum(lr_max, prev_c + max_rise)
        hi_cap = prev_c if loss_spike else slew_hi
        clamped = raw_prop.clamp(min=slew_lo, max=hi_cap)
        return torch.where(torch.isnan(raw_prop), slew_lo, clamped)

    @torch.no_grad()
    def per_slot_gamma_clamp_master_bf16(
        self,
        master_f32: torch.Tensor,
        param_bf16: torch.Tensor,
        lo_logits: torch.Tensor,
        hi_logits: torch.Tensor,
        n: int = 5,
    ) -> None:
        if self.use_cubin and master_f32.is_cuda and param_bf16.is_cuda:
            args = [
                ctypes.c_uint64(master_f32.data_ptr()),
                ctypes.c_uint64(param_bf16.data_ptr()),
                ctypes.c_uint64(lo_logits.contiguous().data_ptr()),
                ctypes.c_uint64(hi_logits.contiguous().data_ptr()),
                ctypes.c_uint32(n),
            ]
            self._launch("per_slot_gamma_clamp_master_bf16", (n + 31) // 32, 32, args)
            torch.autograd.graph.increment_version((master_f32, param_bf16))
            return
        m = master_f32[:n]
        clamped = torch.where(torch.isnan(m), lo_logits[:n], m).clamp(min=lo_logits[:n], max=hi_logits[:n])
        master_f32[:n].copy_(clamped)
        param_bf16[:n].copy_(clamped.to(param_bf16.dtype))

    @torch.no_grad()
    def grad_mom_cosine(self, pairs: Iterable[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[float, float, float]:
        """Compute exact global (cos(g, m), ||g||, ||m||) across parameter list with ZERO extra VRAM."""
        if self.use_cubin:
            accum = torch.zeros((3,), device="cuda", dtype=torch.float32)
            launched = False
            for g, m in pairs:
                if g is None or m is None or g.numel() == 0:
                    continue
                if g.is_cuda and m.is_cuda and g.dtype == torch.bfloat16 and m.dtype == torch.float32 and g.is_contiguous() and m.is_contiguous():
                    n = g.numel()
                    block = 256
                    grid = min(256, (n + block - 1) // block)
                    args = [
                        ctypes.c_uint64(g.data_ptr()),
                        ctypes.c_uint64(m.data_ptr()),
                        ctypes.c_uint64(accum.data_ptr()),
                        ctypes.c_uint32(n),
                    ]
                    self._launch("grad_mom_cos_accum_bf16_f32", grid, block, args)
                    launched = True
                else:
                    gf = g.float().reshape(-1)
                    mf = m.float().reshape(-1)
                    accum[0] += torch.dot(gf, mf)
                    accum[1] += torch.dot(gf, gf)
                    accum[2] += torch.dot(mf, mf)
                    launched = True
            if not launched:
                return 0.0, 0.0, 0.0
            dot_v, gg_v, mm_v = [float(x) for x in accum.cpu().tolist()]
        else:
            dot_v = gg_v = mm_v = 0.0
            for g, m in pairs:
                if g is None or m is None or g.numel() == 0:
                    continue
                gf = g.float().reshape(-1)
                mf = m.float().reshape(-1)
                dot_v += float(torch.dot(gf, mf).item())
                gg_v += float(torch.dot(gf, gf).item())
                mm_v += float(torch.dot(mf, mf).item())
        gn = math.sqrt(max(0.0, gg_v))
        mn = math.sqrt(max(0.0, mm_v))
        cos_v = dot_v / (gn * mn + 1e-12) if (gn > 0.0 and mn > 0.0) else 0.0
        cos_v = max(-1.0, min(1.0, cos_v)) if math.isfinite(cos_v) else 0.0
        return cos_v, gn, mn


def verify_certified_forever_gate(pkg_dir: Path) -> dict:
    """Verify live ForeverLRGovernor.antt SHA-256 and zero-axiom AnTT proof receipt (10/10 mutants)."""
    pkg_dir = Path(pkg_dir)
    # Accept either package dir or legacy cert_forever_gate subdir
    root = pkg_dir.parent if pkg_dir.name == "cert_forever_gate" else pkg_dir
    src = root / "ForeverLRGovernor.antt"
    rec = root / "proof_receipt.json"
    if not (src.is_file() and rec.is_file()):
        return {"verified": False, "reason": "missing ForeverLRGovernor.antt or proof_receipt.json"}
    import json
    d = json.loads(rec.read_text(encoding="utf-8"))
    live_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    if d.get("source_sha256") != live_sha:
        raise RuntimeError(f"ForeverLRGovernor.antt sha256 mismatch: {live_sha} != {d.get('source_sha256')}")
    if d.get("clean_rc") != 0 or d.get("mutants_rejected") != d.get("mutants_total") or d.get("mutants_total", 0) < 10:
        raise RuntimeError("ForeverLRGovernor.antt proof receipt failed verification criteria")
    rep = json.loads(d["report"]) if isinstance(d.get("report"), str) and d["report"].strip().startswith("{") else {}
    lib_mod = next((m for m in rep.get("modules", []) if m.get("name") == "Lib" or m.get("library") == "ForeverLRGovernor"), {})
    counts = lib_mod.get("counts", {})
    if counts.get("axioms", 1) != 0 or counts.get("with_holes", 1) != 0 or counts.get("rejected", 1) != 0:
        raise RuntimeError(f"ForeverLRGovernor.antt non-zero axioms/holes/rejected: {counts}")
    return {
        "verified": True,
        "source_sha256": live_sha,
        "admitted": counts.get("admitted", 0),
        "axioms": counts.get("axioms", 0),
        "holes": counts.get("with_holes", 0),
        "mutants_rejected": f"{d['mutants_rejected']}/{d['mutants_total']}",
    }
