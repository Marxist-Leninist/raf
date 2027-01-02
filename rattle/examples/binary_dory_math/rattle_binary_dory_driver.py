# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA Driver API loader and exact reference model for Rattle SM87/SM75 BinaryDoryMath kernels."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent

SM87_KERNELS = (
    "bipolar_sign_scale_f32",
    "relu2_ste_f32",
    "symlog4_step_u32",
    "binary_dory_elr_anchor_f32",
    "gdp_householder_step_f32",
    "binary_dory_soft_snr_step_f32",
    "binary_dory_elr_anchor_bf16x2",
)

SM75_KERNELS = (
    "bipolar_sign_scale_f32",
    "relu2_ste_f32",
    "symlog4_step_u32",
    "binary_dory_elr_anchor_f32",
    "gdp_householder_step_f32",
    "binary_dory_soft_snr_step_f32",
)


def _clamp_nan_floor(x: float, lo: float, hi: float) -> float:
    if math.isnan(x):
        return lo
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def ref_bipolar_sign(x: float) -> float:
    """Exact reference for `rattle_gpu_bipolar_sign_f32(x)`: +1.0 if x >= 0.0 else -1.0."""
    return 1.0 if (not math.isnan(x) and x >= 0.0) else -1.0


def ref_relu2(x: float) -> float:
    """Exact reference for `rattle_gpu_relu2_f32(x)`: max(x, 0)^2 (NaN -> 0.0)."""
    p = 0.0 if (math.isnan(x) or x <= 0.0) else x
    return p * p


def ref_ste_clip(grad: float, x: float, bound: float) -> float:
    """Exact reference for `rattle_gpu_ste_clip_f32(grad, x, bound)`."""
    if math.isnan(x) or math.isnan(bound):
        return 0.0
    return grad if abs(x) <= bound else 0.0


def ref_symlog4_step(rank: int, dir_up: int, move_ok: int) -> int:
    """Exact reference for `rattle_gpu_symlog4_step_u32(rank, dir_up, move_ok)`."""
    r = min(max(int(rank), 0), 15)
    if move_ok == 0:
        return r
    if dir_up != 0:
        return min(r + 1, 15)
    return max(r - 1, 0)


def ref_binary_dory_elr(
    h_in: float,
    h_prev: float,
    h_core: float,
    z_alpha: float,
    gamma: float,
    a_min: float,
    a_max: float,
) -> float:
    """Exact reference for `rattle_gpu_binary_dory_elr_f32`."""
    if math.isnan(z_alpha):
        alpha = a_min
    else:
        s = 0.5 * math.tanh(0.5 * z_alpha) + 0.5
        alpha = _clamp_nan_floor(a_min + (a_max - a_min) * s, a_min, a_max)
    g = _clamp_nan_floor(gamma, 0.0, 1.0)
    anchored = (1.0 - g) * h_core + g * h_in
    return (1.0 - alpha) * h_prev + alpha * anchored


def ref_gdp_householder_step(
    s_prev: float,
    k_dot_s: float,
    k_unit: float,
    v_write: float,
    alpha: float,
    beta: float,
) -> float:
    """Exact reference for `gdp_householder_step_f32`."""
    a_c = _clamp_nan_floor(alpha, 0.0, 0.9999)
    b_c = _clamp_nan_floor(beta, 0.0, 2.0)
    refl = s_prev - b_c * k_dot_s * k_unit
    return a_c * refl + b_c * v_write


def ref_soft_snr_step(
    rank: int,
    u_grad: float,
    rnd: float,
    inv_rms: float,
    z_min: float,
    z_flip: float,
    slope: float,
    p_max: float,
    flip_damp: float,
    loop_k_inv: float,
) -> int:
    """Exact reference for `binary_dory_soft_snr_step_f32`."""
    k_scale = _clamp_nan_floor(loop_k_inv, 0.0, 1.0)
    p_cap = _clamp_nan_floor(p_max, 0.0, 0.5)
    f_damp = _clamp_nan_floor(flip_damp, 0.0, 1.0)
    z = u_grad * inv_rms
    az = abs(z)
    dir_up = 1 if z < 0.0 else 0
    is_flip = (rank == 7 and dir_up != 0) or (rank == 8 and dir_up == 0)
    thr = z_flip if is_flip else z_min
    prob = min((az - thr) * slope, p_cap) if az > thr else 0.0
    if is_flip:
        prob = prob * f_damp * k_scale
    if rank == 0 or rank == 15:
        prob = prob * 0.25
    mv = 1 if rnd < prob else 0
    return ref_symlog4_step(rank, dir_up, mv)


class CudaBinaryDoryModule:
    """Zero-dependency ctypes wrapper around `libcuda.so` for Rattle-emitted PTX/CUBIN."""

    def __init__(self, image_path: Path | str, kernels: Iterable[str] | None = None) -> None:
        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self._check(self.libcuda.cuInit(0), "cuInit")
        self.module = ctypes.c_void_p()
        raw = Path(image_path).read_bytes()
        if str(image_path).endswith(".ptx"):
            raw = raw + b"\x00"
        self._check(self.libcuda.cuModuleLoadData(ctypes.byref(self.module), ctypes.c_char_p(raw)), "cuModuleLoadData")
        self.funcs: dict[str, ctypes.c_void_p] = {}
        for name in (kernels or SM75_KERNELS):
            fn = ctypes.c_void_p()
            self._check(
                self.libcuda.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("ascii")),
                f"cuModuleGetFunction({name})",
            )
            self.funcs[name] = fn

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver call {op} failed with CUresult={rc}")

    def launch(
        self,
        name: str,
        n: int,
        args: list[ctypes._SimpleCData],
        block: int = 256,
        stream: int = 0,
    ) -> None:
        if n <= 0:
            return
        grid = (n + block - 1) // block
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(
            self.libcuda.cuLaunchKernel(
                self.funcs[name],
                ctypes.c_uint(grid), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                ctypes.c_void_p(stream),
                ptrs,
                ctypes.c_void_p(0),
            ),
            f"cuLaunchKernel({name})",
        )
