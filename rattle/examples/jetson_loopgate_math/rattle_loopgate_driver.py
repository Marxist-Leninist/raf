# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA Driver API loader, PyTorch autograd module, and reference model for Rattle SM87/SM75 LoopGateMath v2 kernels."""

from __future__ import annotations

import ctypes
import hashlib
import math
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent

SM87_KERNELS = (
    "loop_gate_forward_f32",
    "loop_gate_backward_barrier_f32",
    "loop_gate_adamw_projected_f32",
    "depth_budget_rescale_f32",
    "seq_mean_hinge_weights_f32",
    "loop_residual_affine_bf16x2",
    "elr_adaptive_delta_guarded_bf16x2",
    "loop_conn_residual_bf16x2",
)

SM75_KERNELS = (
    "loop_gate_forward_f32",
    "loop_gate_backward_barrier_f32",
    "loop_gate_adamw_projected_f32",
    "depth_budget_rescale_f32",
    "seq_mean_hinge_weights_f32",
    "elr_adaptive_delta_guarded_f32",
    "loop_conn_residual_f32",
)


def _clamp_nan_floor(x: float, lo: float, hi: float) -> float:
    """IEEE-754 maxNum(x, lo) then minNum(., hi): maps NaN/-inf -> lo, +inf -> hi."""
    if math.isnan(x):
        return lo
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def ref_loop_gate(z: float, g_min: float, g_max: float) -> float:
    """Exact reference for `rattle_gpu_loop_gate_f32(z, g_min, g_max)`."""
    if math.isnan(z):
        return g_min
    t = math.tanh(0.5 * z)
    s = 0.5 * t + 0.5
    g = g_min + (g_max - g_min) * s
    return _clamp_nan_floor(g, g_min, g_max)


def ref_loop_gate_deriv(z: float, g_min: float, g_max: float) -> float:
    """Exact interior Jacobian dg/dz = (g - g_min) * (g_max - g) / (g_max - g_min)."""
    span = max(g_max - g_min, 1.0e-6)
    g = ref_loop_gate(z, g_min, g_max)
    return max(g - g_min, 0.0) * max(g_max - g, 0.0) / span


def ref_barrier_grad(z: float, lambda_b: float) -> float:
    """Exact reference for `rattle_gpu_loop_barrier_grad_f32(z, lambda_b)`."""
    if math.isnan(z):
        return -lambda_b
    t = _clamp_nan_floor(math.tanh(0.5 * z), -1.0, 1.0)
    return t * lambda_b


def ref_softplus(x: float) -> float:
    """Exact overflow-free reference for `rattle_gpu_softplus_approx_f32(x)` (NaN -> 0.0)."""
    if math.isnan(x):
        return 0.0
    if x == float("-inf"):
        return 0.0
    if x == float("inf"):
        return float("inf")
    m = x if x > 0.0 else 0.0
    return m + math.log1p(math.exp(-abs(x)))


def ref_silu(x: float) -> float:
    """Exact reference for `rattle_gpu_silu_approx_f32(x)`."""
    if math.isnan(x):
        return float("nan")
    return x * (0.5 * math.tanh(0.5 * x) + 0.5)


def ref_elr_beta(gate_logit: float, state_alpha: float, beta_min: float, beta_max: float) -> float:
    """Exact reference for `rattle_gpu_elr_beta_f32(gate_logit, state_alpha, beta_min, beta_max)`."""
    if math.isnan(gate_logit) or math.isnan(state_alpha):
        return beta_min
    sig = 0.5 * math.tanh(0.5 * gate_logit) + 0.5
    sp = ref_softplus(state_alpha)
    raw = sig * sp
    return _clamp_nan_floor(raw, beta_min, beta_max)


def ref_elr_adaptive_delta(
    st: float,
    cu: float,
    gate_logit: float,
    state_alpha: float,
    exit_gate: float,
    beta_min: float,
    beta_max: float,
    is_first: bool,
) -> float:
    """Exact reference for `elr_adaptive_delta_guarded_{bf16x2,f32}` (Dory 2.0 ELR Eq. 2)."""
    beta = ref_elr_beta(gate_logit, state_alpha, beta_min, beta_max)
    eg = _clamp_nan_floor(exit_gate, 0.0, 1.0)
    delta = cu - st
    if is_first:
        return cu + eg * (beta - 1.0) * delta
    return st + eg * beta * delta


def ref_loop_conn_residual(
    h_cur: float,
    h_new: float,
    h_prev_loop: float,
    z_logit: float,
    g_min: float,
    g_max: float,
    alpha_sub: float,
) -> float:
    """Exact reference for `loop_conn_residual_{bf16x2,f32}` (Loop Connections arXiv:2612.48093v1)."""
    a = _clamp_nan_floor(alpha_sub, 0.0, 1.0)
    target = h_new - a * h_prev_loop
    g = ref_loop_gate(z_logit, g_min, g_max)
    return h_cur + g * (target - h_cur)


def ref_backward_barrier(z: float, dl_dg: float, g_min: float, g_max: float, lambda_b: float, grad_clip: float) -> float:
    dg = ref_loop_gate_deriv(z, g_min, g_max)
    clip_hi = abs(grad_clip)
    safe_grad = _clamp_nan_floor(dl_dg, -clip_hi, clip_hi)
    return safe_grad * dg + ref_barrier_grad(z, lambda_b)


def ref_adamw_projected(
    z: float,
    m: float,
    v: float,
    grad: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    bc1_inv: float,
    bc2_inv: float,
    z_lo: float,
    z_hi: float,
) -> tuple[float, float, float]:
    z_cur = _clamp_nan_floor(z, z_lo, z_hi)
    g = _clamp_nan_floor(grad, -1.0e4, 1.0e4)
    v_old = max(v, 0.0) if not math.isnan(v) else 0.0
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v_old + (1.0 - beta2) * (g * g)
    m_hat = m_new * bc1_inv
    v_hat = max(v_new * bc2_inv, 0.0)
    z_new = _clamp_nan_floor(z_cur - (lr * m_hat) / (math.sqrt(v_hat) + eps), z_lo, z_hi)
    m_proj = m_new
    if z_new <= z_lo and m_proj > 0.0:
        m_proj = 0.0
    if z_new >= z_hi and m_proj < 0.0:
        m_proj = 0.0
    return z_new, m_proj, v_new


def ref_depth_budget_rescale(gates: Iterable[float], b_max: float) -> tuple[list[float], tuple[float, float, float]]:
    clamped = [_clamp_nan_floor(g, 0.0, 0.999) for g in gates]
    total = sum(clamped)
    budget = max(b_max, 1.0e-6)
    alpha = min(budget / total, 1.0) if total > budget else 1.0
    out = [g * alpha for g in clamped]
    log2_ret = sum(math.log2(max(1.0 - g, 1.0e-6)) for g in out)
    return out, (total, alpha, log2_ret)


def ref_seq_mean_hinge_weights(
    seq_mean_k: list[float],
    seq_mean_1: list[float],
    targets: list[int],
    margin: float,
    scale: float,
    seq_len: int,
) -> list[float]:
    out = []
    for b in range(len(seq_mean_k)):
        active = ((seq_mean_k[b] - seq_mean_1[b]) + margin) > 0.0
        w = scale if active else 0.0
        for t in range(seq_len):
            tgt = targets[b * seq_len + t]
            out.append(0.0 if tgt == -100 else w)
    return out


def f32_to_bf16_bits(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return (u >> 16) | 0x0040
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding_bias) >> 16) & 0xFFFF


def bf16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def assemble_ptx_to_cubin(ptx_path: Path, arch: str = "sm_87", ptxas: str | None = None) -> tuple[bytes, str]:
    exe = ptxas or shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    with tempfile.TemporaryDirectory(prefix="rattle-loopgate-ptxas-") as td:
        out_cubin = Path(td) / f"loopgate_{arch}.cubin"
        proc = subprocess.run(
            [exe, "-O3", f"-arch={arch}", "-v", str(ptx_path), "-o", str(out_cubin)],
            capture_output=True,
            text=True,
            check=True,
        )
        return out_cubin.read_bytes(), proc.stderr


class RattleLoopGateDriver:
    """Thin CUDA Driver API wrapper for compiled `sm_87.ptx` or `sm_75.ptx` CUBINs."""

    def __init__(self, ptx_path: Path | None = None, arch: str = "sm_87", ptxas: str | None = None):
        self.arch = arch
        self.ptx_path = ptx_path or (HERE / ("sm_87.ptx" if arch != "sm_75" else "sm_75.ptx"))
        self.cubin_bytes, self.ptxas_info = assemble_ptx_to_cubin(self.ptx_path, arch=arch, ptxas=ptxas)
        self.cubin_sha256 = hashlib.sha256(self.cubin_bytes).hexdigest()
        self.cu = ctypes.CDLL("libcuda.so.1")
        self.cu.cuInit.argtypes = [ctypes.c_uint]
        self.cu.cuInit.restype = ctypes.c_int
        self.cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.cu.cuCtxGetCurrent.restype = ctypes.c_int
        self.cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.cu.cuDeviceGet.restype = ctypes.c_int
        self.cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        self.cu.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        self.cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        self.cu.cuCtxSetCurrent.restype = ctypes.c_int
        self.cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cu.cuModuleLoadData.restype = ctypes.c_int
        self.cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cu.cuModuleGetFunction.restype = ctypes.c_int
        self.cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.cu.cuLaunchKernel.restype = ctypes.c_int
        self.cu.cuCtxSynchronize.argtypes = []
        self.cu.cuCtxSynchronize.restype = ctypes.c_int
        self._check(self.cu.cuInit(0), "cuInit")
        ctx = ctypes.c_void_p()
        self._check(self.cu.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        self._owned_ctx = False
        if not ctx.value:
            dev = ctypes.c_int()
            self._check(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
            self._check(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
            self._check(self.cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            self._dev = dev
            self._owned_ctx = True
        self._mod = ctypes.c_void_p()
        self._check(
            self.cu.cuModuleLoadData(ctypes.byref(self._mod), ctypes.c_char_p(self.cubin_bytes)),
            "cuModuleLoadData",
        )
        names = SM75_KERNELS if arch == "sm_75" else SM87_KERNELS
        ptx_text = self.ptx_path.read_text("utf-8")
        self.param_types: dict[str, list[str]] = {}
        for m in re.finditer(r"\.visible \.entry (\w+)\(([^)]*)\)", ptx_text, re.DOTALL):
            self.param_types[m.group(1)] = re.findall(r"\.param\s+\.(\w+)", m.group(2))
        self.funcs: dict[str, ctypes.c_void_p] = {}
        for name in names:
            fn = ctypes.c_void_p()
            self._check(
                self.cu.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("ascii")),
                f"cuModuleGetFunction({name})",
            )
            self.funcs[name] = fn

    def _check(self, err: int, label: str) -> None:
        if err != 0:
            raise RuntimeError(f"CUDA driver error {err} in {label}")

    def launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[ctypes._SimpleCData],
        stream: int = 0,
    ) -> None:
        ptypes = self.param_types.get(name)
        if ptypes is not None:
            if len(args) != len(ptypes):
                raise ValueError(f"kernel {name} expects {len(ptypes)} arguments, got {len(args)}")
            _type_map = {"u64": (ctypes.c_uint64, ctypes.c_void_p), "u32": (ctypes.c_uint32, ctypes.c_int32), "f32": (ctypes.c_float,)}
            for idx, (arg, pt) in enumerate(zip(args, ptypes)):
                allowed = _type_map.get(pt)
                if allowed and not isinstance(arg, allowed):
                    raise TypeError(f"kernel {name} arg {idx} expects PTX .{pt}, got {type(arg).__name__}")
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(
            self.cu.cuLaunchKernel(
                self.funcs[name],
                ctypes.c_uint(grid[0]),
                ctypes.c_uint(grid[1]),
                ctypes.c_uint(grid[2]),
                ctypes.c_uint(block[0]),
                ctypes.c_uint(block[1]),
                ctypes.c_uint(block[2]),
                ctypes.c_uint(0),
                ctypes.c_void_p(stream),
                arr,
                None,
            ),
            f"cuLaunchKernel({name})",
        )

    def sync(self) -> None:
        self._check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")


def make_rattle_loop_gate_module(
    g_min: float = 0.06,
    g_max: float = 0.65,
    init_g: float = 0.20,
    lambda_b: float = 0.01,
    grad_clip: float = 10.0,
    alpha_sub: float = 0.0,
    driver: RattleLoopGateDriver | None = None,
) -> Any:
    """Create a drop-in PyTorch `nn.Module` implementing smooth affine-sigmoid loop gating,
    optional Loop Connections (`arXiv:2612.48093v1`), singularity-free log-barrier backward,
    and automatic SM 8.7 `bf16x2` Rattle kernel dispatch when a driver is provided."""
    import torch
    import torch.nn as nn

    if not (0.0 < g_min < g_max < 1.0):
        raise ValueError(f"require 0 < g_min < g_max < 1, got ({g_min}, {g_max})")
    a_clamped = _clamp_nan_floor(alpha_sub, 0.0, 1.0)
    s0 = max(1e-4, min(1.0 - 1e-4, (init_g - g_min) / (g_max - g_min)))
    z0 = math.log(s0 / (1.0 - s0))

    class _RattleLoopGateFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h_cur, h_new, h_prev_loop, z_logit):
            z_val = float(z_logit.detach().float().item())
            g_val = ref_loop_gate(z_val, g_min, g_max)
            use_rattle_bf16 = (
                driver is not None
                and driver.arch != "sm_75"
                and h_cur.is_cuda
                and h_cur.dtype == torch.bfloat16
                and h_new.dtype == torch.bfloat16
                and (h_cur.numel() % 2 == 0)
            )
            hc = h_cur.contiguous()
            hn = h_new.contiguous()
            hp = h_prev_loop.contiguous() if h_prev_loop is not None else None
            if use_rattle_bf16:
                out = torch.empty_like(hc)
                pairs = hc.numel() // 2
                stream = torch.cuda.current_stream(hc.device).cuda_stream
                if hp is not None and hp.dtype == torch.bfloat16 and a_clamped > 0.0:
                    driver.launch(
                        "loop_conn_residual_bf16x2",
                        ((pairs + 255) // 256, 1, 1),
                        (256, 1, 1),
                        [
                            ctypes.c_uint64(hc.data_ptr()),
                            ctypes.c_uint64(hn.data_ptr()),
                            ctypes.c_uint64(hp.data_ptr()),
                            ctypes.c_uint64(out.data_ptr()),
                            ctypes.c_float(z_val),
                            ctypes.c_float(g_min),
                            ctypes.c_float(g_max),
                            ctypes.c_float(a_clamped),
                            ctypes.c_uint32(pairs),
                        ],
                        stream=stream,
                    )
                else:
                    driver.launch(
                        "loop_residual_affine_bf16x2",
                        ((pairs + 255) // 256, 1, 1),
                        (256, 1, 1),
                        [
                            ctypes.c_uint64(hc.data_ptr()),
                            ctypes.c_uint64(hn.data_ptr()),
                            ctypes.c_uint64(out.data_ptr()),
                            ctypes.c_float(z_val),
                            ctypes.c_float(g_min),
                            ctypes.c_float(g_max),
                            ctypes.c_uint32(pairs),
                        ],
                        stream=stream,
                    )
            else:
                target = hn.float() if (hp is None or a_clamped == 0.0) else (hn.float() - a_clamped * hp.float())
                out = (hc.float() + g_val * (target - hc.float())).to(hc.dtype)
            ctx.save_for_backward(hc, hn, hp if hp is not None else torch.empty(0, device=hc.device), z_logit)
            ctx.has_prev = hp is not None and a_clamped > 0.0
            ctx.g_val = g_val
            return out

        @staticmethod
        def backward(ctx, grad_out):
            hc, hn, hp, z_logit = ctx.saved_tensors
            go = grad_out.float()
            g_val = ctx.g_val
            target = hn.float() - a_clamped * hp.float() if ctx.has_prev else hn.float()
            delta = target - hc.float()
            dl_dg = float((go * delta).sum().item())
            z_val = float(z_logit.detach().float().item())
            grad_z = ref_backward_barrier(z_val, dl_dg, g_min, g_max, lambda_b, grad_clip)
            grad_hc = ((1.0 - g_val) * go).to(hc.dtype)
            grad_hn = (g_val * go).to(hn.dtype)
            grad_hp = ((-g_val * a_clamped) * go).to(hp.dtype) if ctx.has_prev else None
            grad_z_t = torch.tensor(grad_z, dtype=z_logit.dtype, device=z_logit.device).reshape_as(z_logit)
            return grad_hc, grad_hn, grad_hp, grad_z_t

    class RattleAntiCollapseLoopGate(nn.Module):
        """Drop-in smooth affine-sigmoid recurrent loop gate with log-barrier & optional Loop Connections."""

        def __init__(self) -> None:
            super().__init__()
            self.g_min = float(g_min)
            self.g_max = float(g_max)
            self.lambda_b = float(lambda_b)
            self.grad_clip = float(grad_clip)
            self.alpha_sub = float(a_clamped)
            self.z_logit = nn.Parameter(torch.tensor(z0, dtype=torch.float32))

        @property
        def gate_value(self) -> float:
            return ref_loop_gate(float(self.z_logit.detach().item()), self.g_min, self.g_max)

        def forward(self, h_cur, h_new, h_prev_loop=None):
            return _RattleLoopGateFn.apply(h_cur, h_new, h_prev_loop, self.z_logit)

        @torch.no_grad()
        def project_adamw_momentum_(self, optimizer: Any, z_lo: float = -6.0, z_hi: float = 6.0) -> None:
            """Clamp `z_logit` into `[z_lo, z_hi]` and clear into-boundary AdamW momentum latch."""
            self.z_logit.clamp_(z_lo, z_hi)
            st = optimizer.state.get(self.z_logit)
            if not st or "exp_avg" not in st:
                return
            z_cur = float(self.z_logit.item())
            m_t = st["exp_avg"]
            m_val = float(m_t.item())
            if (z_cur <= z_lo and m_val > 0.0) or (z_cur >= z_hi and m_val < 0.0):
                m_t.zero_()

    return RattleAntiCollapseLoopGate()
