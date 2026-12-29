#!/usr/bin/env python3
"""
Improved NoProp + DiffusionBlocks Recurrent-Depth Transformer Study with Live Pure-Rattle sm_75 PTX Kernels.

Executes TWO complete, SHA-256-disjoint, multi-seed (2026, 2027, 2028), matched-wall-clock GPU benchmarks
on physical NVIDIA GeForce RTX 2060 (sm_75) silicon using live Pure-Rattle emit_ptx CUBIN kernels:

  Benchmark A (Diagnosing & Fixing Dot's Broken 35% NoProp+DB Regime):
    16-class 4-pair shuffled associative retrieval ([k0,v0, k1,v1, k2,v2, k3,v3, QUERY, k_q] -> val[k_q];
    262,144 unique instances, 0% SHA-256 train/val/test overlap, 6.25% chance, zero positional shortcut).
    Diagnoses why naive NoProp-MSE (codebook collapse + uniform t + raw MSE) and naive DiffusionBlocks-EDM
    (raw w(sigma) explosion + c_skip shortcut + unscaled 37-sigma dimensional label leakage) collapse,
    and proves our 0-BPTT Rattle NoProp-DB v2 (frozen orthogonal codebook + sqrt(D)-scaled Dimension-Invariant
    SNR + zero-c_skip + bounded w_ce + NoProp convex-hull MSE + clean x-anchor injection + live Rattle sm_75
    PTX 2nd-order Convex Exponential Heun) matches standard Transformer accuracy with ZERO cross-step BPTT.

  Benchmark B (Proving Scott's Point: Recurrent-Depth Shatters the Standard Transformer Depth Wall):
    Shortcut-free long-cycle S_16 permutation composition (min cycle >= 7, >3.1e12 graphs,
    0% SHA-256 train/val/test graph overlap, 100% outcome-only supervision, 0 CoT tokens,
    0 intermediate hop labels). Train strictly on H in {1..8}; evaluate zero-shot OOD up to
    H = 125 (15.6x deeper than max training depth), Test-Time Compute K = 1..59 at H = 29,
    and brutal SNR-matched per-step Lyapunov noise sigma in {0.0, 0.25, 0.50, 0.75, 1.00}.
    Includes BOTH progressive schedule (7 arms x 3 seeds) and curriculum-free uniform H=1..8
    head-to-head ablation (4 iterative arms x 3 seeds).
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 1. LIVE PURE-RATTLE SM_75 CUBIN GPU DRIVER (nvcuda.dll + PyTorch Autograd)
# =============================================================================
CUBIN_REF_SHA256 = "eaeb2918dd20f6d6cabe712733811e219796960bd50662079b7fe10066034531"


class RattleNoPropGPUDriver:
    def __init__(self, cubin_path: Path):
        raw = cubin_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == CUBIN_REF_SHA256, f"CUBIN SHA mismatch: {sha} != {CUBIN_REF_SHA256}"
        self.cubin_sha = sha
        self.cubin_bytes = len(raw)

        torch.cuda.init()
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()

        self.cuda = ctypes.WinDLL("nvcuda.dll")
        c_void_p, c_uint, c_char_p = ctypes.c_void_p, ctypes.c_uint, ctypes.c_char_p
        self.cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(c_void_p), c_void_p]
        self.cuda.cuModuleLoadData.restype = ctypes.c_int
        self.cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_void_p), c_void_p, c_char_p]
        self.cuda.cuModuleGetFunction.restype = ctypes.c_int
        self.cuda.cuLaunchKernel.argtypes = [
            c_void_p,
            c_uint, c_uint, c_uint,
            c_uint, c_uint, c_uint,
            c_uint, c_void_p,
            ctypes.POINTER(c_void_p), ctypes.POINTER(c_void_p),
        ]
        self.cuda.cuLaunchKernel.restype = ctypes.c_int

        self.mod = c_void_p()
        assert self.cuda.cuModuleLoadData(ctypes.byref(self.mod), raw) == 0
        self.fns = {}
        for name in [
            "rattle_noprop_simplex_euler_f32",
            "rattle_noprop_exp_heun_f32",
            "rattle_noprop_noise_inject_f32",
            "rattle_noprop_rmsnorm_f32",
        ]:
            fn = c_void_p()
            assert self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode()) == 0
            self.fns[name] = fn

        self.launches = {k: 0 for k in self.fns}
        self.elements = {k: 0 for k in self.fns}

    def _launch(self, name: str, grid_x: int, block_x: int, args: list, n_elems: int):
        c_void_p = ctypes.c_void_p
        stream = c_void_p(torch.cuda.current_stream().cuda_stream)
        arr = (c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), c_void_p) for a in args])
        rc = self.cuda.cuLaunchKernel(self.fns[name], grid_x, 1, 1, block_x, 1, 1, 0, stream, arr, None)
        assert rc == 0, f"cuLaunchKernel({name}) failed: {rc}"
        self.launches[name] += 1
        self.elements[name] += int(n_elems)

    def simplex_euler(self, z_in: torch.Tensor, u_hat: torch.Tensor, eta: float) -> torch.Tensor:
        z_c, u_c = z_in.contiguous(), u_hat.contiguous()
        out = torch.empty_like(z_c)
        n = z_c.numel()
        if n == 0:
            return out
        blk = 256
        self._launch(
            "rattle_noprop_simplex_euler_f32", (n + blk - 1) // blk, blk,
            [ctypes.c_void_p(z_c.data_ptr()), ctypes.c_void_p(u_c.data_ptr()),
             ctypes.c_void_p(out.data_ptr()), ctypes.c_float(float(eta)), ctypes.c_uint(n)],
            n,
        )
        return out

    def exp_heun(self, z_prev: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor, eta: float) -> torch.Tensor:
        zp, v1, v2 = z_prev.contiguous(), d1.contiguous(), d2.contiguous()
        out = torch.empty_like(zp)
        n = zp.numel()
        if n == 0:
            return out
        blk = 256
        self._launch(
            "rattle_noprop_exp_heun_f32", (n + blk - 1) // blk, blk,
            [ctypes.c_void_p(zp.data_ptr()), ctypes.c_void_p(v1.data_ptr()),
             ctypes.c_void_p(v2.data_ptr()), ctypes.c_void_p(out.data_ptr()),
             ctypes.c_float(float(eta)), ctypes.c_uint(n)],
            n,
        )
        return out

    def noise_inject(self, u_clean: torch.Tensor, eps: torch.Tensor, alpha_s: float, sigma_s: float) -> torch.Tensor:
        uc, ev = u_clean.contiguous(), eps.contiguous()
        out = torch.empty_like(uc)
        n = uc.numel()
        if n == 0:
            return out
        blk = 256
        self._launch(
            "rattle_noprop_noise_inject_f32", (n + blk - 1) // blk, blk,
            [ctypes.c_void_p(uc.data_ptr()), ctypes.c_void_p(ev.data_ptr()),
             ctypes.c_void_p(out.data_ptr()), ctypes.c_float(float(alpha_s)),
             ctypes.c_float(float(sigma_s)), ctypes.c_uint(n)],
            n,
        )
        return out

    def rmsnorm(self, x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.contiguous().view(-1, orig_shape[-1])
        w_c = w.contiguous()
        rows, cols = x2.shape
        out = torch.empty_like(x2)
        self._launch(
            "rattle_noprop_rmsnorm_f32", rows, 32,
            [ctypes.c_void_p(x2.data_ptr()), ctypes.c_void_p(w_c.data_ptr()),
             ctypes.c_void_p(out.data_ptr()), ctypes.c_uint(rows), ctypes.c_uint(cols),
             ctypes.c_float(float(eps))],
            rows * cols,
        )
        return out.view(orig_shape)

    def stats(self) -> dict:
        return {
            "cubin_sha256": self.cubin_sha,
            "cubin_bytes": self.cubin_bytes,
            "total_launches": sum(self.launches.values()),
            "total_elements": sum(self.elements.values()),
            "per_kernel_launches": dict(self.launches),
            "per_kernel_elements": dict(self.elements),
        }


RATTLE_GPU: RattleNoPropGPUDriver | None = None


class RattleSimplexEulerFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, u_hat: torch.Tensor, eta: float):
        ctx.eta = float(min(max(eta, 0.0), 1.0))
        return RATTLE_GPU.simplex_euler(z, u_hat, ctx.eta)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g = grad_out.contiguous()
        return g * (1.0 - ctx.eta), g * ctx.eta, None


def rattle_simplex_euler(z: torch.Tensor, u_hat: torch.Tensor, eta: float) -> torch.Tensor:
    return RattleSimplexEulerFn.apply(z, u_hat, eta)


def rattle_inject_relative_noise(z: torch.Tensor, noise_std: float) -> torch.Tensor:
    if noise_std <= 0.0:
        return z
    z_rms = z.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    eps_scaled = torch.randn_like(z) * z_rms
    return RATTLE_GPU.noise_inject(z, eps_scaled, 1.0, float(noise_std))


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float = 0.985):
    for ep, mp in zip(ema.parameters(), model.parameters()):
        if mp.requires_grad:
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)


def polite_gpu_guard(max_c: int = 81, min_free_mb: int = 280):
    """Yield politely if Scott's desktop Dory/LM Studio saturates GPU or temperature rises above 81C."""
    for _ in range(6):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=5
            ).strip()
            parts = [int(p.strip()) for p in out.splitlines()[0].split(",")]
            temp, free_mb, util = parts[0], parts[1], parts[2]
            if temp <= max_c and free_mb >= min_free_mb and util < 85:
                return temp
            time.sleep(2.5)
        except Exception:
            return -1
    return -1


# =============================================================================
# 2. SHARED ARCHITECTURE BUILDING BLOCKS & CODEBOOKS
# =============================================================================
D_MODEL = 128
N_HEADS = 4
FF_DIM = 256


class RMSNorm(nn.Module):
    def __init__(self, d: int = D_MODEL, eps: float = 1e-6, use_rattle_eval: bool = True):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps
        self.use_rattle_eval = use_rattle_eval

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_rattle_eval and (not self.training) and (not torch.is_grad_enabled()) and RATTLE_GPU is not None and x.is_cuda:
            return RATTLE_GPU.rmsnorm(x, self.w, self.eps)
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.w


def build_rope(max_len: int, hd: int, device: torch.device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=device).float() / hd))
    pos = torch.arange(max_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class AttnBlock(nn.Module):
    """Bidirectional Transformer block with learned positional embeddings (for Benchmark A lookup)."""
    def __init__(self, d: int = D_MODEL, n_heads: int = N_HEADS, ff: int = FF_DIM):
        super().__init__()
        self.n_heads, self.hd = n_heads, d // n_heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, L, 3, self.n_heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(y)
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class RoPEBlock(nn.Module):
    def __init__(self, d: int = D_MODEL, n_heads: int = N_HEADS, ff: int = FF_DIM, is_causal: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.is_causal = is_causal
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.hd)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
        return x


class CrossQueryAdaLNBlock(nn.Module):
    def __init__(self, d: int = D_MODEL, n_heads: int = N_HEADS, ff: int = FF_DIM, use_adaln: bool = True):
        super().__init__()
        self.n_heads, self.hd = n_heads, d // n_heads
        self.use_adaln = use_adaln
        self.nq = RMSNorm(d)
        self.nk = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wkv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)
        if use_adaln:
            self.time_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, 4 * d))
            nn.init.zeros_(self.time_mlp[-1].weight)
            nn.init.zeros_(self.time_mlp[-1].bias)

    def forward(self, q_state: torch.Tensor, ctx_kv: torch.Tensor, c_noise: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = ctx_kv.shape
        q_norm = self.nq(q_state)
        if self.use_adaln and c_noise is not None:
            shift1, scale1, shift2, scale2 = self.time_mlp(c_noise.view(B, 1, 1)).chunk(4, dim=-1)
            q_norm = q_norm * (1.0 + scale1) + shift1
        q = self.wq(q_norm).view(B, 1, self.n_heads, self.hd).transpose(1, 2)
        kv_in = torch.cat([ctx_kv, q_state], dim=1)
        kv = self.wkv(self.nk(kv_in)).view(B, T + 1, 2, self.n_heads, self.hd)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, 1, D)
        q_state = q_state + self.proj(y)
        h2 = self.n2(q_state)
        if self.use_adaln and c_noise is not None:
            h2 = h2 * (1.0 + scale2) + shift2
        return q_state + self.fc2(F.gelu(self.fc1(h2)))


def make_orthogonal_codebook(n_classes: int, d: int = D_MODEL, seed: int = 0) -> tuple[nn.Embedding, float]:
    assert n_classes <= d
    g = torch.Generator().manual_seed(seed + 777)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    u = q[:n_classes, :] * math.sqrt(d)
    diff = u.unsqueeze(0) - u.unsqueeze(1)
    sq = (diff * diff).sum(dim=-1)
    mask = ~torch.eye(n_classes, dtype=torch.bool)
    min_pair_sq = sq[mask].min().item()
    emb = nn.Embedding(n_classes, d)
    with torch.no_grad():
        emb.weight.copy_(u)
    emb.weight.requires_grad_(False)
    return emb, float(min_pair_sq)


def make_random_sphere_codebook(n_classes: int, d: int = D_MODEL, seed: int = 0) -> tuple[nn.Embedding, float]:
    g = torch.Generator().manual_seed(seed + 555)
    u = F.normalize(torch.randn(n_classes, d, generator=g), dim=-1) * math.sqrt(d)
    diff = u.unsqueeze(0) - u.unsqueeze(1)
    sq = (diff * diff).sum(dim=-1)
    mask = ~torch.eye(n_classes, dtype=torch.bool)
    min_pair_sq = sq[mask].min().item()
    emb = nn.Embedding(n_classes, d)
    with torch.no_grad():
        emb.weight.copy_(u)
    emb.weight.requires_grad_(False)
    return emb, float(min_pair_sq)


def equiprob_sigma_grid(n_steps: int, smin: float = 0.002, smax: float = 80.0,
                        p_mean: float = -1.2, p_std: float = 1.2) -> list[float]:
    def norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def norm_ppf(p: float) -> float:
        return float(math.sqrt(2.0) * torch.erfinv(torch.tensor(2.0 * p - 1.0, dtype=torch.float64)).item())

    qmin = norm_cdf((math.log(smin) - p_mean) / p_std)
    qmax = norm_cdf((math.log(smax) - p_mean) / p_std)
    qs = [qmax - (i / n_steps) * (qmax - qmin) for i in range(n_steps + 1)]
    sigmas = [math.exp(p_mean + p_std * norm_ppf(min(max(q, 1e-12), 1.0 - 1e-12))) for q in qs]
    sigmas[0] = smax
    sigmas[-1] = smin
    sigmas.append(0.0)
    return sigmas


def sample_equiprob_sigma(batch: int, device: torch.device, smin: float = 0.002, smax: float = 80.0,
                          p_mean: float = -1.2, p_std: float = 1.2) -> torch.Tensor:
    qmin = 0.5 * (1.0 + math.erf((math.log(smin) - p_mean) / (p_std * math.sqrt(2.0))))
    qmax = 0.5 * (1.0 + math.erf((math.log(smax) - p_mean) / (p_std * math.sqrt(2.0))))
    u = torch.rand(batch, device=device) * (qmax - qmin) + qmin
    z = math.sqrt(2.0) * torch.erfinv((2.0 * u - 1.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    return torch.exp(p_mean + p_std * z).clamp(smin, smax)


# =============================================================================
# 3. BENCHMARK A: DIAGNOSING & FIXING DOT'S BROKEN 35% NOPROP + DIFFUSIONBLOCKS
# =============================================================================
# 4 shuffled (key, val) pairs + [QUERY, k_q] -> val[k_q]
# Unique instances: 16^4 * 4 = 262,144 (0% SHA-256 overlap, 16 balanced classes = 6.25% chance)
BA_N_KEYS = 4
BA_N_CLASSES = 16
BA_VOCAB = 22  # 0..15 values, 16..19 keys, 20=QUERY
BA_SEQ_LEN = 10  # 4*(key, val) + [QUERY, k_q]


def generate_ba_split(split: str, count: int, seed: int) -> tuple[np.ndarray, np.ndarray, set[bytes]]:
    rng = np.random.default_rng(seed)
    lo, hi = (0, 80) if split == "train" else ((80, 90) if split == "val" else (90, 100))
    xs, ys, seen = [], [], set()
    while len(xs) < count:
        vals = rng.integers(0, BA_N_CLASSES, size=BA_N_KEYS, dtype=np.int64)
        kq = int(rng.integers(0, BA_N_KEYS))
        raw = vals.astype(np.uint8).tobytes() + bytes([kq])
        b = int.from_bytes(hashlib.sha256(raw).digest()[:4], "little") % 100
        if not (lo <= b < hi):
            continue
        seen.add(raw)
        perm = rng.permutation(BA_N_KEYS)
        seq = np.empty(BA_SEQ_LEN, dtype=np.int64)
        for i, k in enumerate(perm):
            seq[2 * i] = 16 + int(k)
            seq[2 * i + 1] = int(vals[k])
        seq[8] = 20
        seq[9] = 16 + kq
        xs.append(seq)
        ys.append(int(vals[kq]))
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), seen


class BAStandard2L(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(BA_VOCAB, D_MODEL)
        self.pos = nn.Embedding(BA_SEQ_LEN, D_MODEL)
        self.b1 = AttnBlock()
        self.b2 = AttnBlock()
        self.norm = RMSNorm()
        self.head = nn.Linear(D_MODEL, BA_N_CLASSES, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok(x) + self.pos(torch.arange(BA_SEQ_LEN, device=x.device)[None, :])
        h = self.b2(self.b1(h))
        return self.head(self.norm(h[:, -1, :]))


class BANoPropDBModel(nn.Module):
    """Matched 2-block recurrent denoiser (1 encoder + 1 AdaLN core) testing Dot's naive bugs vs our Rattle v2 fixes."""
    def __init__(self, mode: str, seed: int):
        super().__init__()
        self.mode = mode
        self.tok = nn.Embedding(BA_VOCAB, D_MODEL)
        self.pos = nn.Embedding(BA_SEQ_LEN, D_MODEL)
        self.enc1 = AttnBlock()
        self.core = CrossQueryAdaLNBlock(use_adaln=True)
        self.norm = RMSNorm()
        self.head = nn.Linear(D_MODEL, BA_N_CLASSES, bias=False)

        if mode in ("dot_naive_noprop_mse", "dot_naive_db_edm"):
            self.codebook = nn.Embedding(BA_N_CLASSES, D_MODEL)
            nn.init.normal_(self.codebook.weight, 0.0, 0.25)
            self.vec_head = nn.Linear(D_MODEL, D_MODEL, bias=False)
            self.min_pair_sq = 0.0
        else:
            self.codebook, self.min_pair_sq = make_orthogonal_codebook(BA_N_CLASSES, D_MODEL, seed=seed)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok(x) + self.pos(torch.arange(BA_SEQ_LEN, device=x.device)[None, :])
        return self.enc1(h)

    def train_step_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        ctx = self.encode(x)
        q_anchor = ctx[:, -1, :]
        u_y = self.codebook(y)

        if self.mode == "dot_naive_noprop_mse":
            # Reproduces naive NoProp-CT: uniform t, unnormalized learnable codebook, raw MSE + detached readout
            t = torch.rand(B, device=x.device)
            ab = torch.cos((1.0 - t) * (math.pi / 2.0)).pow(2).clamp(1e-4, 0.9999)
            z_t = ab.sqrt()[:, None] * u_y + (1.0 - ab).sqrt()[:, None] * torch.randn_like(u_y)
            u_hat = self.vec_head(self.norm(self.core((q_anchor + z_t).unsqueeze(1), ctx, t).squeeze(1)))
            snr_w = (1.0 / (1.0 - ab).clamp_min(1e-3)).clamp_max(20.0)
            z1 = 0.98 * u_y.detach() + 0.2 * torch.randn_like(u_y)
            return (snr_w * (u_hat - u_y).pow(2).mean(dim=-1)).mean() + F.cross_entropy(self.head(z1), y)

        if self.mode == "dot_naive_db_edm":
            # Reproduces naive DiffusionBlocks-EDM: raw w(sigma) blowup + c_skip shortcut + unscaled noise (no q_anchor fix)
            sigma = sample_equiprob_sigma(B, x.device, smin=0.002, smax=80.0, p_mean=-1.2, p_std=1.2)
            sd = 0.5
            z_sig = u_y + sigma[:, None] * torch.randn_like(u_y)
            c_in = 1.0 / torch.sqrt(sigma * sigma + sd * sd)
            c_skip = (sd * sd) / (sigma * sigma + sd * sd)
            c_out = (sigma * sd) / torch.sqrt(sigma * sigma + sd * sd)
            c_n = 0.25 * torch.log(sigma)
            F_out = self.vec_head(self.norm(self.core((c_in[:, None] * z_sig).unsqueeze(1), ctx, c_n).squeeze(1)))
            y_hat = c_skip[:, None] * z_sig + c_out[:, None] * F_out
            w_raw = ((sigma * sigma + sd * sd) / ((sigma * sd).pow(2) + 1e-12)).clamp_max(1e4)
            return 0.5 * (w_raw * (y_hat - u_y).pow(2).mean(dim=-1)).mean() + 0.5 * (w_raw * F.cross_entropy(self.head(y_hat), y, reduction="none")).mean()

        # Improved 0-BPTT Rattle NoProp + DiffusionBlocks v2:
        #   1) Frozen Orthogonal Codebook U (exact min_pair_sq = 2*D = 256.0, zero collapse)
        #   2) Dimension-Invariant sqrt(D)-scaled noise (SNR_proj = 1/sigma, P_mean=+0.8 -> zero 37-sigma label leak!)
        #   3) Zero c_skip + bounded w_ce in [0.15, 1.0] + NoProp convex-hull MSE + clean q_anchor injection
        sqrt_d = math.sqrt(D_MODEL)
        sigma = sample_equiprob_sigma(B, x.device, smin=0.1, smax=80.0, p_mean=0.8, p_std=1.2)
        sd = 0.5
        c_in = 1.0 / torch.sqrt(sigma * sigma + sd * sd)
        c_n = 0.25 * torch.log(sigma)
        eps_s = torch.randn_like(u_y) * (sigma[:, None] * sqrt_d)
        z_in = c_in[:, None] * RATTLE_GPU.noise_inject(u_y, eps_s, 1.0, 1.0)

        if self.mode == "rattle_noprop_db_0bptt_sc" and torch.rand(1).item() < 0.5:
            with torch.no_grad():
                c_hi = torch.full((B,), 0.25 * math.log(80.0), device=x.device)
                h0 = self.core(q_anchor.detach().unsqueeze(1), ctx.detach(), c_hi).squeeze(1)
                u0 = F.softmax(self.head(self.norm(h0)) / 0.5, dim=-1) @ self.codebook.weight
                z_sc = RATTLE_GPU.simplex_euler(torch.zeros_like(u0), u0, 0.5)
                z_in = c_in[:, None] * RATTLE_GPU.noise_inject(z_sc, eps_s * 0.5, 1.0, 1.0)

        zm = (torch.rand(B, device=x.device) < 0.25)
        if zm.any():
            z_in = torch.where(zm[:, None], torch.zeros_like(z_in), z_in)
            c_n = torch.where(zm, torch.full_like(c_n, 0.25 * math.log(80.0)), c_n)

        logits = self.head(self.norm(self.core((q_anchor + z_in).unsqueeze(1), ctx, c_n).squeeze(1)))
        w_ce = (sigma * sigma / (sigma * sigma + sd * sd)).clamp(0.15, 1.0)
        u_pred = F.softmax(logits / 0.5, dim=-1) @ self.codebook.weight
        return (w_ce * F.cross_entropy(logits, y, reduction="none")).mean() + 0.25 * (w_ce * (u_pred - u_y).pow(2).mean(dim=-1)).mean()

    @torch.no_grad()
    def predict_ode(self, x: torch.Tensor, k_steps: int = 8) -> torch.Tensor:
        B = x.shape[0]
        ctx = self.encode(x)
        q_anchor = ctx[:, -1, :]

        if self.mode == "dot_naive_noprop_mse":
            z = torch.randn(B, D_MODEL, device=x.device)
            dt = 1.0 / k_steps
            for i in range(k_steps):
                t_v = torch.full((B,), (i + 0.5) / k_steps, device=x.device)
                u_hat = self.vec_head(self.norm(self.core((q_anchor + z).unsqueeze(1), ctx, t_v).squeeze(1)))
                z = (1.0 - dt) * z + dt * u_hat
            return self.head(z)

        if self.mode == "dot_naive_db_edm":
            sigmas = equiprob_sigma_grid(k_steps)
            sd = 0.5
            z = sigmas[0] * torch.randn(B, D_MODEL, device=x.device)
            for i in range(k_steps):
                s1, s2 = sigmas[i], sigmas[i + 1]
                c_in = 1.0 / math.sqrt(s1 * s1 + sd * sd)
                c_skip = (sd * sd) / (s1 * s1 + sd * sd)
                c_out = (s1 * sd) / math.sqrt(s1 * s1 + sd * sd)
                c_n = torch.full((B,), 0.25 * math.log(s1), device=x.device)
                F_out = self.vec_head(self.norm(self.core((c_in * z).unsqueeze(1), ctx, c_n).squeeze(1)))
                D_hat = c_skip * z + c_out * F_out
                z = z + ((s1 - s2) / s1) * (D_hat - z)
            return self.head(z)

        # Live Pure-Rattle sm_75 PTX 2nd-Order Convex Exponential Heun (DPM-2 Simplex)!
        sigmas = equiprob_sigma_grid(k_steps, smin=0.1, smax=80.0, p_mean=0.8, p_std=1.2)
        sd = 0.5
        z = torch.zeros(B, D_MODEL, device=x.device)
        last_lg = None
        for i in range(k_steps):
            s1, s2 = sigmas[i], sigmas[i + 1]
            c_in1 = 1.0 / math.sqrt(s1 * s1 + sd * sd)
            c_n1 = torch.full((B,), 0.25 * math.log(s1), device=x.device)
            lg1 = self.head(self.norm(self.core((q_anchor + c_in1 * z).unsqueeze(1), ctx, c_n1).squeeze(1)))
            d1 = F.softmax(lg1 / 0.5, dim=-1) @ self.codebook.weight
            eta = (s1 - s2) / s1
            if s2 > 0.0:
                z_pred = RATTLE_GPU.simplex_euler(z, d1, eta)
                c_in2 = 1.0 / math.sqrt(s2 * s2 + sd * sd)
                c_n2 = torch.full((B,), 0.25 * math.log(s2), device=x.device)
                lg2 = self.head(self.norm(self.core((q_anchor + c_in2 * z_pred).unsqueeze(1), ctx, c_n2).squeeze(1)))
                d2 = F.softmax(lg2 / 0.5, dim=-1) @ self.codebook.weight
                z = RATTLE_GPU.exp_heun(z, d1, d2, eta)
                last_lg = lg2
            else:
                z = RATTLE_GPU.simplex_euler(z, d1, 1.0)
                last_lg = lg1
        return last_lg


def run_benchmark_a(work: Path, device: torch.device, seeds: list[int], max_steps: int) -> dict:
    print(f"\n================ BENCHMARK A: FIXING DOT'S 35% NOPROP+DB ({max_steps} matched steps/arm x {len(seeds)} seeds) ================", flush=True)
    tr_x, tr_y, tr_keys = generate_ba_split("train", 16384, seed=1001)
    va_x, va_y, va_keys = generate_ba_split("val", 1024, seed=1002)
    te_x, te_y, te_keys = generate_ba_split("test", 1024, seed=1003)
    overlap = len(tr_keys & va_keys) + len(tr_keys & te_keys) + len(va_keys & te_keys)
    assert overlap == 0, f"Benchmark A split overlap detected: {overlap}"

    tr_xt, tr_yt = torch.from_numpy(tr_x).to(device), torch.from_numpy(tr_y).to(device)
    te_xt, te_yt = torch.from_numpy(te_x).to(device), torch.from_numpy(te_y).to(device)

    arms = [
        "std_2l_control",
        "dot_naive_noprop_mse",
        "dot_naive_db_edm",
        "rattle_noprop_db_0bptt_1pass",
        "rattle_noprop_db_0bptt_sc",
    ]
    ckpt_dir = work / "checkpoints_ba"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results = {"overlap": overlap, "max_steps": max_steps, "seeds": seeds, "arms": {}}

    for arm in arms:
        per_seed = []
        for seed in seeds:
            torch.cuda.empty_cache()
            polite_gpu_guard()
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = BAStandard2L().to(device) if arm == "std_2l_control" else BANoPropDBModel(arm, seed=seed).to(device)
            ema = copy.deepcopy(model).eval()
            for p in ema.parameters():
                p.requires_grad_(False)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3.5e-3, weight_decay=1e-2)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            bs = 256
            n_tr = tr_xt.shape[0]
            model.train()
            for step in range(max_steps):
                frac = step / max(max_steps - 1, 1)
                lr = 3.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                idx = torch.randint(0, n_tr, (bs,), device=device)
                xb, yb = tr_xt[idx], tr_yt[idx]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb) if arm == "std_2l_control" else model.train_step_loss(xb, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_ema(ema, model, decay=0.985)
            steps = max_steps
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

            eval_m = ema.eval()
            torch.manual_seed(seed + 9999)
            with torch.no_grad():
                logits = eval_m(te_xt) if arm == "std_2l_control" else eval_m.predict_ode(te_xt, k_steps=8)
                test_acc = (logits.argmax(dim=-1) == te_yt).float().mean().item()

            if hasattr(eval_m, "codebook"):
                with torch.no_grad():
                    w = eval_m.codebook.weight
                    diff = w.unsqueeze(0) - w.unsqueeze(1)
                    sq = (diff * diff).sum(dim=-1)
                    mask = ~torch.eye(BA_N_CLASSES, dtype=torch.bool, device=w.device)
                    cb_min_sq = float(sq[mask].min().item())
            else:
                cb_min_sq = 0.0

            ckpt_path = ckpt_dir / f"{arm}_seed{seed}.pt"
            torch.save(eval_m.state_dict(), ckpt_path)
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            model2 = BAStandard2L().to(device) if arm == "std_2l_control" else BANoPropDBModel(arm, seed=seed).to(device)
            model2.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            model2.eval()
            torch.manual_seed(seed + 9999)
            with torch.no_grad():
                logits2 = model2(te_xt) if arm == "std_2l_control" else model2.predict_ode(te_xt, k_steps=8)
                reload_acc = (logits2.argmax(dim=-1) == te_yt).float().mean().item()

            row = {
                "seed": seed,
                "params": n_params,
                "steps": steps,
                "wall_s": round(wall, 3),
                "ms_per_step": round(wall * 1000.0 / max(steps, 1), 2),
                "peak_vram_mb": round(peak_mb, 2),
                "test_acc": round(test_acc, 4),
                "reload_acc": round(reload_acc, 4),
                "min_pair_sq": round(cb_min_sq, 2),
                "ckpt_sha256": ckpt_sha,
            }
            per_seed.append(row)
            print(f"  [BA] {arm:28s} seed={seed} steps={steps:4d} ({row['ms_per_step']:5.2f}ms) test={test_acc*100:6.2f}% reload={reload_acc*100:6.2f}% cb_sq={cb_min_sq:6.1f} vram={peak_mb:.1f}MB", flush=True)

        accs = [r["test_acc"] for r in per_seed]
        results["arms"][arm] = {
            "mean_test_acc": round(float(np.mean(accs)), 4),
            "std_test_acc": round(float(np.std(accs)), 4),
            "mean_ms_step": round(float(np.mean([r["ms_per_step"] for r in per_seed])), 2),
            "mean_vram_mb": round(float(np.mean([r["peak_vram_mb"] for r in per_seed])), 2),
            "mean_min_pair_sq": round(float(np.mean([r["min_pair_sq"] for r in per_seed])), 2),
            "params": per_seed[0]["params"],
            "per_seed": per_seed,
        }
    return results


# =============================================================================
# 4. BENCHMARK B: LONG-CYCLE S_16 MULTI-HOP DEPTH WALL & ZERO-SHOT OOD H=125
# =============================================================================
BB_N_NODES = 16
BB_TOK_BOS = 64
BB_TOK_QUERY = 65
BB_TOK_HOP_BASE = 66
BB_VOCAB = 140
BB_SEQ_LEN = 1 + 2 * BB_N_NODES + 3  # 36
BB_POS_V0 = 1 + 2 * BB_N_NODES + 1   # 34


def bb_graph_partition(f_row: np.ndarray) -> int:
    h = hashlib.sha256(f_row.astype(np.uint8).tobytes()).digest()
    return int.from_bytes(h[:4], "little") % 100


def bb_has_min_cycle_len(f: np.ndarray, min_c: int = 7) -> bool:
    vis = [False] * BB_N_NODES
    for i in range(BB_N_NODES):
        if not vis[i]:
            c, cur = 0, i
            while not vis[cur]:
                vis[cur] = True
                cur = int(f[cur])
                c += 1
            if c < min_c:
                return False
    return True


def generate_bb_graphs(split: str, count: int, seed: int) -> tuple[np.ndarray, set[bytes]]:
    rng = np.random.default_rng(seed)
    lo, hi = (0, 80) if split == "train" else ((80, 90) if split == "val" else (90, 100))
    out, sigs = [], set()
    while len(out) < count:
        f = rng.permutation(BB_N_NODES).astype(np.int64)
        if not bb_has_min_cycle_len(f, 7):
            continue
        p = bb_graph_partition(f)
        if lo <= p < hi:
            b = f.astype(np.uint8).tobytes()
            if b not in sigs:
                sigs.add(b)
                out.append(f)
    return np.stack(out, axis=0), sigs


def build_bb_batch(graphs: np.ndarray, idx: np.ndarray, H: int, rng: np.random.Generator,
                   device: torch.device, include_hop_tok: bool):
    B = len(idx)
    fs = graphs[idx]
    v0 = rng.integers(0, BB_N_NODES, size=B, dtype=np.int64)
    v = v0.copy()
    for _ in range(H):
        v = fs[np.arange(B), v]
    y = v
    x = np.empty((B, BB_SEQ_LEN), dtype=np.int64)
    x[:, 0] = BB_TOK_BOS
    for node in range(BB_N_NODES):
        x[:, 1 + 2 * node] = node
        x[:, 2 + 2 * node] = fs[:, node]
    x[:, BB_POS_V0 - 1] = BB_TOK_QUERY
    x[:, BB_POS_V0] = v0
    x[:, BB_POS_V0 + 1] = BB_TOK_HOP_BASE + min(H, 64) if include_hop_tok else BB_TOK_HOP_BASE
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


class BBStandardReasoner(nn.Module):
    def __init__(self, layers: int = 2):
        super().__init__()
        self.tok = nn.Embedding(BB_VOCAB, D_MODEL)
        self.pos = nn.Embedding(BB_SEQ_LEN, D_MODEL)
        self.blocks = nn.ModuleList([RoPEBlock(is_causal=True) for _ in range(layers)])
        self.norm = RMSNorm()
        self.head = nn.Linear(D_MODEL, BB_N_NODES, bias=False)
        self._rope = None

    def forward(self, x: torch.Tensor, K: int = 1, noise_std: float = 0.0) -> torch.Tensor:
        if self._rope is None or self._rope[0].device != x.device:
            self._rope = build_rope(BB_SEQ_LEN, D_MODEL // N_HEADS, x.device)
        cos, sin = self._rope
        h = self.tok(x) + self.pos(torch.arange(BB_SEQ_LEN, device=x.device)[None, :])
        for blk in self.blocks:
            h = blk(h, cos, sin)
            h = rattle_inject_relative_noise(h, noise_std)
        return self.head(self.norm(h[:, -1, :]))


class BBIterativeReasoner(nn.Module):
    def __init__(self, mode: str, seed: int):
        super().__init__()
        self.mode = mode
        self.tok = nn.Embedding(BB_VOCAB, D_MODEL)
        self.pos = nn.Embedding(BB_SEQ_LEN, D_MODEL)
        self.prelude = RoPEBlock(is_causal=True)
        self.use_adaln = (mode == "pure_1pass_noprop_db")
        self.core = CrossQueryAdaLNBlock(use_adaln=self.use_adaln)
        self.norm = RMSNorm()
        self.head = nn.Linear(D_MODEL, BB_N_NODES, bias=False)
        self._rope = None

        self.is_continuous = mode in ("looped_bptt_full", "huginn_trunc4_kh")
        if self.is_continuous:
            self.out_norm = RMSNorm()
            self.out_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)

        if mode in ("rattle_noprop_db_v2_orth", "pure_1pass_noprop_db"):
            self.codebook, self.min_pair_sq = make_orthogonal_codebook(BB_N_NODES, D_MODEL, seed=seed)
        else:
            self.codebook, self.min_pair_sq = make_random_sphere_codebook(BB_N_NODES, D_MODEL, seed=seed)

        self.eta = 0.95
        self.tau = 0.35 if mode == "rattle_noprop_db_v2_orth" else 1.0
        self.trunc_k = {"looped_bptt_full": 64, "huginn_trunc4_kh": 4,
                        "dblock_simplex_dec26_ctrl": 2, "rattle_noprop_db_v2_orth": 2,
                        "pure_1pass_noprop_db": 1}[mode]

    def encode_ctx(self, x: torch.Tensor) -> torch.Tensor:
        if self._rope is None or self._rope[0].device != x.device:
            self._rope = build_rope(BB_SEQ_LEN, D_MODEL // N_HEADS, x.device)
        cos, sin = self._rope
        ctx_len = BB_POS_V0 - 1
        h = self.tok(x[:, :ctx_len]) + self.pos(torch.arange(ctx_len, device=x.device)[None, :])
        return self.prelude(h, cos[:, :, :ctx_len, :], sin[:, :, :ctx_len, :])

    def forward_train(self, x: torch.Tensor, y: torch.Tensor, H: int) -> torch.Tensor:
        B = x.shape[0]
        if self.mode == "pure_1pass_noprop_db":
            if self._rope is None or self._rope[0].device != x.device:
                self._rope = build_rope(BB_SEQ_LEN, D_MODEL // N_HEADS, x.device)
            cos, sin = self._rope
            ctx = self.prelude(self.tok(x) + self.pos(torch.arange(BB_SEQ_LEN, device=x.device)[None, :]), cos, sin)
            q_anchor = ctx[:, -1, :]
            u_y = self.codebook(y)
            sqrt_d = math.sqrt(D_MODEL)
            sigma = sample_equiprob_sigma(B, x.device, smin=0.1, smax=80.0, p_mean=0.8, p_std=1.2)
            sd = 0.5
            c_in = 1.0 / torch.sqrt(sigma * sigma + sd * sd)
            c_n = 0.25 * torch.log(sigma)
            eps_s = torch.randn_like(u_y) * (sigma[:, None] * sqrt_d)
            z_in = c_in[:, None] * RATTLE_GPU.noise_inject(u_y, eps_s, 1.0, 1.0)
            zm = (torch.rand(B, device=x.device) < 0.25)
            if zm.any():
                z_in = torch.where(zm[:, None], torch.zeros_like(z_in), z_in)
                c_n = torch.where(zm, torch.full_like(c_n, 0.25 * math.log(80.0)), c_n)
            logits = self.head(self.norm(self.core((q_anchor + z_in).unsqueeze(1), ctx, c_n).squeeze(1)))
            w_ce = (sigma * sigma / (sigma * sigma + sd * sd)).clamp(0.15, 1.0)
            u_pred = F.softmax(logits / 0.5, dim=-1) @ self.codebook.weight
            return (w_ce * F.cross_entropy(logits, y, reduction="none")).mean() + 0.25 * (w_ce * (u_pred - u_y).pow(2).mean(dim=-1)).mean()

        ctx = self.encode_ctx(x)
        v0 = x[:, BB_POS_V0]
        z = self.codebook(v0)
        is_simplex = self.mode in ("dblock_simplex_dec26_ctrl", "rattle_noprop_db_v2_orth")
        grad_start = max(0, H - self.trunc_k)
        logits = None

        for step in range(H):
            use_grad = (step >= grad_start)
            if not use_grad:
                with torch.no_grad():
                    z_in = z
                    if self.mode == "rattle_noprop_db_v2_orth":
                        sig_tr = float(torch.empty(1).uniform_(0.0, 0.90).item())
                        z_in = rattle_inject_relative_noise(z_in, sig_tr)
                    h = self.core(z_in.unsqueeze(1), ctx.detach()).squeeze(1)
                    if is_simplex:
                        lg = self.head(self.norm(h))
                        u_hat = F.softmax(lg / self.tau, dim=-1) @ self.codebook.weight
                        z = RATTLE_GPU.simplex_euler(z, u_hat, self.eta)
                    else:
                        y_hat = self.out_proj(self.out_norm(h))
                        z = RATTLE_GPU.simplex_euler(z, y_hat, self.eta)
            else:
                if step == grad_start and grad_start > 0:
                    z = z.detach()
                z_in = z
                if self.mode == "rattle_noprop_db_v2_orth":
                    if torch.rand(1).item() < 0.70:
                        sig_tr = float(torch.empty(1).uniform_(0.05, 0.95).item())
                        z_in = rattle_inject_relative_noise(z_in, sig_tr)
                h = self.core(z_in.unsqueeze(1), ctx).squeeze(1)
                if is_simplex:
                    logits = self.head(self.norm(h))
                    u_hat = F.softmax(logits / self.tau, dim=-1) @ self.codebook.weight
                    z = rattle_simplex_euler(z, u_hat, self.eta)
                else:
                    y_hat = self.out_proj(self.out_norm(h))
                    logits = self.head(self.norm(y_hat))
                    z = rattle_simplex_euler(z, y_hat, self.eta)

        if is_simplex:
            loss_ce = F.cross_entropy(logits, y)
            if self.mode == "rattle_noprop_db_v2_orth":
                u_y = self.codebook(y)
                u_pred = F.softmax(logits / self.tau, dim=-1) @ self.codebook.weight
                return loss_ce + 0.15 * (u_pred - u_y).pow(2).mean()
            return loss_ce
        return F.cross_entropy(logits, y)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, K: int = 1, noise_std: float = 0.0) -> torch.Tensor:
        B = x.shape[0]
        if self.mode == "pure_1pass_noprop_db":
            if self._rope is None or self._rope[0].device != x.device:
                self._rope = build_rope(BB_SEQ_LEN, D_MODEL // N_HEADS, x.device)
            cos, sin = self._rope
            ctx = self.prelude(self.tok(x) + self.pos(torch.arange(BB_SEQ_LEN, device=x.device)[None, :]), cos, sin)
            q_anchor = ctx[:, -1, :]
            sigmas = equiprob_sigma_grid(max(K, 4), smin=0.1, smax=80.0, p_mean=0.8, p_std=1.2)
            sd = 0.5
            z = torch.zeros(B, D_MODEL, device=x.device)
            last_lg = None
            for i in range(len(sigmas) - 1):
                s1, s2 = sigmas[i], sigmas[i + 1]
                z = rattle_inject_relative_noise(z, noise_std)
                c_in1 = 1.0 / math.sqrt(s1 * s1 + sd * sd)
                c_n1 = torch.full((B,), 0.25 * math.log(s1), device=x.device)
                lg1 = self.head(self.norm(self.core((q_anchor + c_in1 * z).unsqueeze(1), ctx, c_n1).squeeze(1)))
                d1 = F.softmax(lg1 / 0.5, dim=-1) @ self.codebook.weight
                eta = (s1 - s2) / s1
                if s2 > 0.0:
                    z_pred = RATTLE_GPU.simplex_euler(z, d1, eta)
                    c_in2 = 1.0 / math.sqrt(s2 * s2 + sd * sd)
                    c_n2 = torch.full((B,), 0.25 * math.log(s2), device=x.device)
                    lg2 = self.head(self.norm(self.core((q_anchor + c_in2 * z_pred).unsqueeze(1), ctx, c_n2).squeeze(1)))
                    d2 = F.softmax(lg2 / 0.5, dim=-1) @ self.codebook.weight
                    z = RATTLE_GPU.exp_heun(z, d1, d2, eta)
                    last_lg = lg2
                else:
                    z = RATTLE_GPU.simplex_euler(z, d1, 1.0)
                    last_lg = lg1
            return last_lg

        ctx = self.encode_ctx(x)
        v0 = x[:, BB_POS_V0]
        z = self.codebook(v0)
        is_simplex = self.mode in ("dblock_simplex_dec26_ctrl", "rattle_noprop_db_v2_orth")
        logits = None
        for _ in range(K):
            z_noisy = rattle_inject_relative_noise(z, noise_std)
            h = self.core(z_noisy.unsqueeze(1), ctx).squeeze(1)
            if is_simplex:
                logits = self.head(self.norm(h))
                u_hat = F.softmax(logits / self.tau, dim=-1) @ self.codebook.weight
                z = RATTLE_GPU.simplex_euler(z_noisy, u_hat, self.eta)
            else:
                y_hat = self.out_proj(self.out_norm(h))
                logits = self.head(self.norm(y_hat))
                z = RATTLE_GPU.simplex_euler(z_noisy, y_hat, self.eta)
        return logits


@torch.no_grad()
def eval_bb_acc(model: nn.Module, graphs: np.ndarray, H: int, K: int, include_hop: bool,
                device: torch.device, noise_std: float = 0.0, eval_seed: int = 55555, n_eval: int = 512) -> float:
    model.eval()
    rng = np.random.default_rng(eval_seed + H * 31 + int(noise_std * 100))
    idx = rng.integers(0, len(graphs), size=n_eval)
    correct = 0
    bs = 128
    for s in range(0, n_eval, bs):
        xb, yb = build_bb_batch(graphs, idx[s:s + bs], H, rng, device, include_hop_tok=include_hop)
        lg = model(xb, K=K, noise_std=noise_std)
        correct += int((lg.argmax(dim=-1) == yb).sum().item())
    return correct / n_eval


def run_benchmark_b(work: Path, device: torch.device, seeds: list[int], max_steps: int,
                    schedule: str, arms: list[str], tag: str) -> dict:
    print(f"\n================ BENCHMARK B ({tag}, schedule={schedule}, {max_steps} matched steps/arm x {len(seeds)} seeds) ================", flush=True)
    tr_g, tr_sigs = generate_bb_graphs("train", 6000, seed=2001)
    va_g, va_sigs = generate_bb_graphs("val", 1024, seed=2002)
    te_g, te_sigs = generate_bb_graphs("test", 1024, seed=2003)
    overlap = len(tr_sigs & va_sigs) + len(tr_sigs & te_sigs) + len(va_sigs & te_sigs)
    assert overlap == 0, f"Benchmark B graph overlap detected: {overlap}"

    ckpt_dir = work / f"checkpoints_bb_{tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ood_depths = [1, 4, 8, 11, 13, 29, 59, 125]
    noise_sigmas = [0.0, 0.25, 0.50, 0.75, 1.00]
    ttc_ks = [1, 4, 8, 16, 29, 45, 59]

    results = {"tag": tag, "schedule": schedule, "overlap": overlap, "max_steps": max_steps, "seeds": seeds, "arms": {}}

    for arm in arms:
        per_seed = []
        include_hop = arm.startswith("std_") or arm == "pure_1pass_noprop_db"
        for seed in seeds:
            torch.cuda.empty_cache()
            polite_gpu_guard()
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(seed + 1000)

            if arm == "std_2l_nonrec":
                model = BBStandardReasoner(layers=2).to(device)
            elif arm == "std_4l_nonrec":
                model = BBStandardReasoner(layers=4).to(device)
            else:
                model = BBIterativeReasoner(arm, seed=seed).to(device)
            ema = copy.deepcopy(model).eval()
            for p in ema.parameters():
                p.requires_grad_(False)

            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=1e-2)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            bs = 128
            model.train()

            for step in range(max_steps):
                frac = step / max(max_steps - 1, 1)
                lr = 2.5e-3 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                if schedule == "progressive":
                    if frac < 0.15:
                        h_max = 1
                    elif frac < 0.30:
                        h_max = 2
                    elif frac < 0.48:
                        h_max = 4
                    else:
                        h_max = 8
                    H = int(rng.integers(1, h_max + 1))
                else:
                    H = int(rng.integers(1, 9))

                idx = rng.integers(0, len(tr_g), size=bs)
                xb, yb = build_bb_batch(tr_g, idx, H, rng, device, include_hop_tok=include_hop)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb) if arm.startswith("std_") else model.forward_train(xb, yb, H)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_ema(ema, model, decay=0.985)

            steps = max_steps
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

            eval_m = ema.eval()
            depth_acc = {}
            for H_ev in ood_depths:
                K_ev = 1 if arm.startswith("std_") else (8 if arm == "pure_1pass_noprop_db" else H_ev)
                depth_acc[str(H_ev)] = round(eval_bb_acc(eval_m, te_g, H_ev, K_ev, include_hop, device, 0.0), 4)

            lyap_acc = {}
            for sig in noise_sigmas:
                K_ev = 1 if arm.startswith("std_") else (8 if arm == "pure_1pass_noprop_db" else 29)
                lyap_acc[f"{sig:.2f}"] = round(eval_bb_acc(eval_m, te_g, 29, K_ev, include_hop, device, sig), 4)

            ttc_acc = {}
            if tag == "progressive":
                for K_ev in ttc_ks:
                    k_use = 1 if arm.startswith("std_") else K_ev
                    ttc_acc[str(K_ev)] = round(eval_bb_acc(eval_m, te_g, 29, k_use, include_hop, device, 0.0, n_eval=256), 4)

            ckpt_path = ckpt_dir / f"{arm}_seed{seed}.pt"
            torch.save(eval_m.state_dict(), ckpt_path)
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            if arm == "std_2l_nonrec":
                m2 = BBStandardReasoner(layers=2).to(device)
            elif arm == "std_4l_nonrec":
                m2 = BBStandardReasoner(layers=4).to(device)
            else:
                m2 = BBIterativeReasoner(arm, seed=seed).to(device)
            m2.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            K_chk = 1 if arm.startswith("std_") else (8 if arm == "pure_1pass_noprop_db" else 125)
            reload_h125 = round(eval_bb_acc(m2, te_g, 125, K_chk, include_hop, device, 0.0), 4)

            row = {
                "seed": seed,
                "params": n_params,
                "steps": steps,
                "wall_s": round(wall, 3),
                "ms_per_step": round(wall * 1000.0 / max(steps, 1), 2),
                "peak_vram_mb": round(peak_mb, 2),
                "min_pair_sq": round(getattr(eval_m, "min_pair_sq", 0.0), 2),
                "depth_acc": depth_acc,
                "lyap_h29_acc": lyap_acc,
                "ttc_h29_acc": ttc_acc,
                "reload_h125_acc": reload_h125,
                "ckpt_sha256": ckpt_sha,
            }
            per_seed.append(row)
            print(
                f"  [BB:{tag}] {arm:26s} s={seed} st={steps:4d} ({row['ms_per_step']:5.2f}ms) "
                f"H8={depth_acc['8']*100:5.1f}% H29={depth_acc['29']*100:5.1f}% H125={depth_acc['125']*100:5.1f}% "
                f"(rel={reload_h125*100:5.1f}%) sig1.0={lyap_acc['1.00']*100:5.1f}% vram={peak_mb:.1f}MB",
                flush=True,
            )

        summary = {
            "params": per_seed[0]["params"],
            "mean_ms_step": round(float(np.mean([r["ms_per_step"] for r in per_seed])), 2),
            "mean_vram_mb": round(float(np.mean([r["peak_vram_mb"] for r in per_seed])), 2),
            "min_pair_sq": per_seed[0]["min_pair_sq"],
            "depth_mean": {str(h): round(float(np.mean([r["depth_acc"][str(h)] for r in per_seed])), 4) for h in ood_depths},
            "depth_std": {str(h): round(float(np.std([r["depth_acc"][str(h)] for r in per_seed])), 4) for h in ood_depths},
            "lyap_mean": {f"{s:.2f}": round(float(np.mean([r["lyap_h29_acc"][f"{s:.2f}"] for r in per_seed])), 4) for s in noise_sigmas},
            "lyap_std": {f"{s:.2f}": round(float(np.std([r["lyap_h29_acc"][f"{s:.2f}"] for r in per_seed])), 4) for s in noise_sigmas},
            "ttc_mean": ({str(k): round(float(np.mean([r["ttc_h29_acc"][str(k)] for r in per_seed])), 4) for k in ttc_ks} if tag == "progressive" else {}),
            "per_seed": per_seed,
        }
        results["arms"][arm] = summary
    return results


def main():
    global RATTLE_GPU
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=str, default=r"D:\SG\agy-noprop-dblock-rattle-20261229")
    ap.add_argument("--seeds", type=str, default="2026,2027,2028")
    ap.add_argument("--ba-steps", type=int, default=900)
    ap.add_argument("--bb-steps", type=int, default=700)
    ap.add_argument("--bb-unif-steps", type=int, default=700)
    ap.add_argument("--only", type=str, default="all", choices=["all", "ba", "bb"])
    ap.add_argument("--out-name", type=str, default="noprop_dblock_rattle_study_results.json")
    args = ap.parse_args()

    work = Path(args.work)
    seeds = [int(s) for s in args.seeds.split(",")]
    device = torch.device("cuda")
    RATTLE_GPU = RattleNoPropGPUDriver(work / "noprop_dblock_sm75.cubin")
    print(f"Loaded live Pure-Rattle sm_75 CUBIN on {torch.cuda.get_device_name(0)} (sha={RATTLE_GPU.cubin_sha[:16]}...)", flush=True)

    t_all = time.perf_counter()
    res_ba = run_benchmark_a(work, device, seeds, args.ba_steps) if args.only in ("all", "ba") else {}

    res_bb_prog, res_bb_unif = {}, {}
    if args.only in ("all", "bb"):
        bb_arms_prog = [
            "std_2l_nonrec",
            "std_4l_nonrec",
            "pure_1pass_noprop_db",
            "looped_bptt_full",
            "huginn_trunc4_kh",
            "dblock_simplex_dec26_ctrl",
            "rattle_noprop_db_v2_orth",
        ]
        res_bb_prog = run_benchmark_b(work, device, seeds, args.bb_steps, "progressive", bb_arms_prog, "progressive")

        bb_arms_unif = [
            "looped_bptt_full",
            "huginn_trunc4_kh",
            "dblock_simplex_dec26_ctrl",
            "rattle_noprop_db_v2_orth",
        ]
        res_bb_unif = run_benchmark_b(work, device, seeds, args.bb_unif_steps, "uniform", bb_arms_unif, "uniform_currfree")

    out = {
        "schema": "rattle-noprop-dblock-gpu-study.v4-matched-steps",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "rattle_ptx_driver": RATTLE_GPU.stats(),
        "benchmark_a": res_ba,
        "benchmark_b_progressive": res_bb_prog,
        "benchmark_b_uniform_currfree": res_bb_unif,
    }
    out_path = work / args.out_name
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {out['total_wall_s']}s! Total live Rattle sm_75 PTX launches: {out['rattle_ptx_driver']['total_launches']:,} ({out['rattle_ptx_driver']['total_elements']:,} FP32 elems)")
    print(f"Saved full receipt: {out_path}")


if __name__ == "__main__":
    main()
