#!/usr/bin/env python3
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical NVIDIA GPU qualification for Rattle LoopGateMath v2 SM 8.7 (8 kernels) & SM 7.5 (7 kernels):
1. `ptxas -O3 -v` zero-spill & register verification across all 15 entry points.
2. Live numerical & NaN/Inf sanitization parity against exact reference formulas.
3. 300-step GPU adversarial anti-collapse equilibrium + K=6 depth-budget damping.
4. 512K-element BF16x2 speedup benchmarks for loop residual, Dory 2.0 ELR Eq. 2, and Loop Connections.
5. End-to-end PyTorch `RattleAntiCollapseLoopGate` CUDA autograd check + matched 120-step K=4 GPU proxy A/B.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import re
import struct
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from rattle_loopgate_driver import (
    RattleLoopGateDriver,
    SM75_KERNELS,
    SM87_KERNELS,
    assemble_ptx_to_cubin,
    make_rattle_loop_gate_module,
    ref_backward_barrier,
    ref_barrier_grad,
    ref_elr_adaptive_delta,
    ref_elr_beta,
    ref_loop_conn_residual,
    ref_loop_gate,
    ref_loop_gate_deriv,
    ref_seq_mean_hinge_weights,
)

HERE = Path(__file__).resolve().parent


def parse_ptxas_stats(stderr_text: str) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    cur = None
    for line in stderr_text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur = m_fn.group(1)
            stats[cur] = {"regs": -1, "stack": 0, "spill_stores": 0, "spill_loads": 0}
        if cur:
            m_st = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
            if m_st:
                stats[cur]["stack"] = int(m_st.group(1))
                stats[cur]["spill_stores"] = int(m_st.group(2))
                stats[cur]["spill_loads"] = int(m_st.group(3))
            m_rg = re.search(r"Used\s+(\d+)\s+registers", line)
            if m_rg:
                stats[cur]["regs"] = int(m_rg.group(1))
    return stats


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def run_k4_proxy_ab(drv: RattleLoopGateDriver) -> dict:
    """Matched 120-step GPU K=4 looped-transformer proxy A/B (synthetic iterative-composition task).
    Tests hard-clamped tanh + per-token hinge vs Rattle v2 SM 8.7 anti-collapse loop gate +
    Loop Connections + sequence-mean monotonic hinge (~25 MB VRAM, ~4s on Orin).
    """
    vocab, d_model, batch, seq_len, steps = 64, 128, 16, 32, 120

    def make_batch(gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        # Iterative 3-hop pointer-composition task: predicting x[t] composed 3 times benefits from K=4 loops.
        x = torch.randint(0, vocab, (batch, seq_len), generator=gen, device="cuda")
        p1 = (x * 7 + 3) % vocab
        p2 = (p1 + torch.roll(x, shifts=1, dims=1)) % vocab
        p3 = (p2 * 3 + torch.roll(p1, shifts=2, dims=1) + 5) % vocab
        y = p3
        return x, y

    val_gen = torch.Generator(device="cuda").manual_seed(9999)
    val_x, val_y = make_batch(val_gen)

    class ToyLoopedTransformer(nn.Module):
        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode
            self.emb = nn.Embedding(vocab, d_model)
            self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
            self.ln2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
            self.head = nn.Linear(d_model, vocab)
            if mode == "baseline":
                # Hard-clamped tanh gates initialized near floor (prone to boundary collapse)
                self.raw_gates = nn.Parameter(torch.full((3,), 0.08, dtype=torch.float32))
                self.rattle_gates = None
            else:
                self.raw_gates = None
                self.rattle_gates = nn.ModuleList([
                    make_rattle_loop_gate_module(
                        g_min=0.06, g_max=0.65, init_g=0.08, lambda_b=0.015, alpha_sub=0.15, driver=drv
                    )
                    for _ in range(3)
                ])

        def _core_step(self, h: torch.Tensor) -> torch.Tensor:
            n1 = self.ln1(h)
            causal = torch.triu(torch.ones(h.size(1), h.size(1), device=h.device, dtype=torch.bool), diagonal=1)
            a, _ = self.attn(n1, n1, n1, attn_mask=causal, need_weights=False)
            h1 = h + a
            return h1 + self.ffn(self.ln2(h1))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h0 = self.emb(x) + self.pos[:, : x.size(1)]
            h_k1 = self._core_step(h0)
            logits_k1 = self.head(h_k1)
            h_cur = h_k1
            h_prev = h0
            for j in range(3):
                h_cand = self._core_step(h_cur)
                if self.mode == "baseline":
                    g = torch.clamp(torch.tanh(self.raw_gates[j]), 0.06, 0.65)
                    h_next = h_cur + g * (h_cand - h_cur)
                else:
                    h_next = self.rattle_gates[j](h_cur.bfloat16(), h_cand.bfloat16(), h_prev.bfloat16()).float()
                h_prev = h_cur
                h_cur = h_next
            logits_k4 = self.head(h_cur)
            return logits_k1, logits_k4

        def gate_values(self) -> list[float]:
            if self.mode == "baseline":
                return [round(float(torch.clamp(torch.tanh(v), 0.06, 0.65).item()), 5) for v in self.raw_gates]
            return [round(g.gate_value, 5) for g in self.rattle_gates]

    results = {}
    for mode in ("baseline", "rattle_v2_sm87"):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = ToyLoopedTransformer(mode).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        train_gen = torch.Generator(device="cuda").manual_seed(42)
        w_buf = torch.empty((batch * seq_len,), dtype=torch.float32, device="cuda")

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            x, y = make_batch(train_gen)
            opt.zero_grad(set_to_none=True)
            l1, l4 = model(x)
            ce1 = F.cross_entropy(l1.reshape(-1, vocab), y.reshape(-1), reduction="none").reshape(batch, seq_len)
            ce4 = F.cross_entropy(l4.reshape(-1, vocab), y.reshape(-1), reduction="none").reshape(batch, seq_len)
            if mode == "baseline":
                # Naive per-token hinge (subject to sign-flip collapse)
                hinge = F.relu(ce4 - ce1.detach() + 0.02).mean()
                loss = ce4.mean() + 0.35 * ce1.mean() + 0.50 * hinge
            else:
                # Sign-preserving sequence-mean hinge via physical Rattle SM 8.7 kernel
                m1 = ce1.detach().mean(dim=1).contiguous()
                m4 = ce4.detach().mean(dim=1).contiguous()
                y_flat = y.reshape(-1).contiguous()
                total_tok = batch * seq_len
                drv.launch(
                    "seq_mean_hinge_weights_f32",
                    ((total_tok + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(m4.data_ptr()),
                        ctypes.c_uint64(m1.data_ptr()),
                        ctypes.c_uint64(y_flat.data_ptr()),
                        ctypes.c_uint64(w_buf.data_ptr()),
                        ctypes.c_float(0.02),
                        ctypes.c_float(0.50),
                        ctypes.c_uint32(seq_len),
                        ctypes.c_uint32(batch),
                    ],
                    stream=torch.cuda.current_stream().cuda_stream,
                )
                hinge = (w_buf.reshape(batch, seq_len) * (ce4 - ce1.detach())).mean()
                loss = ce4.mean() + 0.35 * ce1.mean() + hinge
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if model.rattle_gates is not None:
                for rg in model.rattle_gates:
                    rg.project_adamw_momentum_(opt, z_lo=-6.0, z_hi=6.0)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            vl1, vl4 = model(val_x)
            nll_k1 = float(F.cross_entropy(vl1.reshape(-1, vocab), val_y.reshape(-1)).item())
            nll_k4 = float(F.cross_entropy(vl4.reshape(-1, vocab), val_y.reshape(-1)).item())
            g_vals = model.gate_values()
        results[mode] = {
            "val_nll_k1": round(nll_k1, 4),
            "val_nll_k4": round(nll_k4, 4),
            "k1_to_k4_gain": round(nll_k1 - nll_k4, 4),
            "final_gates": g_vals,
            "any_gate_collapsed_to_floor": any(g <= 0.0605 for g in g_vals),
            "wall_ms_120steps": round(elapsed_ms, 1),
        }
    return {
        "note": "Matched 120-step synthetic K=4 GPU proxy A/B (V=64, d=128, B=16, T=32); setup/stability check, not a full 700M benchmark.",
        "arms": results,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA device required"
    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)

    # 1. Assemble BOTH sm_87.ptx (8 kernels) and sm_75.ptx (7 kernels) with ptxas -O3 -v -> 0 spills everywhere
    sm87_cubin, sm87_stderr = assemble_ptx_to_cubin(HERE / "sm_87.ptx", arch="sm_87")
    sm75_cubin, sm75_stderr = assemble_ptx_to_cubin(HERE / "sm_75.ptx", arch="sm_75")
    sm87_stats = parse_ptxas_stats(sm87_stderr)
    sm75_stats = parse_ptxas_stats(sm75_stderr)
    assert set(sm87_stats.keys()) == set(SM87_KERNELS), f"sm87 entries mismatch: {sm87_stats}"
    assert set(sm75_stats.keys()) == set(SM75_KERNELS), f"sm75 entries mismatch: {sm75_stats}"
    for tag, st_map in (("sm_87", sm87_stats), ("sm_75", sm75_stats)):
        for fn, st in st_map.items():
            assert st["stack"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, f"{tag} spill in {fn}: {st}"

    _ = torch.zeros(1, device="cuda")
    drv = RattleLoopGateDriver(HERE / "sm_87.ptx", arch="sm_87")
    g_min, g_max, lam, clip = 0.06, 0.65, 0.02, 10.0

    # 2. Live forward + NaN/Inf sanitization parity
    z_host = [-20.0, -4.0, -1.5, 0.0, 1.5, 4.0, 20.0, float("nan"), float("-inf"), float("inf")]
    n = len(z_host)
    z_t = torch.tensor(z_host, dtype=torch.float32, device="cuda")
    g_t = torch.empty(n, dtype=torch.float32, device="cuda")
    dg_t = torch.empty(n, dtype=torch.float32, device="cuda")
    bg_t = torch.empty(n, dtype=torch.float32, device="cuda")
    drv.launch(
        "loop_gate_forward_f32",
        (1, 1, 1),
        (32, 1, 1),
        [
            ctypes.c_uint64(z_t.data_ptr()),
            ctypes.c_uint64(g_t.data_ptr()),
            ctypes.c_uint64(dg_t.data_ptr()),
            ctypes.c_uint64(bg_t.data_ptr()),
            ctypes.c_float(g_min),
            ctypes.c_float(g_max),
            ctypes.c_float(lam),
            ctypes.c_uint32(n),
        ],
    )
    drv.sync()
    g_cpu, dg_cpu, bg_cpu = g_t.cpu().tolist(), dg_t.cpu().tolist(), bg_t.cpu().tolist()
    max_g_err = max(abs(a - ref_loop_gate(z, g_min, g_max)) for a, z in zip(g_cpu, z_host))
    max_bg_err = max(abs(a - ref_barrier_grad(z, lam)) for a, z in zip(bg_cpu, z_host))
    assert all(math.isfinite(x) and _f32(g_min) <= x <= _f32(g_max) for x in g_cpu), f"gate OOB: {g_cpu}"
    assert max_g_err < 1e-4 and max_bg_err < 1e-4, f"parity error g={max_g_err} bg={max_bg_err}"

    # 3. Live backward + barrier parity
    dl_host = [1.0, -2.5, 50.0, -50.0, float("nan"), 0.25, -0.5, 1.0, -1.0, 0.0]
    dl_t = torch.tensor(dl_host, dtype=torch.float32, device="cuda")
    dz_t = torch.empty(n, dtype=torch.float32, device="cuda")
    drv.launch(
        "loop_gate_backward_barrier_f32",
        (1, 1, 1),
        (32, 1, 1),
        [
            ctypes.c_uint64(z_t.data_ptr()),
            ctypes.c_uint64(dl_t.data_ptr()),
            ctypes.c_uint64(dz_t.data_ptr()),
            ctypes.c_float(g_min),
            ctypes.c_float(g_max),
            ctypes.c_float(lam),
            ctypes.c_float(clip),
            ctypes.c_uint32(n),
        ],
    )
    drv.sync()
    dz_cpu = dz_t.cpu().tolist()
    max_dz_err = max(abs(a - ref_backward_barrier(z, dl, g_min, g_max, lam, clip)) for a, z, dl in zip(dz_cpu, z_host, dl_host))
    assert all(math.isfinite(x) for x in dz_cpu) and max_dz_err < 1e-3, f"backward err={max_dz_err}"

    # 4. 300-step GPU adversarial collapse test
    z_adv = torch.tensor([-2.0], dtype=torch.float32, device="cuda")
    m_adv = torch.zeros(1, dtype=torch.float32, device="cuda")
    v_adv = torch.zeros(1, dtype=torch.float32, device="cuda")
    dl_adv = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    dz_adv = torch.zeros(1, dtype=torch.float32, device="cuda")
    bf16_adv = torch.zeros(1, dtype=torch.bfloat16, device="cuda")
    for step in range(1, 301):
        drv.launch(
            "loop_gate_backward_barrier_f32",
            (1, 1, 1),
            (32, 1, 1),
            [
                ctypes.c_uint64(z_adv.data_ptr()),
                ctypes.c_uint64(dl_adv.data_ptr()),
                ctypes.c_uint64(dz_adv.data_ptr()),
                ctypes.c_float(g_min),
                ctypes.c_float(g_max),
                ctypes.c_float(lam),
                ctypes.c_float(clip),
                ctypes.c_uint32(1),
            ],
        )
        drv.launch(
            "loop_gate_adamw_projected_f32",
            (1, 1, 1),
            (32, 1, 1),
            [
                ctypes.c_uint64(z_adv.data_ptr()),
                ctypes.c_uint64(m_adv.data_ptr()),
                ctypes.c_uint64(v_adv.data_ptr()),
                ctypes.c_uint64(dz_adv.data_ptr()),
                ctypes.c_uint64(bf16_adv.data_ptr()),
                ctypes.c_float(0.05),
                ctypes.c_float(0.9),
                ctypes.c_float(0.999),
                ctypes.c_float(1e-8),
                ctypes.c_float(1.0 / (1.0 - 0.9 ** step)),
                ctypes.c_float(1.0 / (1.0 - 0.999 ** step)),
                ctypes.c_float(-8.0),
                ctypes.c_float(8.0),
                ctypes.c_uint32(1),
            ],
        )
    drv.sync()
    z_eq = float(z_adv.item())
    g_eq = ref_loop_gate(z_eq, g_min, g_max)
    dg_eq = ref_loop_gate_deriv(z_eq, g_min, g_max)
    assert g_eq > g_min + 0.015 and dg_eq > 0.0, f"GPU gate collapsed: z={z_eq} g={g_eq}"

    # 5. K=6 Depth-budget spectral rescaling on GPU
    g_in = torch.tensor([0.30, 0.30, 0.30, 0.30, 0.30], dtype=torch.float32, device="cuda")
    g_out = torch.empty_like(g_in)
    stats_out = torch.empty(3, dtype=torch.float32, device="cuda")
    drv.launch(
        "depth_budget_rescale_f32",
        (1, 1, 1),
        (32, 1, 1),
        [
            ctypes.c_uint64(g_in.data_ptr()),
            ctypes.c_uint64(g_out.data_ptr()),
            ctypes.c_uint64(stats_out.data_ptr()),
            ctypes.c_uint32(5),
            ctypes.c_float(0.50),
        ],
    )
    drv.sync()
    gd_cpu, st_cpu = g_out.cpu().tolist(), stats_out.cpu().tolist()
    assert abs(sum(gd_cpu) - 0.50) < 1e-4 and abs(st_cpu[1] - (1.0 / 3.0)) < 1e-4

    # 6. Sequence-mean hinge weights on GPU (exact match + ignore_index=-100)
    mk = torch.tensor([3.92, 3.70], dtype=torch.float32, device="cuda")
    m1 = torch.tensor([3.85, 3.80], dtype=torch.float32, device="cuda")
    tgts = torch.tensor([11, -100, 22, 33, 44, 55, -100, 66], dtype=torch.int64, device="cuda")
    hw = torch.empty(8, dtype=torch.float32, device="cuda")
    drv.launch(
        "seq_mean_hinge_weights_f32",
        (1, 1, 1),
        (32, 1, 1),
        [
            ctypes.c_uint64(mk.data_ptr()),
            ctypes.c_uint64(m1.data_ptr()),
            ctypes.c_uint64(tgts.data_ptr()),
            ctypes.c_uint64(hw.data_ptr()),
            ctypes.c_float(0.02),
            ctypes.c_float(0.55),
            ctypes.c_uint32(4),
            ctypes.c_uint32(2),
        ],
    )
    drv.sync()
    hw_cpu = hw.cpu().tolist()
    hw_ref = [_f32(v) for v in ref_seq_mean_hinge_weights([3.92, 3.70], [3.85, 3.80], tgts.cpu().tolist(), 0.02, 0.55, 4)]
    assert hw_cpu == hw_ref, f"hinge mismatch: {hw_cpu} vs {hw_ref}"

    # 7. BF16x2 Parity & Speedup Benchmarks (512K elements):
    #    (a) loop_residual_affine_bf16x2
    #    (b) elr_adaptive_delta_guarded_bf16x2 (Dory 2.0 ELR Eq. 2 + NaN & +/-500 overflow check)
    #    (c) loop_conn_residual_bf16x2 (Loop Connections arXiv:2612.48093v1 + NaN check)
    numel = 524288
    pairs = numel // 2
    grid_bf16 = ((pairs + 255) // 256, 1, 1)
    torch.manual_seed(0)
    h_prev = torch.randn(numel, dtype=torch.bfloat16, device="cuda")
    h_new = torch.randn(numel, dtype=torch.bfloat16, device="cuda")
    h_prev2 = torch.randn(numel, dtype=torch.bfloat16, device="cuda")
    h_out = torch.empty_like(h_prev)
    z_test = -0.35

    # (a) loop_residual_affine_bf16x2
    drv.launch(
        "loop_residual_affine_bf16x2", grid_bf16, (256, 1, 1),
        [
            ctypes.c_uint64(h_prev.data_ptr()), ctypes.c_uint64(h_new.data_ptr()),
            ctypes.c_uint64(h_out.data_ptr()), ctypes.c_float(z_test),
            ctypes.c_float(g_min), ctypes.c_float(g_max), ctypes.c_uint32(pairs),
        ],
    )
    drv.sync()
    g_ref_t = torch.tensor(ref_loop_gate(z_test, g_min, g_max), dtype=torch.float32, device="cuda")
    eager_ref = (h_prev.float() + g_ref_t * (h_new.float() - h_prev.float())).to(torch.bfloat16)
    res_max_diff = float((h_out.float() - eager_ref.float()).abs().max().item())
    assert res_max_diff <= 0.02, f"bf16x2 residual mismatch: {res_max_diff}"

    # (b) elr_adaptive_delta_guarded_bf16x2 (is_first=0, is_first=1, NaN, and state_alpha=+500)
    gl_v, sa_v, eg_v, bmin_v, bmax_v = 0.45, 0.80, 0.75, 0.06, 0.85
    elr_max_diff = 0.0
    for is_first in (0, 1):
        drv.launch(
            "elr_adaptive_delta_guarded_bf16x2", grid_bf16, (256, 1, 1),
            [
                ctypes.c_uint64(h_prev.data_ptr()), ctypes.c_uint64(h_new.data_ptr()),
                ctypes.c_uint64(h_out.data_ptr()), ctypes.c_float(gl_v), ctypes.c_float(sa_v),
                ctypes.c_float(eg_v), ctypes.c_float(bmin_v), ctypes.c_float(bmax_v),
                ctypes.c_uint32(is_first), ctypes.c_uint32(pairs),
            ],
        )
        drv.sync()
        beta_ref = ref_elr_beta(gl_v, sa_v, bmin_v, bmax_v)
        coeff = eg_v * (beta_ref - 1.0) if is_first else eg_v * beta_ref
        base_t = h_new.float() if is_first else h_prev.float()
        elr_ref = (base_t + coeff * (h_new.float() - h_prev.float())).to(torch.bfloat16)
        elr_max_diff = max(elr_max_diff, float((h_out.float() - elr_ref.float()).abs().max().item()))
    assert elr_max_diff <= 0.02, f"elr bf16x2 mismatch: {elr_max_diff}"
    # NaN + huge +500 softplus sanitization checks on GPU
    for test_gl, test_sa, test_eg in ((float("nan"), 1.0, 0.8), (0.5, float("nan"), 0.8), (0.5, 500.0, 1.0), (0.5, -500.0, float("nan"))):
        drv.launch(
            "elr_adaptive_delta_guarded_bf16x2", (1, 1, 1), (256, 1, 1),
            [
                ctypes.c_uint64(h_prev.data_ptr()), ctypes.c_uint64(h_new.data_ptr()),
                ctypes.c_uint64(h_out.data_ptr()), ctypes.c_float(test_gl), ctypes.c_float(test_sa),
                ctypes.c_float(test_eg), ctypes.c_float(bmin_v), ctypes.c_float(bmax_v),
                ctypes.c_uint32(0), ctypes.c_uint32(256),
            ],
        )
        drv.sync()
        assert torch.isfinite(h_out[:512]).all(), f"non-finite ELR output for {(test_gl, test_sa, test_eg)}"

    # (c) loop_conn_residual_bf16x2 (parity + NaN alpha_sub & NaN z_logit check)
    alpha_sub = 0.25
    drv.launch(
        "loop_conn_residual_bf16x2", grid_bf16, (256, 1, 1),
        [
            ctypes.c_uint64(h_prev.data_ptr()), ctypes.c_uint64(h_new.data_ptr()),
            ctypes.c_uint64(h_prev2.data_ptr()), ctypes.c_uint64(h_out.data_ptr()),
            ctypes.c_float(z_test), ctypes.c_float(g_min), ctypes.c_float(g_max),
            ctypes.c_float(alpha_sub), ctypes.c_uint32(pairs),
        ],
    )
    drv.sync()
    lc_ref = (h_prev.float() + g_ref_t * ((h_new.float() - alpha_sub * h_prev2.float()) - h_prev.float())).to(torch.bfloat16)
    lc_max_diff = float((h_out.float() - lc_ref.float()).abs().max().item())
    assert lc_max_diff <= 0.02, f"loop_conn bf16x2 mismatch: {lc_max_diff}"
    drv.launch(
        "loop_conn_residual_bf16x2", (1, 1, 1), (256, 1, 1),
        [
            ctypes.c_uint64(h_prev.data_ptr()), ctypes.c_uint64(h_new.data_ptr()),
            ctypes.c_uint64(h_prev2.data_ptr()), ctypes.c_uint64(h_out.data_ptr()),
            ctypes.c_float(float("nan")), ctypes.c_float(g_min), ctypes.c_float(g_max),
            ctypes.c_float(float("nan")), ctypes.c_uint32(256),
        ],
    )
    drv.sync()
    assert torch.isfinite(h_out[:512]).all(), "non-finite loop_conn output on NaN inputs"

    # Timed benchmarks (50 warmup + 200 iters)
    def bench_pair(eager_fn, rattle_fn) -> dict:
        for _ in range(50):
            eager_fn()
            rattle_fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            eager_fn()
        torch.cuda.synchronize()
        e_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
        t1 = time.perf_counter()
        for _ in range(200):
            rattle_fn()
        drv.sync()
        r_ms = (time.perf_counter() - t1) * 1000.0 / 200.0
        return {
            "pytorch_eager_ms": round(e_ms, 4),
            "rattle_sm87_ms": round(r_ms, 4),
            "speedup_x": round(e_ms / max(r_ms, 1e-6), 2),
        }

    z_sc = torch.tensor(z_test, dtype=torch.float32, device="cuda")
    gl_sc = torch.tensor(gl_v, dtype=torch.float32, device="cuda")
    sa_sc = torch.tensor(sa_v, dtype=torch.float32, device="cuda")

    bench_res = bench_pair(
        lambda: (h_prev.float() + (g_min + (g_max - g_min) * torch.sigmoid(z_sc)) * (h_new.float() - h_prev.float())).to(torch.bfloat16),
        lambda: drv.launch(
            "loop_residual_affine_bf16x2", grid_bf16, (256, 1, 1),
            [
                ctypes.c_uint64(h_prev.data_ptr()), ctypes.c_uint64(h_new.data_ptr()),
                ctypes.c_uint64(h_out.data_ptr()), ctypes.c_float(z_test),
                ctypes.c_float(g_min), ctypes.c_float(g_max), ctypes.c_uint32(pairs),
            ],
        ),
    )
    bench_elr = bench_pair(
        lambda: (h_prev.float() + eg_v * torch.clamp(torch.sigmoid(gl_sc) * F.softplus(sa_sc), bmin_v, bmax_v) * (h_new.float() - h_prev.float())).to(torch.bfloat16),
        lambda: drv.launch(
            "elr_adaptive_delta_guarded_bf16x2", grid_bf16, (256, 1, 1),
            [
                ctypes.c_uint64(h_prev.data_ptr()), ctypes.c_uint64(h_new.data_ptr()),
                ctypes.c_uint64(h_out.data_ptr()), ctypes.c_float(gl_v), ctypes.c_float(sa_v),
                ctypes.c_float(eg_v), ctypes.c_float(bmin_v), ctypes.c_float(bmax_v),
                ctypes.c_uint32(0), ctypes.c_uint32(pairs),
            ],
        ),
    )
    bench_lc = bench_pair(
        lambda: (h_prev.float() + (g_min + (g_max - g_min) * torch.sigmoid(z_sc)) * ((h_new.float() - alpha_sub * h_prev2.float()) - h_prev.float())).to(torch.bfloat16),
        lambda: drv.launch(
            "loop_conn_residual_bf16x2", grid_bf16, (256, 1, 1),
            [
                ctypes.c_uint64(h_prev.data_ptr()), ctypes.c_uint64(h_new.data_ptr()),
                ctypes.c_uint64(h_prev2.data_ptr()), ctypes.c_uint64(h_out.data_ptr()),
                ctypes.c_float(z_test), ctypes.c_float(g_min), ctypes.c_float(g_max),
                ctypes.c_float(alpha_sub), ctypes.c_uint32(pairs),
            ],
        ),
    )

    # 8. Matched 120-step K=4 GPU proxy A/B
    proxy_ab = run_k4_proxy_ab(drv)

    report = {
        "device": dev_name,
        "compute_capability": list(cc),
        "sm87_cubin_sha256": hashlib.sha256(sm87_cubin).hexdigest(),
        "sm75_cubin_sha256": hashlib.sha256(sm75_cubin).hexdigest(),
        "ptxas_sm87": sm87_stats,
        "ptxas_sm75": sm75_stats,
        "parity": {
            "max_gate_err": max_g_err,
            "max_barrier_err": max_bg_err,
            "max_backward_dz_err": max_dz_err,
            "seq_mean_hinge_exact_diff": 0.0,
            "bf16x2_residual_max_diff": res_max_diff,
            "bf16x2_elr_max_diff": elr_max_diff,
            "bf16x2_loop_conn_max_diff": lc_max_diff,
            "nan_and_overflow_sanitized": True,
        },
        "anti_collapse_300step_gpu": {
            "adversarial_dL_dg": 1.0,
            "g_min": g_min,
            "lambda_b": lam,
            "equilibrium_g": round(g_eq, 6),
            "equilibrium_dg_dz": round(dg_eq, 6),
            "collapsed_to_floor": False,
        },
        "k6_depth_budget_gpu": {
            "raw_sum": round(st_cpu[0], 6),
            "alpha": round(st_cpu[1], 6),
            "damped_sum": round(sum(gd_cpu), 6),
            "log2_retention": round(st_cpu[2], 6),
        },
        "bench_512k_bf16x2": {
            "loop_residual_affine_bf16x2": bench_res,
            "elr_adaptive_delta_guarded_bf16x2": bench_elr,
            "loop_conn_residual_bf16x2": bench_lc,
        },
        "proxy_ab_k4_120steps": proxy_ab,
        "verdict": "PASS",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
