#!/usr/bin/env python3
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-side unit tests (zero GPU required) for Rattle LoopGateMath v2 reference model, PyTorch module, and PTX."""

from __future__ import annotations

import math
from pathlib import Path

from rattle_loopgate_driver import (
    SM75_KERNELS,
    SM87_KERNELS,
    bf16_bits_to_f32,
    f32_to_bf16_bits,
    make_rattle_loop_gate_module,
    ref_adamw_projected,
    ref_backward_barrier,
    ref_barrier_grad,
    ref_depth_budget_rescale,
    ref_elr_adaptive_delta,
    ref_elr_beta,
    ref_loop_conn_residual,
    ref_loop_gate,
    ref_loop_gate_deriv,
    ref_seq_mean_hinge_weights,
    ref_silu,
    ref_softplus,
)

HERE = Path(__file__).resolve().parent


def test_ptx_entries_and_instructions() -> None:
    sm87 = (HERE / "sm_87.ptx").read_text("utf-8")
    assert ".target sm_87\n" in sm87
    assert sm87.count(".visible .entry ") == len(SM87_KERNELS), sm87.count(".visible .entry ")
    for name in SM87_KERNELS:
        assert f".visible .entry {name}(" in sm87, f"missing SM87 entry {name}"
    for instr in (
        "tanh.approx.f32 ",
        "cvt.rn.bf16x2.f32 ",
        "ex2.approx.f32 ",
        "lg2.approx.f32 ",
        "rcp.approx.f32 ",
        "sqrt.approx.f32 ",
        "abs.f32 ",
    ):
        assert instr in sm87, f"missing SM87 instruction {instr}"

    sm75 = (HERE / "sm_75.ptx").read_text("utf-8")
    assert ".target sm_75\n" in sm75
    assert sm75.count(".visible .entry ") == len(SM75_KERNELS), sm75.count(".visible .entry ")
    for name in SM75_KERNELS:
        assert f".visible .entry {name}(" in sm75, f"missing SM75 entry {name}"
    for instr in ("tanh.approx.f32 ", "ex2.approx.f32 ", "lg2.approx.f32 "):
        assert instr in sm75, f"missing SM75 instruction {instr}"
    assert "bf16" not in sm75


def test_smooth_gate_and_anti_collapse_equilibrium() -> None:
    g_min, g_max, lam = 0.06, 0.65, 0.02
    assert abs(ref_loop_gate(0.0, g_min, g_max) - 0.355) < 1e-7
    assert ref_loop_gate(float("nan"), g_min, g_max) == g_min
    assert ref_loop_gate(float("-inf"), g_min, g_max) == g_min
    assert ref_loop_gate(float("inf"), g_min, g_max) == g_max
    assert ref_barrier_grad(0.0, lam) == 0.0
    assert ref_barrier_grad(float("nan"), lam) == -lam

    z = -2.0
    m, v = 0.0, 0.0
    for step in range(1, 301):
        grad_z = ref_backward_barrier(z, 1.0, g_min, g_max, lam, 10.0)
        z, m, v = ref_adamw_projected(
            z, m, v, grad_z, lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8,
            bc1_inv=1.0 / (1.0 - 0.9 ** step), bc2_inv=1.0 / (1.0 - 0.999 ** step),
            z_lo=-8.0, z_hi=8.0,
        )
    g_final = ref_loop_gate(z, g_min, g_max)
    assert g_final > g_min + 0.015, f"gate collapsed to {g_final}"
    assert ref_loop_gate_deriv(z, g_min, g_max) > 0.0


def test_elr_v2_and_loop_connections() -> None:
    # Overflow-free softplus across huge magnitude inputs + NaN sanitization
    assert abs(ref_softplus(0.0) - math.log(2.0)) < 1e-7
    assert abs(ref_softplus(500.0) - 500.0) < 1e-6
    assert 0.0 <= ref_softplus(-500.0) < 1e-100
    assert ref_softplus(float("nan")) == 0.0
    assert abs(ref_silu(0.0)) < 1e-7 and ref_silu(2.0) > 1.7

    # Dory 2.0 ELR Eq. 2 beta clamping & NaN -> beta_min
    assert ref_elr_beta(float("nan"), 1.0, 0.06, 0.85) == 0.06
    assert ref_elr_beta(0.0, float("nan"), 0.06, 0.85) == 0.06
    b_mid = ref_elr_beta(0.0, 0.0, 0.06, 0.85)
    assert abs(b_mid - 0.5 * math.log(2.0)) < 1e-6
    assert ref_elr_beta(100.0, 100.0, 0.06, 0.85) == 0.85
    assert ref_elr_beta(-100.0, -100.0, 0.06, 0.85) == 0.06

    # ELR adaptive delta first vs recurrent branch
    y_rec = ref_elr_adaptive_delta(1.0, 3.0, 0.0, 0.0, 0.5, 0.06, 0.85, is_first=False)
    assert abs(y_rec - (1.0 + 0.5 * b_mid * 2.0)) < 1e-6
    y_first = ref_elr_adaptive_delta(1.0, 3.0, 0.0, 0.0, 0.5, 0.06, 0.85, is_first=True)
    assert abs(y_first - (3.0 + 0.5 * (b_mid - 1.0) * 2.0)) < 1e-6

    # Loop Connections (arXiv:2612.48093v1)
    lc = ref_loop_conn_residual(1.0, 2.0, 0.8, 0.0, 0.06, 0.65, 0.25)
    # target = 2.0 - 0.25 * 0.8 = 1.8; out = 1.0 + 0.355 * (1.8 - 1.0) = 1.284
    assert abs(lc - 1.284) < 1e-6
    # NaN alpha_sub sanitizes to 0.0
    lc_nan = ref_loop_conn_residual(1.0, 2.0, 0.8, 0.0, 0.06, 0.65, float("nan"))
    assert abs(lc_nan - 1.355) < 1e-6


def test_projected_adamw_anti_latch() -> None:
    z_new, m_proj, _ = ref_adamw_projected(
        -8.0, 0.5, 0.1, 2.0, 0.1, 0.9, 0.999, 1e-8, 1.0, 1.0, -8.0, 8.0
    )
    assert z_new == -8.0 and m_proj == 0.0
    z_up, m_up, _ = ref_adamw_projected(
        -8.0, -0.5, 0.1, -2.0, 0.1, 0.9, 0.999, 1e-8, 1.0, 1.0, -8.0, 8.0
    )
    assert z_up > -8.0 and m_up < 0.0


def test_depth_budget_and_seq_mean_hinge() -> None:
    out, (total, alpha, log2_ret) = ref_depth_budget_rescale([0.30] * 5, 0.50)
    assert abs(total - 1.50) < 1e-6
    assert abs(alpha - (1.0 / 3.0)) < 1e-6
    assert abs(sum(out) - 0.50) < 1e-6
    assert all(abs(g - 0.10) < 1e-6 for g in out)
    assert log2_ret < 0.0

    out2, (_, alpha2, _) = ref_depth_budget_rescale([0.08] * 5, 0.50)
    assert alpha2 == 1.0 and out2 == [0.08] * 5

    dL_dg = [-4.0, -4.0, 2.0, 3.0]
    tok_diff = [-2.0, -2.0, 1.0, 2.0]
    tok_grad = sum(g for d, g in zip(tok_diff, dL_dg) if d > 0.0)
    assert sum(dL_dg) < 0.0 and tok_grad > 0.0

    w = ref_seq_mean_hinge_weights([3.90], [3.85], [10, 20, -100, 40], margin=0.02, scale=0.55, seq_len=4)
    assert w == [0.55, 0.55, 0.0, 0.55]
    w_all = ref_seq_mean_hinge_weights([3.90], [3.85], [10, 20, 30, 40], margin=0.02, scale=0.55, seq_len=4)
    assert sum(wi * gi for wi, gi in zip(w_all, dL_dg)) < 0.0

    b = f32_to_bf16_bits(0.355)
    assert abs(bf16_bits_to_f32(b) - 0.355) < 0.002


def test_pytorch_autograd_module() -> bool:
    try:
        import torch
    except ImportError:
        print("PyTorch autograd: not run (requires PyTorch)")
        return False
    gate = make_rattle_loop_gate_module(g_min=0.06, g_max=0.65, init_g=0.25, lambda_b=0.02, alpha_sub=0.20)
    hc = torch.randn(4, 16, requires_grad=True)
    hn = torch.randn(4, 16, requires_grad=True)
    hp = torch.randn(4, 16, requires_grad=True)
    out = gate(hc, hn, hp)
    loss = (out ** 2).mean()
    loss.backward()
    assert hc.grad is not None and hn.grad is not None and hp.grad is not None
    assert gate.z_logit.grad is not None and torch.isfinite(gate.z_logit.grad)

    # Anti-latch AdamW projection test
    opt = torch.optim.AdamW([gate.z_logit], lr=0.1)
    with torch.no_grad():
        gate.z_logit.fill_(-6.0)
    gate.z_logit.grad = torch.tensor(5.0)
    opt.step()
    gate.project_adamw_momentum_(opt, z_lo=-6.0, z_hi=6.0)
    assert float(gate.z_logit.item()) == -6.0
    assert float(opt.state[gate.z_logit]["exp_avg"].item()) == 0.0
    return True


def main() -> None:
    test_ptx_entries_and_instructions()
    test_smooth_gate_and_anti_collapse_equilibrium()
    test_elr_v2_and_loop_connections()
    test_projected_adamw_anti_latch()
    test_depth_budget_and_seq_mean_hinge()
    autograd = test_pytorch_autograd_module()
    print("test_driver.py: 5 host suites PASS (SM87/SM75 PTX text + ELR v2 + LoopConn); "
          + ("PyTorch autograd PASS" if autograd else "PyTorch autograd NOT RUN"))


if __name__ == "__main__":
    main()
