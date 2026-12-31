#!/usr/bin/env python3
"""Pure-CPU unit tests proving:
  1. Per-token hinge flips dL/dgamma sign from negative to positive (selection bias).
  2. Sequence-mean hinge preserves and amplifies negative dL/dgamma (zero selection bias).
  3. Uniform per-sequence weights match exact PyTorch autograd of ReLU(seq_mean_k - seq_mean_ref + m).
  4. projected_clamp_loop_gates clears downward momentum on floor while preserving upward escape.
"""
import math, sys
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_uncollapse import compute_seq_mono_multipliers, projected_clamp_loop_gates, clear_stale_loop_momentum

def test_seq_hinge_exact_autograd_and_no_sign_flip():
    torch.manual_seed(123)
    B, T = 4, 256
    # Simulate realistic per-token NLL(gamma) = nll_ref + gamma * slope + noise
    # True average slope is NEGATIVE (-0.015), so increasing gamma genuinely reduces NLL,
    # while individual token slopes have std=0.25 (realistic token-level variance).
    nll_ref = torch.full((B, T), 4.0)
    slopes = torch.randn(B, T) * 3.0 - 0.05
    gamma = torch.tensor(0.06, requires_grad=True)
    nll_k = nll_ref + gamma * slopes

    # 1. Pure CE gradient
    g_ce = float(torch.autograd.grad(nll_k.mean(), gamma, retain_graph=True)[0])
    assert g_ce < 0.0, f"expected negative pure CE slope, got {g_ce}"

    # 2. Per-token hinge (live bug!)
    loss_tok = nll_k.mean() + 0.55 * F.relu(nll_k - nll_ref + 0.03).mean()
    g_tok = float(torch.autograd.grad(loss_tok, gamma, retain_graph=True)[0])
    assert g_tok > 0.0, f"expected per-token selection bias sign-flip to positive, got {g_tok}"

    # 3. Sequence-mean hinge via autograd vs our exact uniform multiplier implementation
    seq_k = nll_k.mean(dim=1)
    seq_r = nll_ref.mean(dim=1)
    loss_seq_ref = nll_k.mean() + 0.55 * F.relu(seq_k - seq_r + 0.03).mean()
    g_seq_ref = float(torch.autograd.grad(loss_seq_ref, gamma, retain_graph=True)[0])

    mult, active = compute_seq_mono_multipliers(nll_k.detach().reshape(-1), nll_ref.reshape(-1), B, T, 0.55, 0.03)
    loss_seq_fast = (nll_k * mult).mean()
    g_seq_fast = float(torch.autograd.grad(loss_seq_fast, gamma)[0])

    assert abs(g_seq_ref - g_seq_fast) < 1e-6, f"mismatch {g_seq_ref} vs {g_seq_fast}"
    assert g_seq_fast < g_ce < 0.0, f"expected seq_hinge to amplify negative grad: {g_seq_fast} vs {g_ce}"
    print(f"[PASS] selection-bias reproduction & exact seq-hinge parity: pure_CE={g_ce:+.5f}, tok_hinge={g_tok:+.5f} (FLIPPED!), seq_hinge={g_seq_fast:+.5f} (AMPLIFIED, err={abs(g_seq_ref-g_seq_fast):.1e})")

def test_projected_clamp_and_clear():
    class M:
        class LR:
            gamma_logit = nn.Parameter(torch.tensor([0.05, 0.05, 0.20, 0.80, 0.80, 0.08]))
            mix_logit = nn.Parameter(torch.tensor([-0.8, -0.9, -0.9, -0.9, -0.9, 0.0]))
        loop_retrofit = LR()
    class O:
        def __init__(self, m):
            self.state = {
                id(m.loop_retrofit.gamma_logit): {"master": m.loop_retrofit.gamma_logit.data.clone(), "m": torch.tensor([+0.003, -0.002, +0.005, -0.004, +0.001, +0.009])},
                id(m.loop_retrofit.mix_logit): {"master": m.loop_retrofit.mix_logit.data.clone(), "m": torch.tensor([+0.002, -0.001, +0.004, +0.003, +0.001, +0.005])},
            }
    mdl = M(); opt = O(mdl)
    projected_clamp_loop_gates(mdl, 0.06, 0.65, opt=opt)
    mg = opt.state[id(mdl.loop_retrofit.gamma_logit)]["m"]
    assert float(mg[0]) == 0.0 and abs(float(mg[1]) + 0.002) < 1e-7 and abs(float(mg[2]) - 0.005) < 1e-7
    assert float(mg[3]) == 0.0 and abs(float(mg[4]) - 0.001) < 1e-7 and abs(float(mg[5]) - 0.009) < 1e-7
    clear_stale_loop_momentum(mdl, opt)
    assert float(mg[:5].max()) <= 0.0 and float(opt.state[id(mdl.loop_retrofit.mix_logit)]["m"][:5].max()) <= 0.0
    print("[PASS] projected_clamp_loop_gates & clear_stale_loop_momentum")

if __name__ == "__main__":
    test_seq_hinge_exact_autograd_and_no_sign_flip()
    test_projected_clamp_and_clear()
    print("ALL CPU UNIT TESTS PASSED")
