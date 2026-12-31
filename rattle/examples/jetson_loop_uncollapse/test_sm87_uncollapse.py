#!/usr/bin/env python3
"""Live Orin SM87 GPU parity & NaN-guard verification for rattle_uncollapse_sm87.cubin (<15 MB VRAM)."""
import json, math, sys, time
from pathlib import Path
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from rattle_uncollapse_driver import RattleUncollapseDriver
from loop_uncollapse import compute_seq_mono_multipliers

drv = RattleUncollapseDriver(THIS_DIR / "rattle_uncollapse_sm87.cubin")

# 1. Parity + boundary + NaN test for projected_clamp_loop_gates_master_bf16
gmin, gmax = 0.06, 0.65
lo, hi = math.atanh(gmin), math.atanh(gmax)
master = torch.tensor([lo - 0.02, lo, 0.25, hi + 0.05, float("nan"), -0.99], device="cuda", dtype=torch.float32)
bf16 = torch.zeros(6, device="cuda", dtype=torch.bfloat16)
mom = torch.tensor([+0.015, -0.004, +0.003, -0.012, +0.009, +0.77], device="cuda", dtype=torch.float32)

# Expected:
# idx 0: below lo -> clamped to lo, at_lo=True, m=+0.015 -> cleared to 0.0
# idx 1: at lo -> lo, at_lo=True, m=-0.004 (escape!) -> preserved -0.004
# idx 2: interior 0.25 -> 0.25, m=+0.003 -> preserved +0.003
# idx 3: above hi -> hi, at_hi=True, m=-0.012 (outward!) -> cleared to 0.0
# idx 4: NaN -> reset to lo, at_lo=True, m=+0.009 -> cleared to 0.0
# idx 5: untouched (n=5)
drv.projected_clamp_loop_gates_master_bf16(master, bf16, mom, gamma_min=gmin, gamma_max=gmax, n=5)
torch.cuda.synchronize()

exp_master = torch.tensor([lo, lo, 0.25, hi, lo, -0.99], device="cuda", dtype=torch.float32)
exp_mom = torch.tensor([0.0, -0.004, 0.003, 0.0, 0.0, 0.77], device="cuda", dtype=torch.float32)
err_master = float((master - exp_master).abs().max().item())
err_bf16 = float((bf16[:5].float() - exp_master[:5].to(torch.bfloat16).float()).abs().max().item())
err_mom = float((mom - exp_mom).abs().max().item())
assert err_master < 1e-6, f"master err {err_master}"
assert err_bf16 == 0.0, f"bf16 err {err_bf16}"
assert err_mom < 1e-6, f"mom err {err_mom}"

# 2. Parity test for seq_mono_weights_f32 across 20 random batches (B=4, T=512)
max_w_err = 0.0
torch.manual_seed(42)
for _ in range(20):
    B, T = 4, 512
    tw = torch.rand((B, T), device="cuda", dtype=torch.float32) * 1.35 + 0.5
    nll_ref = torch.rand((B, T), device="cuda", dtype=torch.float32) * 4.0 + 1.0
    # Deliberately mix sequences that beat ref by >0.03 and sequences that don't
    shifts = torch.tensor([-0.08, -0.01, +0.05, -0.05], device="cuda").view(B, 1)
    nll_k = nll_ref + shifts + torch.randn((B, T), device="cuda") * 0.15
    lam, margin = 0.55, 0.03
    out_gpu = drv.seq_mono_weights_f32(tw, nll_k.reshape(-1), nll_ref.reshape(-1), B, T, lam, margin)
    seq_mult, _ = compute_seq_mono_multipliers(nll_k.reshape(-1), nll_ref.reshape(-1), B, T, lam, margin)
    ref_w = (tw * seq_mult) * (1.0 / float(B * T))
    max_w_err = max(max_w_err, float((out_gpu - ref_w).abs().max().item()))
assert max_w_err < 1e-6, f"seq_mono_weights err {max_w_err}"

# 3. Quick latency microbenchmark (200 launches)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(200):
    drv.projected_clamp_loop_gates_master_bf16(master, bf16, mom, gamma_min=gmin, gamma_max=gmax, n=5)
    _ = drv.seq_mono_weights_f32(tw, nll_k.reshape(-1), nll_ref.reshape(-1), 4, 512, 0.55, 0.03)
torch.cuda.synchronize()
us_per_pair = (time.perf_counter() - t0) * 1e6 / 200.0

receipt = {
    "ok": True,
    "cubin_sha256": drv.cubin_sha256,
    "launches": drv.total_launches,
    "launches_by_kernel": dict(drv.launches_by_kernel),
    "projected_clamp_err_master": err_master,
    "projected_clamp_err_bf16": err_bf16,
    "projected_clamp_err_mom": err_mom,
    "seq_mono_weights_max_err": max_w_err,
    "us_per_kernel_pair": round(us_per_pair, 2),
    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
}
(THIS_DIR / "sm87_parity_receipt.json").write_text(json.dumps(receipt, indent=2))
print("[SM87 PARITY PASS]", json.dumps(receipt))
