# `python_proved_loopgate` — Formally Proved Recurrent Loop-Gate Mathematics for Python, NumPy, and PyTorch

Zero-`unsafe`, zero-axiom, 100% `#[total]` Rattle crate exporting 8 recurrent looped-transformer anti-collapse primitives to Python 3.11+ (`abi3` wheel), NumPy (PEP 3118 zero-copy buffers), and PyTorch (`torch.library.custom_op` + `FakeTensorMode`) via `cargo rattle pyext`.

## Proved Exports (8/8 `#[total]`, `axioms=[]`, level `A1-proved-mir-total`)

| Export | What is formally proved (`cargo rattle prove --no-cache`) |
|---|---|
| `gate_affine_permille(s, g_min, g_max)` | Strict interiority `0 < g_min <= g <= g_max < 1000`; invalid inputs return status `1` (`ValueError`) without mutating output. |
| `gate_deriv_permille(s, g_min, g_max)` | Non-vanishing interior Jacobian numerator `(g_max - g_min) * s * (1000 - s) > 0` for every `0 < s < 1000`, `g_min < g_max`. |
| `check_anti_collapse_eq(m, delta, lam, s)` | Overflow-free restoring margin `restore - collapse > 0` whenever strictly inside the anti-collapse zone. |
| `barrier_grad_abs_permille(lam, s)` | Bounded `|dB/dz| <= lam` everywhere on `s <= 1000` and exact `0` at midpoint `s == 500`. |
| `project_momentum_dir(boundary, m_dir)` | Clears into-boundary AdamW momentum latch while preserving escape and interior directions. |
| `depth_budget_rescale_into(gates_in, gates_out, b_max)` | Overflow-free cumulative depth-budget rescaling with formal loop invariant `total <= i * 999` in [`proofs/Invariants.antt`](proofs/Invariants.antt). |
| `seq_mean_hinge_mask_into(targets, seq_active, out_weights, scale, seq_len)` | Vectorized sequence-mean monotonic hinge mask with exact `ignore_index == -100` zeroing (registered under `torch.ops.python_proved_loopgate.*`). |
| `elr_loop_conn_admit(beta_milli, exit_milli, alpha_sub_milli, beta_min, beta_max)` | Dory 2.0 ELR Eq. 2 + Loop Connections (`arXiv:2612.48093v1`) admission proving `out_step <= beta_max < 1000`. |

## Build & Verify

```bash
cargo rattle pyext --prove --no-cache --require-proved --wheel --torch-ops --release
python3 -B test_proved_pyext.py
python3 -B verify_mutants.py
```

## Proof Boundary

Proofs cover every Rattle function down to MIR/contracts (`axioms=0`, `A1-proved-mir-total`). At the Python FFI boundary, RFC 0000-python-interop hypotheses `H1..H8` apply (inspectable at runtime via `python_proved_loopgate.hypotheses()` and `python_proved_loopgate.__rattle_proof__`).

## PyTorch graph capture

With the built extension on `PYTHONPATH`, run `python3 -B test_torch_compile.py`
using PyTorch 2.4+ and NumPy. The generated functional CPU adapter accepts
strided inputs (copying read-only non-contiguous tensors when necessary) and
returns contiguous CPU output. The fake kernel uses the identical metadata
contract, including dtype, device, and layout, so a transposed input does not
advertise misleading output strides during `torch.compile` capture. This check
uses a GraphModule backend and does not claim Inductor or CUDA acceleration.
