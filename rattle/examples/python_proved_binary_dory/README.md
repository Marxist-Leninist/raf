# Proved Binary Transformer & Binary Looped Dory 4B 2.0 Python Extension (`python_proved_binary_dory`)

Zero-`unsafe`, zero-axiom, 100% `#[total]` native CPython 3.11+ `abi3` extension and
PyTorch `torch.library.custom_op` (`FakeTensorMode`-compatible) package proved directly
by `cargo rattle prove --no-cache` and built via `cargo rattle pyext --prove --no-cache --require-proved --wheel --torch-ops --release`.

## Exported Proved Functions (8)

1. `binary_l1_scale_u64(sum_abs, n)` — Exact L1 optimal binary scale bracket `alpha * n <= sum_abs` with `n == 0` rejection.
2. `binary_ste_clip_permille(abs_w_milli, bound_milli, grad_mag)` — Straight-Through Estimator gradient clip gate.
3. `symlog4_rank_step(rank, dir_up, move_ok)` — Discrete 4-bit SYMLOG4 `0..=15` 1-Lipschitz transition.
4. `hysteresis_flip_admit(snr_milli, tau_milli, count, h_req)` — Soft-SNR + Sign-Flip Hysteresis state machine.
5. `dory_elr_contraction_admit(rho_milli, eps_bin_milli, alpha_milli, a_min, a_max)` — Rejects unstable `Q1_0` (`rho >= 1000`), enforces strict interior prelude anchor band, and certifies uniform finite error ceiling `E_inf` for all loop counts `K`.
6. `gdp_householder_beta_admit(beta_milli)` — Enforces Gated DeltaProduct Householder spectral contraction `beta <= 2.0`.
7. `symlog4_step_into(ranks, dir_up, move_ok, out_ranks)` — Vectorized NumPy & `torch.ops.python_proved_binary_dory.symlog4_step_into`.
8. `dory_core_hysteresis_flip_into(snr_milli, counts_in, flips_out, tau_milli, h_base, k_loops)` — Vectorized NumPy & `torch.ops.python_proved_binary_dory.dory_core_hysteresis_flip_into` enforcing `1/K` core flip conservation (`h_eff = h_base * k_loops`).

## Verification

```bash
cargo rattle pyext --prove --no-cache --require-proved --wheel --torch-ops --release
python3 verify_mutants.py
python3 test_proved_pyext.py
```
