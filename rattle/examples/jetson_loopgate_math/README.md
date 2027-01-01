# Rattle Recurrent Loop-Gate Mathematics & Anti-Loop-Collapse Suite (`jetson_loopgate_math`)

This example upgrades Rattle's PTX backend, zero-axiom AnTT proof library (`ptx-model/antt/src/LoopGateMath.antt`), pure-Rattle SM 8.7 / SM 7.5 GPU kernels, and PyTorch `autograd.Function` driver to natively model and prevent **recurrent loop-gate collapse** in looped transformers (including Dory 2.0 Elastic Latent Recurrence Eq. 2 and Loop Connections `arXiv:2612.48093v1`).

See also [`../python_proved_loopgate/README.md`](../python_proved_loopgate/README.md) for the companion zero-`unsafe`, 100% `#[total]` `cargo rattle pyext` CPython `abi3` / NumPy / PyTorch `custom_op` package (8/8 functions proved directly by `cargo rattle prove --no-cache`, `axioms=[]`).

## Diagnosing gate collapse

Use the [portable gate library and trace reader](../recurrent_training/loop_gate/README.md) to check the arithmetic behind three distinct effects.

1. **Projection and momentum.** A clamp in the forward path can have a zero derivative outside its interval. At an endpoint the derivative depends on the implementation. Projecting the optimiser state after a step is different. Its first moment can keep proposing steps out of range even when a fresh gradient points back in.
2. **Selection by the loss.** A per-token hinge adds weight only where it is active. This can reverse the sign of the net gradient. Compute the two signed sums on the same examples to test whether it actually happened.
3. **Repeated residuals.** Five gates of 0.30 sum to 1.50, yet the coefficient on the direct old-state path is 0.70⁵ = 0.16807. The sum measures a chosen depth budget. The full Jacobian also depends on the recurrent proposals, so a budget violation alone cannot establish overshoot.

## Compiler PTX Builtins Added (`rattle/compiler/backend/ptx/src/builtins.rt`)

- All targets (`sm_70`+): `rattle_gpu_abs_f32` (`abs.f32`), `rattle_gpu_sqrt_approx_f32` (`sqrt.approx.f32`), `rattle_gpu_rcp_approx_f32` (`rcp.approx.f32`), `rattle_gpu_lg2_approx_f32` (`lg2.approx.f32`), and `rattle_gpu_softplus_approx_f32` (overflow-free `max(x, 0) + ln(1 + exp(-|x|))` via `ex2.approx.f32` / `lg2.approx.f32`, mapping `NaN -> 0.0`).
- Turing/Ampere/Orin/Hopper (`sm_75`+; statically refused on `sm_70`):
  - `rattle_gpu_tanh_approx_f32` (`tanh.approx.f32`)
  - `rattle_gpu_sigmoid_approx_f32` (`0.5 * tanh(0.5 * x) + 0.5`, overflow-free for all finite/`±inf` inputs)
  - `rattle_gpu_silu_approx_f32` (`x * sigmoid(x)`)
  - `rattle_gpu_loop_gate_f32(z, g_min, g_max)` (NaN-sanitizing smooth affine-sigmoid gate in `[g_min, g_max]`, mapping `NaN -> g_min`)
  - `rattle_gpu_loop_barrier_grad_f32(z, lambda_b)` (singularity-free exact logit-space log-barrier gradient `lambda_b * clamp(tanh(z / 2), -1, 1)`, mapping `NaN -> -lambda_b`)
  - `rattle_gpu_elr_beta_f32(gate_logit, state_alpha, beta_min, beta_max)` (Dory 2.0 ELR Eq. 2 `clamp(sigmoid(gate_logit) * softplus(state_alpha), beta_min, beta_max)`, mapping `NaN -> beta_min`)
  - `rattle_gpu_loop_residual_f32(h_prev, h_new, z_logit, g_min, g_max)` (fused `h_prev + g * (h_new - h_prev)` using `rattle_gpu_loop_gate_f32` + `fma.rn.f32`)

## Zero-Axiom Formal Proofs (`proof/src/Lib.antt` & `ptx-model/antt/src/LoopGateMath.antt`)

Checked via `antt check --no-cache` (`76` declarations admitted, `0` rejected, `0` holes, `0` axioms, `0` warnings; `20/20` adversarial negative mutants rejected by `check_proof.py`):

1. **Smooth affine-sigmoid interiority & non-vanishing derivative**: `gMin <= gateGuarded <= gMax`, `NaN -> gMin`, strict interior ceiling `gateAffine < gMax`, and `dg/dz > 0` for all `0 < s < 1000`.
2. **Singularity-free logit-space log-barrier anti-collapse equilibrium**: universally proves that for every finite downward gradient bound `M` and `lambda_b > 0`, whenever `m * delta * s + 2 * lambda_b * s < lambda_b * 1000`, upward log-barrier restoration strictly dominates collapse pressure, while `|dB/dz| <= lambda_b` everywhere (no `1 / (g - g_min)` pole).
3. **Per-token hinge reversal and sign preservation under a common sequence weight** (plus exact `ignore_index = -100` zeroing).
4. **Projected AdamW boundary-momentum anti-latch**: clears into-boundary latch momentum while preserving escape and interior momentum.
5. **Bound on the sum of gate fractions**: proves `sum_{j=0}^{4} g'_j <= B_max` universally for rescaled 5-slot gates while leaving within-budget gates unchanged.
6. **Forever-training adaptive gate-LR governor bounds**.
7. **Dory 2.0 Elastic Latent Recurrence (ELR Eq. 2) boundedness & non-collapse**: proves `betaMin <= elrBetaGuarded <= betaMax`, `NaN -> betaMin`, strict contraction `1000 - beta > 0`, and effective step `elrEffStep <= betaMax < 1000`.
8. **Loop Connections (`arXiv:2612.48093v1`) prior-residual subtraction stability**: proves `alphaSub = 0` is non-expansive (`<= 1000`) and for any clamped `alphaSub <= 1000` with `gMax < 1000`, single-loop norm multiplier is bounded by `1000 + gMax < 2000`.

## Pure-Rattle GPU Kernels, PyTorch Autograd Module & Physical Jetson AGX Orin (SM 8.7) Qualification

- `sm_87.ptx` (8 kernels, `src/lib.rt`): `loop_gate_forward_f32`, `loop_gate_backward_barrier_f32`, `loop_gate_adamw_projected_f32`, `depth_budget_rescale_f32`, `seq_mean_hinge_weights_f32`, `loop_residual_affine_bf16x2`, `elr_adaptive_delta_guarded_bf16x2`, and `loop_conn_residual_bf16x2`.
- `sm_75.ptx` (7 portable FP32 kernels, `src/sm75.rt`): Turing (`RTX 2060` / `GTX 1660S` / `T4`) suite without BF16, including `elr_adaptive_delta_guarded_f32` and `loop_conn_residual_f32`.
- `rattle_loopgate_driver.py`: ARM64-ABI-safe `ctypes` CUDA Driver API loader with automatic PTX `.param` count/type validation + drop-in PyTorch `make_rattle_loop_gate_module()` (`RattleAntiCollapseLoopGate` with `torch.autograd.Function` and `project_adamw_momentum_`).
- Assembled on Jetson AGX Orin (`ptxas -O3 -arch=sm_87 -v` and `-arch=sm_75 -v`): **0 bytes stack frame, 0 spill stores, 0 spill loads** across all 8 SM 8.7 kernels (`12–19` registers) and all 7 SM 7.5 kernels (`12–18` registers).
- Physical SM 8.7 execution (`check_device.py`):
  - Parity & sanitization: max gate error `1.28e-6`, max barrier error `8.67e-8`, max backward `dz` error `8.26e-6`, `seq_mean_hinge_weights_f32` exact `0.0` diff, BF16x2 max diffs `0.0039` (`loop_residual_affine_bf16x2`, `elr_adaptive_delta_guarded_bf16x2`) and `0.0078` (`loop_conn_residual_bf16x2`), and zero non-finite outputs under `NaN`/`±500` injections.
  - 300-step GPU adversarial collapse test (`dL/dg = +1.0`): held strict interior equilibrium `g* = 0.079323 > 0.06` (`dg/dz = 0.01869 > 0`).
  - K=6 depth budget: damped `1.50 -> 0.50` (`alpha = 0.333333`, `log2_retention = -0.760015`).
  - 512K-element BF16x2 speedups vs PyTorch eager on Orin SM 8.7: `loop_residual_affine_bf16x2` **22.04×** (`0.0212 ms` vs `0.4668 ms`), `elr_adaptive_delta_guarded_bf16x2` **22.31×** (`0.0218 ms` vs `0.4867 ms`), and `loop_conn_residual_bf16x2` **16.38×** (`0.0387 ms` vs `0.6339 ms`).
  - Matched 120-step synthetic K=4 GPU proxy A/B (`V=64, d=128, B=16, T=32`; setup/stability check, not a full 700M pretraining benchmark): hard-clamped `tanh` + per-token hinge baseline collapsed all 3 gates to floor `[0.06, 0.06, 0.06]` (`val_nll_k4 = 4.1871`), whereas `RattleAntiCollapseLoopGate` (`loop_conn_residual_bf16x2` + `seq_mean_hinge_weights_f32`) held interior gates `[0.08856, 0.08856, 0.08856]` (`val_nll_k4 = 4.1855`, zero gate collapse).

## Verification Commands

```bash
python3 -B rattle/examples/jetson_loopgate_math/check_release.py
python3 -B rattle/examples/jetson_loopgate_math/test_driver.py
python3 -B rattle/examples/jetson_loopgate_math/check_proof.py
python3 -B rattle/examples/jetson_loopgate_math/check_device.py   # on NVIDIA SM87 GPU
```
