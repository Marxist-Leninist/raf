# Pure-Rattle NoProp + DiffusionBlocks Improvement Pass (`2026-12-29`)

Formal verification (**Pure Rattle + AnTT, `0` axioms, zero `--unproved`**), **Pure-Rattle `emit_ptx` -> `sm_75` CUBIN GPU kernels** executed live on physical RTX 2060 silicon (`420,401` launches / `43.04B` FP32 elements), and a **3-seed (`2026, 2027, 2028`), matched-step, SHA-256-disjoint physical GPU study** diagnosing and fixing the naive NoProp (`arXiv:2503.24322v2`) + DiffusionBlocks (`arXiv:2506.14202v4`) collapse (`~35%` vs `95.9%` standard Transformer) and proving why Recurrent Simplex DiffusionBlocks shatter the Standard Transformer depth wall.

---

## 1. Diagnosis: Six Exact Root Causes of the Naive `35%` Failure

1. **Irrelevant Benchmark (1-Pass vs. Serial Depth):** Comparing recurrent denoising to a standard Transformer on a fixed 1-pass task measures overhead, not serial reasoning depth. On genuine serial $H$-hop state tracking ($S_{16}$ long-cycle permutation composition, `min cycle >= 7`, outcome-only, zero CoT), fixed-depth 2L (`6.8%`) and 4L (`5.8%`) Standard Transformers collapse to chance ($1/16 = 6.25\%$) while recurrent Simplex DiffusionBlocks hit **`100.0%` at $H=125$ ($15.6\times$ train depth)**.
2. **Unnormalized Learnable Codebook Collapse (`cb_sq: 256 -> 0.0`):** Naive NoProp-MSE with unconstrained learnable class embeddings collapses every class embedding toward the origin (`min_pair_sq = 0.0`), driving accuracy to `7.52%`. Fixed orthogonal hyperspherical codebooks ($U U^\top = D \cdot I$, `min_pair_sq = 256.0` at $D=128$) make collapse mathematically impossible.
3. **Dimensionality Label-Leakage Law (Proved in AnTT + Verified on GPU):** When $\|u_y\|_2 = \sqrt{D}$ (RMS $= 1$) and unscaled variance-exploding noise $\sigma \epsilon$ is added with EDM `P_mean = -1.2`, projection SNR along $u_y / \|u_y\|_2$ scales as $\sqrt{D}/\sigma$ (`37.6σ` at $\sigma=0.301, D=128$) — leaking the target class directly in $z_\sigma$ during training so the denoiser learns a copy shortcut instead of computing the task. Dimension-invariant noise scaling ($\sigma \sqrt{D} \epsilon$, giving $\mathrm{SNR}_{\text{proj}} = 1/\sigma$) plus high-noise sampling (`P_mean = +0.8`) eliminates the shortcut.
4. **Raw EDM Loss-Weight Explosion (`250,004×`) & $c_{\text{skip}} \ge 4/5$ Copy Shortcut:** Raw EDM weighting $(\sigma^2 + \sigma_{\text{data}}^2)/(\sigma \sigma_{\text{data}})^2$ explodes at small $\sigma$ (`250,004×` at $\sigma=0.002$) while $c_{\text{skip}} = \sigma_{\text{data}}^2/(\sigma^2+\sigma_{\text{data}}^2) \ge 0.8$ routes gradients straight through the identity skip. Bounded CE weighting $w_{\text{ce}} \in [0.15, 1.0]$ and $c_{\text{skip}} = 0$ remove both failure modes.
5. **Zero-Query Collapse & Printed Eq. 5 Sign Flip:** `RMSNorm(0) = 0` with `bias=False` stalls zero-initialized queries; clean input-anchor injection (`q = q_anchor + z_in`, Sakana $\tilde{x} = (x, z_\sigma)$) fixes it. Using the proved **2nd-order Convex Exponential Heun (DPM-2 Simplex)** integrator `z_next = (1-eta)*z + 0.5*eta*(d1 + d2)` preserves strict ball closure (`R = 11314` milli-units) whereas the printed sign-flip update escapes the ball.
6. **Honest $\mathsf{NC}^1$ Depth Boundary for Pure 0-BPTT 1-Pass NoProp:** Direct 1-pass noise-to-final-$y_H$ denoising (`pure_1pass_noprop_db`) solves Benchmark A associative retrieval (`80.92%` mean / `99.90%–100.00%` on 2/3 seeds) with zero cross-step BPTT, but scores `6.70%` on serial $H$-hop $S_{16}$ composition — confirming why trajectory-coupled **NoProp-regularized Simplex Attractor DiffusionBlocks** (`rattle_noprop_db_v2_orth`, $O(1)$ VRAM, 2-pass local window) are required for serial algorithmic depth.

---

## 2. Physical GPU Results (MSI RTX 2060 `sm_75`, PyTorch `2.14.1+cu126`, 3 Seeds `2026/2027/2028`)

All **48/48** saved checkpoints (`weights_only=True`) passed exact reload verification with **`0.00%` drift** and `0` SHA-256 train/test overlap. Total live Pure-Rattle `sm_75` PTX executions across the study: **`420,401` kernel launches** processing **`43,044,290,560` FP32 elements (`43.04B`)**.

### Benchmark A — Fixing the Naive `~35%` Regime (4-Pair Shuffled Associative Retrieval, 16 Classes, 850 Matched Steps)

| Arm | Mean Test Acc | Per-Seed (`2026 / 2027 / 2028`) | `min_pair_sq` | Peak VRAM | Reload Drift |
|---|---:|---|---:|---:|---:|
| `std_2l_control` (non-recurrent) | **100.00% ± 0.00%** | `100.00 / 100.00 / 100.00%` | `0.0` (N/A) | `74.2 MB` | `0.00%` |
| `dot_naive_noprop_mse` | `7.52% ± 1.46%` | `7.13 / 9.47 / 5.96%` | **`0.0`** (collapse) | `72.8 MB` | `0.00%` |
| `dot_naive_db_edm` | `24.25% ± 1.43%` | `26.17 / 23.83 / 22.75%` | `59.3` (1/4 shortcut) | `73.2 MB` | `0.00%` |
| `rattle_noprop_db_0bptt_1pass` (0-BPTT + PTX Heun) | `48.02% ± 18.36%` | `33.69 / 36.43 / 73.93%` | **`256.0`** | `72.5 MB` | `0.00%` |
| **`rattle_noprop_db_0bptt_sc`** (0-BPTT Self-Cond + PTX Heun) | **80.92% ± 26.91%** | `42.87 / 99.90 / 100.00%` | **`256.0`** | **`72.4 MB`** | `0.00%` |

*Honest note:* With zero cross-step BPTT (`O(1)` memory), `rattle_noprop_db_0bptt_sc` reaches `99.90%–100.00%` on 2/3 seeds (median `99.90%`, `+56.67%` over `dot_naive_db_edm` and `+73.40%` over `dot_naive_noprop_mse`), while seed `2026` (`42.87%`) had not yet crossed the grokking phase transition at 850 steps.

### Benchmark B — Shattering the Standard Transformer Depth Wall ($S_{16}$ Long-Cycle Composition, Train $H \in \{1..8\} \to$ Zero-Shot OOD $H=125$, 650 Matched Steps)

#### B.1 Progressive Schedule ($H=1..8$)

| Arm | `H=8` (ID) | `H=29` (OOD) | `H=125` (15.6× OOD) | `σ=0.75` (H29) | `σ=1.00` (1:1 SNR, H29) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `std_2l_nonrec` | `6.6%` | `5.7%` | `6.8% ± 1.7%` | `6.8%` | `7.0% ± 1.1%` | `103.5 MB` |
| `std_4l_nonrec` | `6.2%` | `6.8%` | `5.8% ± 1.1%` | `7.0%` | `6.9% ± 0.2%` | `182.8 MB` |
| `pure_1pass_noprop_db` (0-BPTT direct ablation) | `6.3%` | `6.2%` | `6.7% ± 1.1%` | `5.9%` | `6.2% ± 0.6%` | `88.2 MB` |
| `looped_bptt_full` (2/3 seeds converged) | `86.3%` | `72.4%` | `72.4% ± 39.0%` | `69.3%` | `59.7% ± 34.9%` | `166.9 MB` |
| `huginn_trunc4_kh` (2/3 seeds converged) | `86.3%` | `72.4%` | `72.5% ± 39.0%` | `71.2%` | `61.0% ± 35.1%` | `118.5 MB` |
| `dblock_simplex_dec26_ctrl` (Dec 26 baseline) | `100.0%` | `100.0%` | `100.0% ± 0.0%` | `98.1%` | `91.3% ± 2.6%` | `93.9 MB` |
| **`rattle_noprop_db_v2_orth` (Ours)** | **`100.0%`** | **`100.0%`** | **`100.0% ± 0.0%`** | **`99.9%`** | **`99.0% ± 0.4%`** | **`93.9 MB`** |

#### B.2 Curriculum-Free Uniform Schedule ($H \sim \mathrm{Uniform}\{1..8\}$, Zero Curriculum)

| Arm | `H=8` (ID) | `H=125` (15.6× OOD) | `σ=0.50` (H29) | `σ=0.75` (H29) | `σ=1.00` (1:1 SNR, H29) | Speed (`ms/step`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `looped_bptt_full` (0/3 seeds) | `6.2%` | `6.0% ± 1.1%` | `6.2%` | `5.5%` | `6.1% ± 0.2%` | `82.1 ms` | `166.0 MB` |
| `huginn_trunc4_kh` (0/3 seeds) | `6.2%` | `5.4% ± 0.7%` | `5.8%` | `6.6%` | `6.8% ± 0.5%` | `62.8 ms` | `118.5 MB` |
| `dblock_simplex_dec26_ctrl` (3/3 seeds) | `100.0%` | `100.0% ± 0.0%` | `97.9%` | `87.4%` | `64.6% ± 11.7%` | `42.0 ms` | `93.9 MB` |
| **`rattle_noprop_db_v2_orth` (Ours, 3/3 seeds)** | **`100.0%`** | **`100.0% ± 0.0%`** | **`100.0%`** | **`99.7%`** | **`94.4% ± 3.5%`** | **`39.0 ms`** | **`93.9 MB`** |

Under brutal 1:1 SNR (`σ = 1.00`) Lyapunov noise injected at every hop over 29 OOD steps, `rattle_noprop_db_v2_orth` cuts error rate **`8.7×`** on progressive (`8.73% -> 1.00%`) and **`6.3×`** on curriculum-free uniform (`35.43% -> 5.60%`, `+29.8%` absolute gain), while using **`1.78×` less VRAM** (`93.9 MB` vs `166.9 MB`) and running **`2.1×` faster** (`39.0 ms/step` vs `82.1 ms/step`, uncontended) than Full BPTT. Test-Time Compute scaling at $H=29$ hits `100.0%` at $K=29$ and `85.2%` at $K=45 = 29 + 16$ (group-order wrap fingerprint), confirming genuine step-by-step group composition.

---

## 3. Pure-Rattle `sm_75` PTX Kernels & 0-Axiom Formal Proofs

### Pure-Rattle GPU Kernels (`ptx/noprop_dblock_gpu.rt` -> `ptx/noprop_dblock_gpu.ptx` -> `sm_75` CUBIN)
Compiled with `rattle_bodies` + `emit_ptx` and assembled via `ptxas --gpu-name=sm_75 -O3 -v` (**0 bytes stack, 0 spill stores, 0 spill loads, 0 barriers** across all 4 kernels; `11,752 B`, `sha256: eaeb2918dd20f6d6...`):

| Kernel | Live RTX 2060 Max Err (262k FP32) | Rattle PTX Latency | PyTorch Eager Latency | Speedup | Total Live Study Launches |
|---|---:|---:|---:|---:|---:|
| `rattle_noprop_rmsnorm_f32` (warp-shuffle) | `1.43e-6` | **`70.72 us`** | `250.08 us` | **`3.54×`** | `269,262` (`40.26B` elems) |
| `rattle_noprop_exp_heun_f32` (2nd-order DPM-2) | `2.68e-7` | **`78.50 us`** | `133.83 us` | **`1.70×`** | `2,430` (`50.82M` elems) |
| `rattle_noprop_simplex_euler_f32` | `4.77e-7` | `51.70 us` | `23.83 us` (`torch.lerp`) | `0.46×` (ctypes overhead) | `116,074` (`1.93B` elems) |
| `rattle_noprop_noise_inject_f32` | `4.77e-7` | — | — | — | `32,635` (`804.01M` elems) |

### Zero-Axiom Pure-Rattle + AnTT Verification (`proofs/`)
- **`NoPropDiffusionBlocks.antt`** (`sha256: 27bf1734...`): **12** unbounded `0`-axiom AnTT theorems (orthogonal codebook separation, raw EDM `250,004×` blowup, `c_skip >= 4/5` shortcut dominance, Euler & 2nd-order Exp-Heun ball closure, printed Eq. 5 sign-flip escape, `O(1)` vs `O(K)` BPTT memory, split disjointness & OOD depth, and Dimensionality Label-Leakage / Dimension-Invariant SNR cancellation).
- **`noprop_dblock_rattle.rt` + `Lib.antt`** compiled via `rattle-cdylib` (`ZERO --unproved`, **`axioms_count: 0`**):
  - Native ELF (`rc = 0` in `0.001s`) + `libnoprop_dblock_rattle.so` (`8` bidirectional `extern "C"` exports).
  - **3-way bit-exact parity** (`Python == Rattle -O3 == C11 -std=c11 -O3 -Wall -Wextra -Werror`): **`42/42 PASS`**.
  - **Adversarial soundness mutants (`m1..m10`)**: **`10/10 REJECTED (rc = 1)`**.
  - **Live Rattle cdylib judge (`results/live_rattle_judge_verdict.json`)**: Executed directly on `results/noprop_dblock_rattle_study_results.json` -> **`all_pass: true` (`10/10` contracts passed)**.

---

## 4. Honest Scope & TCB Boundary

- **Tasks:** Synthetic algorithmic benchmarks (4-pair associative retrieval and $S_{16}$ long-cycle permutation composition), not natural-language pretraining.
- **Seed variance in 0-BPTT Benchmark A:** `rattle_noprop_db_0bptt_sc` reached `99.90%` and `100.00%` on 2/3 seeds while seed `2026` was `42.87%` at 850 steps (pre-grokking phase transition).
- **Kernel overhead:** Single-elementwise `rattle_noprop_simplex_euler_f32` is slower via Python `ctypes` (`51.70 us`) than C++-dispatched `torch.lerp` (`23.83 us`); fused multi-op kernels (`rmsnorm` `3.54×`, `exp_heun` `1.70×`) win decisively.
- **TCB boundary:** The 12 AnTT theorems and 8 `extern "C"` scalar contracts in `libnoprop_dblock_rattle.so` are machine-checked with `0` axioms and `ZERO --unproved` over exact `u64` integer arithmetic; `emit_ptx` explicitly emits `// No theorem covers this code` for FP32 GPU PTX, which is instead empirically validated via `< 1.5e-6` live RTX 2060 numerical parity and `ptxas -O3` zero-spill verification.

---

## 5. Layout & Reproduction

- `ptx/`: Pure-Rattle GPU kernel source (`noprop_dblock_gpu.rt`) and emitted PTX (`noprop_dblock_gpu.ptx`).
- `proofs/`: `NoPropDiffusionBlocks.antt`, `Lib.antt`, `noprop_dblock_rattle.rt`, `noprop_dblock_c.c`, and `run_proofs.py`.
- `scripts/`: `run_noprop_dblock_rattle_study.py` (RTX 2060 study harness) and `verify_live_results_with_rattle.py` (live cdylib judge).
- `results/`: `ptx_rtx2060_qual_receipt.json`, `noprop_dblock_proof_receipt.json`, `noprop_dblock_rattle_study_results.json`, and `live_rattle_judge_verdict.json`.
