# Binary Transformer & Binary Looped Dory 4B 2.0 Math (`binary_dory_math`)

Zero-axiom AnTT formalization, hardware-lowered Rattle PTX compiler builtins, and
pure-Rattle SM 7.5 (`sm_75.ptx`, 6 kernels) and SM 8.7 (`sm_87.ptx`, 7 kernels
including packed `bf16x2`) GPU kernels for **1-bit Binary Transformers** and
**Binary Looped Dory 4B 2.0-style Transformers** (`14-Prelude + 24×K-Core + 14-Coda`).

## 1. Zero-Axiom Formal Proof (`ptx-model/antt/src/BinaryDoryMath.antt`)

89/89 declarations admitted by `antt check --no-cache` (0 rejected, 0 holes, 0 axioms,
0 warnings), verified against 20/20 adversarial negative mutants (`check_proof.py`) across
8 theorem families:

1. **Binary Weight Geometry & L1 Scale Optimality**: bipolar sign involution, exact
   Pythagorean quantization residual identity, and optimal row scale $\alpha^* = \|w\|_1 / d$.
2. **`ReLU²` & Straight-Through Estimator (STE) Clipping**: non-negativity, convexity,
   and bounded STE gradient support.
3. **4-Bit SYMLOG4 Stochastic Latent Ranks**: exact discrete alphabet closure (`0..=15`),
   1-step Lipschitz bound, and exact zero-crossing sign-flip characterization (`7 <-> 8`).
4. **Soft-SNR + Sign-Flip Hysteresis & Adafactor Variance Floor**: streak monotonicity,
   zero-noise silence, and update-step ceiling under bounded variance floor.
5. **Coherent 1-Bit Looped Quantization Compounding vs Contractive ELR Uniform Bound**:
   proves why unstabilized 1-bit looped models (`Q1_0`, $\rho \ge 1$) compound quantization
   error strictly every loop, while contractive Dory 2.0 ELR ($\rho < 1$) stays uniformly
   bounded for **all** loop counts $K \in \mathbb{N}$.
6. **Elastic Prelude Anchor Convex Lyapunov Envelope**: proves convex hull containment
   across arbitrary core recurrence depth.
7. **Binary Gated DeltaProduct (GDP) Householder Contraction & $1/K$ Flip Conservation**:
   proves $\|I - \beta k k^\top\|_2 \le 1 \iff \beta \in [0, 2]$, uniform state bound for
   all $T \in \mathbb{N}$, and $1/K$ shared-core flip budget conservation.
8. **1× Last-Loop KV Cache Invariance & Rank-1 Zero-Mask LCTX**: proves constant $1\times$
   KV cache footprint independent of $K$ (Dory 2.0 Sec. 5.3) and zero leakage on masked tokens.

## 2. Rattle PTX Builtins Added (`rattle/compiler/backend/ptx/src/builtins.rt`)

- `rattle_gpu_bipolar_sign_f32(x: f32) -> f32` (`sm_70+`: `setp.ge.f32` + `selp.f32`)
- `rattle_gpu_relu2_f32(x: f32) -> f32` (`sm_70+`: NaN-sanitizing `max.f32` + `mul.rn.f32`)
- `rattle_gpu_ste_clip_f32(grad, x, bound: f32) -> f32` (`sm_70+`: `abs.f32` + `setp.le.f32` + `selp.f32`)
- `rattle_gpu_symlog4_step_u32(rank, dir_up, move_ok: u32) -> u32` (`sm_70+`: branchless saturating `0..=15`)
- `rattle_gpu_binary_dory_elr_f32(h_in, h_prev, h_core, z_alpha, gamma, a_min, a_max: f32) -> f32` (`sm_75+`, refused on `sm_70`)

## 3. Verified SM 7.5 GPU Silicon Qualification (`silicon_sm75_receipt.json`)

Assembled on `NVIDIA GeForce GTX 1660 SUPER` with CUDA 12.8 `ptxas -O3 -arch=sm_75 -v`:
- **0 bytes stack frame, 0 spill stores, 0 spill loads** across all 6 kernels (`13–18` regs).
- **2.19× to 14.30× kernel speedups** vs PyTorch eager FP32 with `0.0` to `9.5e-7` max abs error (`0/262,144` integer mismatches).
- **Coherent 1-bit loop drift (`K=1..16`)**: Naive unstabilized `Q1_0` blows up from `2.44 -> 69.69` L2 error (`cos = 0.594`), while Rattle `binary_dory_elr_anchor_f32` holds `1.45` L2 error (**48.2× lower**, `cos = 0.949`).
- **Converged 2-seed 4-hop pointer-chasing GPU ablation**: Rattle-Stabilized Binary Looped Dory cuts `K=1` NLL from `4.1269 -> 1.3555` (`+18.3 pp` acc) and reaches `K=4` NLL `0.0696` (`97.92%` acc), outperforming both Naive Looped (`0.0968`) and Non-Looped Binary (`0.0722`).

## 4. Verification Commands

```bash
python3 check_proof.py --antt /path/to/antt
python3 test_driver.py
python3 check_release.py
```
