# AGILLM-3 700M Recurrent-Depth Loop Uncollapse — Formal AnTT Proof, Certified ARM64 Policy Gate, 5-Kernel Native SM 8.7 CUBIN & Unified Zero-Restart Hotloading

Formally verified Rattle (AnTT + certified AArch64 ELF) + 5-kernel zero-spill native SM 8.7 (Jetson AGX Orin) CUDA + production training & live hotloading package solving a 3,800-step recurrent-depth collapse (`gammas = tanh(gamma_logit[:5])` pinned at `0.06` across all 5 loop slots) on AGILLM-3 700M looped pretraining.

## Root Cause (Hardware-Verified)

Reproducible scripts [`diagnose_loop_collapse_lean.py`](diagnose_loop_collapse_lean.py) and [`verify_hinge_bug.py`](verify_hinge_bug.py) proved directly on Jetson AGX Orin weights (`backup_step13200.pt`) that the legacy per-token monotonic hinge `ReLU(nll_k(i) - nll_ref(i) + margin)` induces **token-level selection bias**:
- It concentrates `+110%` extra weight exclusively on noisy tokens where `nll_k(i) > nll_ref(i)` — precisely the subset where `d(nll)/d(gamma) > 0`.
- That selection bias flips the true negative gradient `dL/d(gamma_logit[0..4])` and `dL/d(mix_logit[0..4])` to strongly positive, driving every loop gate into the lower `0.06` clamp floor and trapping positive Adam momentum (`m > 0`) against the boundary.

## Package Components

1. **Zero-Axiom Universal Formal Proof (`LoopUncollapsePolicy.antt`, `check_loop_uncollapse_proof.py`, `proof_receipt.json`)**
   - Checked with native ARM64 AnTT (`antt check --no-cache`, zero warnings, zero axioms, zero holes).
   - **44 admitted declarations, 0 axioms, 0 holes, 8/8 negative control mutants rejected** (`LoopUncollapsePolicy.antt` SHA-256 `8cd01b58fd797966ef39a7a19b0653ef09b3103da98ec9f818c3e97ae989661e`).
   - Proves universally over `ℕ` and `Bool`:
     - Forbidden per-token hinge (`mode = 1`) is never admitted (`validMonoMode mode ≡ true → eqb mode 1 ≡ false`).
     - Projected-Adam gate clamp (`uncollapseClampGate`) is universally bounded in `[gMin, gMax]`, strictly in `(0, 1000)` milli-units, and NaN-sanitized to `gMin`.
     - Projected-Adam boundary momentum sign guard (`projectedMomentumSign`) clears outward-pushing momentum on `[gMin, gMax]` while preserving inward escape momentum and preserving all interior momentum signs.
     - Sequence-mean monotonic weight kernel (`seqMonoWeight`) is universally exact `0` on invalid masks, bounded in `[1000, 1000 + lamScaled]` when valid, and exact `1000` (zero hinge penalty) whenever sequence-mean loss already improves by `>= margin`.
     - Safe trunk LR cap (`0 < lr <= 90` in `1e-6` units), scalar gate LR cap (`<= 40` in `1e-4` units), schedule core-pass budget (`<= 26`), and clean SmartMix v2/v3 admission (rejecting email-boilerplate v1).

2. **Rattle-Certified AArch64 Policy Gate ELF (`loop_uncollapse_lr_hotload_gate.rt`, `cert_gate_receipt.json`)**
   - Compiled and formally proved end-to-end into a standalone static AArch64 Linux ELF (`aarch64-linux-static-4k-v3`, `ensures { result ≡ 42 }`) via `rattle-cert build` & `rattle-cert check`, natively executed on Jetson Orin ARM64 (`exit_code = 42`), with **3/3 negative `.rt` mutants rejected** (`wrong_postcondition_43`, `broken_gamma_band_65_6`, `broken_kv_budget_7x12`).
   - Certifies gamma uncollapse band (`6 < 65 < 100`), recurrent KV layer budget (`6 * 12 = 72 < 73`), LR bounds (`12 < 70`), and asymmetric up/down slew brake (`5 < 15`).
   - Digests (`cert_gate_receipt.json`, `axioms: []`, 14 AnTT theorems incl. `RattleArmProof.Linux.IsCompiledFrom`, `Proof.safe_mir`, `Proof.every_fair_run`): `loop_uncollapse_lr_hotload_gate.rt` SHA-256 `23d542f4149f8891e3d45bff3cab813795a564dcbacea70e14ee5e0b64b95e53`, static ELF `cert_uncollapse_lrgov_gate/program` (4,092 B) SHA-256 `b203bd237b8c69552b6b402f54109004c6ce921312c28fadde899fa0583a3491`, `Proof.antt` (120,810 B) SHA-256 `56aaa51130b052f74a941f1453251532b5b4262f263977d0d9cda75eccb5fbfc`.

3. **5-Kernel Zero-Spill Native SM 8.7 CUDA Module (`rattle_uncollapse_sm87.ptx`, `rattle_uncollapse_driver.py`, `test_sm87_uncollapse.py`, `sm87_parity_receipt.json`)**
   - Assembled with `ptxas -O3 -arch=sm_87 -v` (**0 bytes stack, 0 spill stores, 0 spill loads** across all 5 kernels; PTX SHA-256 `f7ab204019926dbcfed2454657ee2e092a9f36b5cf998afe6f79bfde3971a6bd`, CUBIN SHA-256 `d6255e839c6a7571a5b13f4748f7f0a6ecce489a459f5b35a71ccfcde41cf488`):
     1. `projected_clamp_loop_gates_master_bf16` (13 regs, 0 barriers): NaN-safe FP32-master + BF16 mirror clamp & projected Adam `m` boundary clear.
     2. `seq_mono_weights_f32` (16 regs, 1 barrier, 1,028 B smem): fused block-reduced sequence-mean monotonic hinge token weights (`0` selection bias).
     3. `projected_clamp_loop_gates_f32` (10 regs, 0 barriers): native FP32 loop-gate clamp & projected Adam `m` boundary clear (eliminates PyTorch fallback for AGILLM-3's native FP32 `gamma_logit`).
     4. `fused_grad_scale_cos_bf16_f32` (18 regs, 1 barrier, 128 B smem): single-pass `g *= inv_s` + exact `(dot(g,m), ||g||^2, ||m||^2, nonfinite)` over BF16 gradients & FP32 momentum.
     5. `fused_grad_scale_cos_f32` (17 regs, 1 barrier, 128 B smem): single-pass `g *= inv_s` + exact `(dot(g,m), ||g||^2, ||m||^2, nonfinite)` over FP32 gradients & FP32 momentum.
   - Live Jetson AGX Orin GPU parity & speedup receipt (`sm87_parity_receipt.json`, **825 launches across all 5 kernels**):
     - **0.0 max error** on `projected_clamp_bf16` (`master`/`bf16`/`mom`), `projected_clamp_f32` (`param`/`mom`), `seq_mono_weights_f32`, `fused_grad_scale`, and `fused_cos`; **`1.642e-6`** on total L2 `grad_norm`; `nan_inf_detection_ok = true`.
     - **34.64x faster** than 3-pass PyTorch (`mul_` + `dot` + `clip_grad_norm_`): **`245.87 ms` → `7.10 ms`** on Orin SM 8.7 (saving ~700 kernel launches and ~2.27 GB DRAM traffic per 32K step, and skipping the clip pass whenever `gn <= grad_clip`).

4. **Unified Zero-Restart Hotloading (`rattle_hotload_ctl.py`)**
   - Anti-self-lock (Owner Policy 2026-12-29): never locks out operator/agent recovery (monotone revision OR explicit `--force` override; malformed/out-of-range payloads are rejected, logged, and unlinked without interrupting training).
   - Supports all three live Jetson control channels from one CLI (`status`, `history`, `set`, `reset`, `--wait`):
     - `control/lr_hotload.json` (15 Forever-LR Governor fields on `SF46.3` — live-verified zero-restart at step `13,844`, `revision: 2`, `lr_trunk_max -> 7.0e-5`).
     - `control/rattle_hotload.json` (5 extended Rattle trainer fields on `SF46.3`: `gate_lr`, `lambda_seq_mono`, `mono_margin`, `schedule`, `grad_clip`).
     - `control/request.json` (`--policy-lr-scale 0.25..1.0`, `--policy-log-every` via `GuardedControl` — compatible with both `SF46.3` and `v5.0 Dory2-ELR`).

5. **Uncollapsed Loop Objective, 3-Group ABI Optimizer Split/Merge, Clean SmartMix-v3 & Production Trainers (`loop_uncollapse.py`, `smartmix_v3_stream.py`, `train_v46_uncollapsed.py`, `train_v462_uncollapsed_sm87.py`, `train_v463_sm87_uncollapsed_lrgov.py`, `ab_loop_uncollapse.py`, `ab_v463_lrgov.py`, `ab_uncollapse_results.json`)**
   - Exact 3-group checkpoint ABI & 352-tensor `best_merged_hf` safetensors compatibility preserved across all trainers.
   - `train_v463_sm87_uncollapsed_lrgov.py` (`SF46.3-FOREVER-LRGOV`) integrates AGILLM-3 700M's own 12-layer recurrent core (`blocks[8..19]` + `loop_retrofit`, `K_gov=4`, `sdpa_calls=0`) as online forever-training LR governor, 5-kernel SM 8.7 CUBIN single-pass grad-scale/Baydin-cos/norm/nonfinite fusion + native FP32 loop-gate clamp, startup certified ARM64 ELF gate verification, and unified step-boundary hotloading.

## Verified Hardware Results (Jetson AGX Orin, SM 8.7, 2026-12-31)

### Matched 48-Stream-Step (393,216 tok) GPU A/B from `backup_step13200.pt` (`ab_uncollapse_results.json`)

| Arm | `combK4` (Δ) | `combK6` (Δ) | `fwK4` | `fmK4` | `dory` | `chat` (`ppl`) | `arith` | `K1..K6` mono | `gammas` | SM87 launches |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|---:|
| Baseline (`step 13200`) | `4.1435` | `4.1426` | `4.6744` | `3.6126` | `2.8376` | `3.2544` (25.90) | `0.2169` | T / T | `[0.06]*5` | 0 |
| `arm3_bigbatch32k` (legacy `v4.6`) | `4.1357` (`-0.0078`) | — | — | — | `2.8227` | `3.2396` (25.52) | — | — | `[0.0604, 0.06..]` | 0 |
| `arm_u2_32k_seqmono` (`SF46.1`) | `4.1347` (`-0.0088`) | `4.1341` (`-0.0085`) | `4.6652` | **`3.6042`** | **`2.8204`** | `3.2385` (25.50) | **`0.2169`** | **T / T** | `[0.0809, 0.0642, 0.0659, 0.06, 0.06]` | 0 |
| `arm_u3_32k_purece` | `4.1350` (`-0.0085`) | `4.1347` (`-0.0079`) | `4.6654` | `3.6047` | `2.8223` | `3.2380` (25.48) | `0.2171` | **T / T** | `[0.0776, 0.0627, 0.0642, 0.06, 0.06]` | 0 |
| `arm_u4_32k_deep_purece` | `4.1361` (`-0.0074`) | `4.1355` (`-0.0071`) | `4.6663` | `3.6059` | `2.8239` | `3.2413` (25.57) | `0.2169` | **T / T** | `[0.0754, 0.0645, 0.0662, 0.0601, 0.06]` | 0 |
| `arm_u5_32k_sm87_v3chat` (`SF46.2`) | `4.1346` (`-0.0089`) | `4.1341` (`-0.0085`) | `4.6644` | `3.6049` | `2.8419` | `3.1724` (23.86) | `0.2439` | **T / T** | `[0.0823, 0.0641, 0.0659, 0.06, 0.06]` | `120` uc |
| `arm_u6_32k_sm87_v3chat_fast2k6` | `4.1349` (`-0.0086`) | `4.1347` (`-0.0079`) | `4.6641` | `3.6058` | `2.8449` | `3.1714` (23.84) | `0.2430` | T / F | `[0.0801, 0.0657, 0.0679, 0.0601, 0.06]` | `120` uc |
| **`arm_u7_32k_sm87_v3chat_lrgov` (`SF46.3`)** | **`4.1343` (`-0.0092`)** | **`4.1340` (`-0.0086`)** | **`4.6637`** | `3.6049` | `2.8408` | **`3.1683` (23.77)** | `0.2422` | **T / T** | **`[0.0863, 0.0658, 0.0691, 0.06, 0.0607]`** | **`120` uc + `3,816` gov** |

### Live Production Progression (Jetson AGX Orin + 3-Node Mesh)

- **`SF46.1-UNCOLLAPSE`**: Step `13,500` `combK4 = 4.1149` → Step `13,600` `combK4 = 4.1099` (`chat_ppl = 24.787`, `dory = 2.7955`).
- **`SF46.2-SM87-UNCOLLAPSE`**: Step `13,700` `combK4 = 4.1044` (`chat_ppl = 23.306`) → Step `13,800` `combK4 = 4.0958` (`chat_ppl = 21.795`).
- **`SF46.3-FOREVER-LRGOV`**:
  - Live zero-restart LR hotload verified at step `13,844` (`revision: 2`, `lr_trunk_max -> 7.0e-5`, zero restart, zero dropped steps).
  - Step `13,900` NEW ALL-TIME BEST (`sha256: 6439b3a3f9d4...`): **`combK4 = 4.0876`** (`-0.0559` vs step 13,200), **`chat_ppl = 21.132`** (`-4.77 ppl`), `arith_ppl = 1.256`, `dory = 2.7956`, strict monotonic `FineWeb K1=4.6276 -> K2=4.6255 -> K4=4.6249 -> K6=4.6247`, `gammas = [0.1496, 0.0620, 0.0624, 0.06, 0.06]` (climbing to `0.1532` by step `13,908`), `1,412–1,421 tok/s`, `sdpa_calls = 0`, 3-node TLSv1.3 mesh (`msi` + `vast`, `merges = 13`).

## Offline Verification

```bash
python3 check_release.py
python3 test_loop_uncollapse.py
```

On Jetson AGX Orin (with AnTT and CUDA 13.x installed):
```bash
python3 check_loop_uncollapse_proof.py
ptxas -O3 -arch=sm_87 -v rattle_uncollapse_sm87.ptx -o rattle_uncollapse_sm87.cubin
/mnt/jetson-ssd/venv-dory-distill/bin/python test_sm87_uncollapse.py
python3 rattle_hotload_ctl.py status
```
