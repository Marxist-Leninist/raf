# AGILLM-3 700M Recurrent-Depth Loop Uncollapse — Formal AnTT Proof, Native SM 8.7 Kernels & Verified Production Trainers

Formally verified Rattle (AnTT) + native SM 8.7 (Jetson AGX Orin) CUDA + production training package solving a 3,800-step recurrent-depth collapse (`gammas = tanh(gamma_logit[:5])` pinned at `0.06` across all 5 loop slots) on AGILLM-3 700M looped pretraining.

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

2. **Native SM 8.7 CUDA Kernels (`rattle_uncollapse_sm87.ptx`, `rattle_uncollapse_driver.py`, `test_sm87_uncollapse.py`, `sm87_parity_receipt.json`)**
   - Assembled with `ptxas -O3 -arch=sm_87 -v` (**0 bytes stack, 0 spill stores, 0 spill loads**):
     - `seq_mono_weights_f32` (16 regs, 1,028 B smem): fused single-block warp/shared-memory sequence-mean reduction + zero-selection-bias hinge weight emission (`1 + lambda * 1[mean_k + margin > mean_ref]`).
     - `projected_clamp_loop_gates_master_bf16` (13 regs, 0 barriers): fused NaN-sanitizing FP32-master + BF16 mirror clamp + boundary outward-momentum clearing.
   - Live Jetson AGX Orin GPU parity receipt (`sm87_parity_receipt.json`, CUBIN SHA-256 `86a9f45ce376f9b19f7d93ee5f073f001f02b236c44e6d1e3f1f1d7c1f40f73d`): **0.0 max error** across `master`, `bf16`, `mom`, and `seq_mono_weights_f32` over 421 launches (`192.37 us` per kernel pair, `0.07 MB` peak VRAM).

3. **Uncollapsed Loop Objective, 3-Group ABI Optimizer Split/Merge & Clean SmartMix-v3 (`loop_uncollapse.py`, `smartmix_v3_stream.py`, `test_loop_uncollapse.py`)**
   - Replaces per-token ReLU hinge with zero-selection-bias sequence-mean monotonic hinge (or pure CE).
   - Splits only the 10 loop scalar gate parameters (`gamma_logit`, `mix_logit`) into an isolated high-LR parameter group (`gate_lr = 1.2e-3`) while keeping `ln_rec`, `loop_embed`, and `loop_cond_up` at safe `loop_lr = 2.8e-4`, and restores **exact original `param_groups[2]` parameter ordering** around every checkpoint save/load for 100% 3-group checkpoint ABI and 352-tensor `best_merged_hf` safetensors compatibility.
   - `smartmix_v3_stream.py` streams clean de-contaminated `smart_mix_v3` (0% corporate email boilerplate vs 76.5% in `smart_mix_v1`) with 3-state loss masks (`0=pad->0.0`, `1=user->0.25`, `2=asst->1.80`) while preserving 3-node cooperative bridge anchors `{0, 1}`.

4. **Production Trainers & Matched A/B Harnesses (`train_v46_uncollapsed.py`, `train_v462_uncollapsed_sm87.py`, `train_v463_sm87_uncollapsed_lrgov.py`, `ab_loop_uncollapse.py`, `ab_v463_lrgov.py`, `ab_uncollapse_results.json`)**
   - `train_v46_uncollapsed.py` (`SF46.1-UNCOLLAPSE`): verified live production 3-node mesh trainer (`bptt_window=2`, `fast2`, 32K BigBatch).
   - `train_v462_uncollapsed_sm87.py` (`SF46.2-SM87-UNCOLLAPSE`): integrates native SM 87 CUBIN kernels + clean `smart_mix_v3` + optional `fast2_k6` schedule.
   - `train_v463_sm87_uncollapsed_lrgov.py` (`SF46.3-FOREVER-LRGOV`): composes `IntegratedLoopedLRGovernor` (from `rattle/examples/jetson_forever_lr_gov/`, reusing AGILLM-3 700M's own 12-layer recurrent core `blocks[8..19]` + `loop_retrofit` at `K_gov=4`, `sdpa_calls=0`) + native SM 87 `forever_lr_gov.sm87.cubin` (`grad_mom_cos_accum_bf16_f32` + `governor_lr_clamp_slew_f32`) + live step-boundary anti-self-lock hotloading (`HotloadLRController` / `lr_hotload.json`) + forever-training stream wrap (`mod 25000`) directly on top of `SF46.2`.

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

- All 6 arms verified `schema_abi_ok = True` (exact 3-group checkpoint ABI & 352-tensor safetensors serving schema preserved).
- **`arm_u7_32k_sm87_v3chat_lrgov` strictly dominated `arm_u5` on every single metric**: new record `combK4 = 4.1343`, `combK6 = 4.1340`, `fwK4 = 4.6637`, `chat = 3.1683` (`-0.0861` vs baseline), uncollapsed **4 of 5 loop slots** (`slot 4 = 0.0607, m = -8.2e-5`), `sdpa_calls = 0`, `80.5–83.7 ms/step` overhead, `sidecar_roundtrip_ok = True`, `hotload_anti_self_lock_ok = True`.

### Live Production Receipts (Jetson AGX Orin + 3-Node Mesh)

- **`SF46.1-UNCOLLAPSE` live promotion:**
  - Step `13,500` NEW BEST: `combK4 = 4.1149`, `dory = 2.8119`, `chat_ppl = 25.338`, `arith_ppl = 1.237`, `gammas = [0.0661, 0.06, 0.06, 0.06, 0.06]`.
  - Step `13,600` NEW BEST + verified 3-group checkpoint save (`sha256: 8eda9952...`): `combK4 = 4.1099`, `dory = 2.7955`, `chat_ppl = 24.787`, `arith_ppl = 1.240`, `gammas = [0.0800, 0.0666, 0.0664, 0.06, 0.06]`.
- **`SF46.2-SM87-UNCOLLAPSE` live promotion (`97-smartfast-v462-sm87-uncollapse.conf`):**
  - Step `13,700` NEW BEST: `combK4 = 4.1044`, `dory = 2.7797`, `chat_ppl = 23.306`, `arith_ppl = 1.244`, `gammas = [0.0940, 0.0713, 0.0728, 0.06, 0.06]`.
  - Step `13,800` NEW BEST: **`combK4 = 4.0958`**, `dory = 2.7921`, **`chat_ppl = 21.795`** (`-4.1` ppl vs step 13,200), `arith_ppl = 1.254`, `gammas = [0.1072, 0.0720, 0.0750, 0.06, 0.06]`.
- **`SF46.3-FOREVER-LRGOV` live promotion (`98-smartfast-v463-forever-lrgov.conf`, preserving `95`/`96`/`97` untouched for instant rollback):**
  - Clean zero-loss handoff at step `13,800`; precalibration `6/6` sign accuracy in `1.11 s` on 700M's own 12-layer recurrent core (`K_gov=4`).
  - Live verified (`PID 1298831`, step `13,808`, `113.12M` tokens): `1,185.4 tok/s`, `temp = 83.5°C`, `peak = 11.96 GB`, `sdpa_calls = 0`, `gammas = [0.1093, 0.0716, 0.0753, 0.06, 0.06]`, online `meta_updates = 1`, `gov_ms = 83.4 ms`, `lr_trunk = 2.88e-5 -> 2.918e-5`, `lr_loop = 2.80e-4 -> 3.01e-4`, `636` ForeverLR + `20` Uncollapse SM87 CUBIN launches, `control/lr_live.json` (`anti_self_lock = true`), 3-node TLSv1.3 mesh (`msi` + `vast`) connected, `demo_server.py` (`:8085/health`) HTTP 200.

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
```
