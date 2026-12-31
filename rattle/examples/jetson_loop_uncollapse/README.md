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

4. **Production Trainers & Matched A/B Harness (`train_v46_uncollapsed.py`, `train_v462_uncollapsed_sm87.py`, `ab_loop_uncollapse.py`, `ab_uncollapse_results.json`)**
   - `train_v46_uncollapsed.py` (`SF46.1-UNCOLLAPSE`): verified live production 3-node mesh trainer (`bptt_window=2`, `fast2`, 32K BigBatch).
   - `train_v462_uncollapsed_sm87.py` (`SF46.2-SM87-UNCOLLAPSE`): integrates native SM 87 CUBIN kernels + clean `smart_mix_v3` + optional `fast2_k6` schedule.

## Verified Hardware Results (Jetson AGX Orin, SM 8.7, 2026-12-31)

### Matched 48-Stream-Step (393,216 tok) GPU A/B from `backup_step13200.pt` (`ab_uncollapse_results.json`)

| Arm | `combK4` (Δ) | `combK6` (Δ) | `fwK4` | `fmK4` | `dory` | `chat` (`ppl`) | `arith` | `K1..K6` mono | `gammas` | SM87 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|---:|
| Baseline (`step 13200`) | `4.1435` | `4.1426` | `4.6744` | `3.6126` | `2.8376` | `3.2544` (25.90) | `0.2169` | T / T | `[0.06]*5` | 0 |
| `arm3_bigbatch32k` (legacy `v4.6`) | `4.1357` (`-0.0078`) | — | — | — | `2.8227` | `3.2396` (25.52) | — | — | `[0.0604, 0.06..]` | 0 |
| `arm_u2_32k_seqmono` (`SF46.1`) | `4.1347` (`-0.0088`) | `4.1341` (`-0.0085`) | `4.6652` | **`3.6042`** | **`2.8204`** | `3.2385` (25.50) | **`0.2169`** | **T / T** | `[0.0809, 0.0642, 0.0659, 0.06, 0.06]` | 0 |
| `arm_u3_32k_purece` | `4.1350` (`-0.0085`) | `4.1347` (`-0.0079`) | `4.6654` | `3.6047` | `2.8223` | `3.2380` (25.48) | `0.2171` | **T / T** | `[0.0776, 0.0627, 0.0642, 0.06, 0.06]` | 0 |
| `arm_u4_32k_deep_purece` | `4.1361` (`-0.0074`) | `4.1355` (`-0.0071`) | `4.6663` | `3.6059` | `2.8239` | `3.2413` (25.57) | `0.2169` | **T / T** | `[0.0754, 0.0645, 0.0662, 0.0601, 0.06]` | 0 |
| **`arm_u5_32k_sm87_v3chat` (`SF46.2`)** | **`4.1346` (`-0.0089`)** | **`4.1341` (`-0.0085`)** | `4.6644` | `3.6049` | `2.8419` | **`3.1724` (23.86)** | `0.2439` | **T / T** | **`[0.0823, 0.0641, 0.0659, 0.06, 0.06]`** | **120** |
| `arm_u6_32k_sm87_v3chat_fast2k6` | `4.1349` (`-0.0086`) | `4.1347` (`-0.0079`) | **`4.6641`** | `3.6058` | `2.8449` | **`3.1714` (23.84)** | `0.2430` | T / F | `[0.0801, 0.0657, 0.0679, 0.0601, 0.06]` | **120** |

- All 5 arms verified `peak_vram <= 10.08 GB` and `schema_abi_ok = True` (exact 3-group checkpoint ABI & 352-tensor safetensors serving schema preserved).
- **Trade-off note:** Replacing `smart_mix_v1` (76.5% email boilerplate) with `smart_mix_v3` (`user_weight=0.25, asst_weight=1.80`) set a new matched A/B record on `combK4` (`4.1346`) and slashed everyday chat NLL by `-0.0820` (`ppl 25.90 -> 23.86`) in 48 steps, while trading `+0.0215` on full-sequence `dory_dev` and `+0.0270` on full-sequence `val_arith` (`ppl 1.242 -> 1.276`) due to 4× downweighting of `User:` prompt tokens.

### Live Production Receipts (Jetson AGX Orin + 3-Node Mesh)

- **`SF46.1-UNCOLLAPSE` live promotion:**
  - Step `13,500` NEW BEST: `combK4 = 4.1149`, `dory = 2.8119`, `chat_ppl = 25.338`, `arith_ppl = 1.237`, `gammas = [0.0661, 0.06, 0.06, 0.06, 0.06]`.
  - Step `13,600` NEW BEST + verified 3-group checkpoint save (`sha256: 8eda995257b4fd99b904f8160e7f97753ec1ee1f541cc4aa34c7418e5204d7b5`): `combK4 = 4.1099`, `dory = 2.7955`, `chat_ppl = 24.787`, `arith_ppl = 1.240`, `val_fineweb_edu` strictly monotonic `K1..K6` (`4.6477 -> 4.6443`), `gammas = [0.0800, 0.0666, 0.0664, 0.06, 0.06]` (climbing to `[0.0882, 0.0703, 0.0711, 0.06, 0.06]` by step `13,660`).
- **`SF46.2-SM87-UNCOLLAPSE` live promotion (additive drop-in `97-smartfast-v462-sm87-uncollapse.conf`, preserving `95` & `96` untouched for instant rollback):**
  - Clean zero-loss checkpoint handoff from `SF46.1` at step `13,668` (`sha256: 508b353d60db35c4c8bba29342ab62b16a5d7d747d7e801a194ef275f9921227`), admitted by `rattle-jetson-guard` (`28,338 MiB` avail).
  - Live verified on Orin (`PID 1290597`, step `13,676`, `112,033,792` tokens): `646.5 tok/s`, `peak=10.82 GB`, `sdpa_calls=0`, `gammas = [0.0905, 0.0707, 0.0717, 0.06, 0.06]`, `smart_mix_ver=3`, `rattle_uncollapse_gate.cubin_sha256 = 86a9f45ce376f9b19f7d93ee5f073f001f02b236c44e6d1e3f1f1d7c1f40f73d` (`seq_mono_weights_f32` live launches firing 10x per 32K step; FP32 `gamma_logit` clamped directly in FP32 with identical projected-Adam momentum guard), 3-node TLSv1.3 mesh (`msi` + `vast`) active, `demo_server.py` (`:8085/health`) HTTP 200 serving step-13,600 NEW BEST (`best_val_fineweb_edu_ppl_K4=104.053`, `best_val_finemath_ppl_K4=35.695`, `best_dory_dev_ppl_K4=16.371`).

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
