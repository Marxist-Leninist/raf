# AGILLM-3 700M Integrated Recurrent-Looped Forever-Training LR Governor & Live LR Hotloading

Formally verified Rattle + AnTT + SM 8.7 (Jetson AGX Orin) package for forever-training LR governance, anti-self-lock live step-boundary LR hotloading, and unpinned recurrent-depth loop training.

## Components

1. **Zero-Axiom Formal Proof (`ForeverLRGovernor.antt`)**
   - Checked with native ARM64 AnTT (`/home/a/SSD/Builds/rattle-antt/release/antt check --no-cache`)
   - **36 admitted declarations, 0 axioms, 0 holes, 10/10 negative control mutants rejected** (`check_forever_lr_proof.py`).
   - Proves universally over `ℕ` and `Bool`:
     - Forever-training non-collapse floor (`lrMin <= governLrStep`) and safety cap (`governLrStep <= lrMax`)
     - Per-step upward/downward slew-rate bounds (`<= prevLr + maxRise`, `>= prevLr - maxDrop`) preventing abrupt LR blowups
     - Loss-spike brake (`lossSpike = true => governLrStep <= prevLr`) and NaN sanitization to safe backoff
     - Step-boundary hotload admission (`micro == 0`, strictly monotone revision, envelope bounds) + **anti-self-lock liveness** (manual override and governor re-enable are always admissible at `micro == 0`)
     - Recurrent governor depth bounds (`2 <= kGov <= 6`, `kGov * 12 <= 72` KV slots) and unpinned loop-gate stability (`0 < g < 1000`).

2. **Native SM 8.7 CUDA Kernels (`forever_lr_gov_sm87.ptx` -> `forever_lr_gov.sm87.cubin`)**
   - Assembled with `ptxas -O3 -arch=sm_87 -v` (0 register spills):
     - `governor_lr_clamp_slew_f32`: IEEE-754 NaN-sanitizing, slew-bounded, spike-braking LR clamp
     - `per_slot_gamma_clamp_master_bf16`: per-slot NaN-safe FP32-master + BF16 loop-gate clamp
     - `grad_mom_cos_accum_bf16_f32`: single-pass zero-alloc warp-reduced hypergradient cosine `cos(g_t, m_{t-1})` accumulator

3. **Rattle-Certified ARM64 Policy Gate (`forever_lr_hotload_gate.rt`)**
   - Compiled with `rattle-cert` into a zero-axiom certified ARM64 ELF executable (`exit_code = 42`).

4. **Integrated 700M Recurrent-Looped LR Governor & Anti-Self-Lock Hotloading (`forever_lr_governor.py`, `lr_hotload_ctl.py`, `train_v47_forever_lr_gov.py`)**
   - Runs `K_gov = 4` recurrent passes through **AGILLM-3 700M's own 12-layer recurrent core (`blocks[8..19]`) + `loop_retrofit`** over a 16-step sliding telemetry window (0.2% token overhead, ~2.5 ms/step).
   - Online self-supervised Baydin hypergradient + held-out progress + loop-depth meta-learner (`~165K` adapter params stored cleanly outside the 324-tensor safetensors serving schema).
   - Zero-restart step-boundary hotloading of `mode` (`governor | manual | hybrid | wsd`), `lr_trunk`, `lr_loop`, `lr_scale`, envelopes, slew rates, `gamma_min/max`, `grad_accum_mult` (`1/2/4` -> 8K/16K/32K tokens/step), and `bridge_min_cos`.

5. **Composition with Loop-Uncollapse & Clean Data (`train_v47_forever_lr_gov.py`)**
   - Defaults to pure multi-depth CE (`lambda_mono = 0.0, lambda_raw = 0.0`) with zero-shock stale positive `gamma_logit` EMA momentum clearing (`m[:5].clamp_(max=0.0)`), fixing the per-token ReLU monotonic hinge selection bias that pinned `gammas[0..4]` at 0.06.
   - Auto-loads clean de-contaminated `smart_mix_v2.u32` (6,757 everyday dialogues, 0 email boilerplate) cycled across slots `[3, 7, 11, 15]` while preserving 3-node bridge anchor rows `{0, 1}`.

## Verified Hardware Receipts (Jetson AGX Orin, SM 8.7, 2026-12-31)

- **AnTT Formal Proof (`ForeverLRGovernor.antt`)**: SHA-256 `a993b63baed415521c64fa088ecf8b6ebf1609688482f3545db573424da7c44d` — **36 admitted declarations, 0 axioms, 0 holes, 10/10 negative mutants rejected**.
- **Native SM 8.7 CUBIN (`forever_lr_gov.sm87.cubin`)**: SHA-256 `e250ee7e03af282b9c1e1e9c3ec176afd2bb264a29f9a0c87cd3e8a8ea70cffa` — assembled via `ptxas -O3 -arch=sm_87 -v`:
  - `governor_lr_clamp_slew_f32`: 19 regs, 0 stack, 0 spill stores/loads
  - `per_slot_gamma_clamp_master_bf16`: 14 regs, 0 stack, 0 spill stores/loads
  - `grad_mom_cos_accum_bf16_f32`: 16 regs, 0 stack, 0 spill stores/loads (`cos_parity_err = 3.37e-10` vs FP32 reference)
- **End-to-End Real 700M Core Verification (`verify_700m_core_governor_e2e.py`)**:
  - Loaded real AGILLM-3 700M BF16 weights (`best_merged_hf`, 1.09 GiB peak VRAM, 0 base-tensor mutations), `172,323` governor adapter params, `K_gov = 4` recurrent passes through 700M's own 12-layer core (`7,776` Rattle v4 FlashAttn-2 launches + `48` `forever_lr_gov.sm87.cubin` launches).
  - Median step latency: **81.37 ms** while co-resident with live training (**0.43%** of an 18.8s 32K BigBatch step).
  - Closed-loop 48-step 4-regime checks: plateau climb `3.06e-5 -> 4.38e-5`, CLI hotload `lr_hotload_ctl.py` to manual `4.80e-5` & anti-self-lock return to `governor`, WSD-blowup damping down to `1.38e-5`, acute loss-spike hardware brake `1.38e-5 -> 1.20e-5`, and recovery.
- **Honest Scope Note**: Full multi-step weight-update A/B (`ab_forever_lr_gov.py`) and live trainer cutover (`train_v47_forever_lr_gov.py`) are staged and ready on Jetson, not yet switched onto production while `train_v46_bigbatch32k.py` is actively training.

