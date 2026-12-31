# Rattle SM 8.7 Recurrent LoopGain Kernels & Zero-Axiom AnTT Proofs

Pure-Rattle GPU kernels (`src/lib.rt`), PTX compiler range-guard builtins (`rattle_gpu_{min,max,clamp}_f32`), zero-axiom AnTT formal proofs (`proof/src/Lib.antt`, also mounted as `PTXModel.LoopGainRecurrence`), and certified ARM64 scalar gate programs (`cert_gates/*.rt`) for recurrent looped-transformer training and serving on NVIDIA Jetson AGX Orin (`sm_87`).

## Problem Class Addressed

1. **Recurrent gate collapse (`gamma -> 0`) and NaN/Inf gate poisoning:**
   - Rattle PTX compiler builtin `rattle_gpu_clamp_f32(x, lo, hi)` lowers to `max.f32` followed by `min.f32`, which in PTX IEEE-754 `maxNum`/`minNum` semantics maps `NaN` and `-inf` directly to `lo` (`atanh(gamma_min)`) and `+inf` to `hi` (`atanh(gamma_max)`) while leaving healthy finite gates in `[lo, hi]` bit-identical (zero Step-0 discontinuity).
   - `clamp_loop_gates_f32`, `clamp_loop_gates_master_bf16`, and `gated_residual_clamped_bf16x2` enforce the gate floor directly in compiled SM 8.7 machine code (0 spills).
2. **Orphaned recurrent loop slots under single-pass objectives (`dblock_1pass`, `bptt_window=1`):**
   - `proof/src/Lib.antt` proves with zero axioms and zero holes that `fast2` (`odd=[1,1,2,4]`, `even=[1,2,2,6]`) + `bptt_window=2` + `micro_bs=4x4`:
     - preserves the exact `16` sequences = `8,192` tokens/step budget,
     - bounds live autograd passes to `<= 2` for all depths (zero activation checkpointing),
     - forms an exact disjoint partition covering all 5 recurrent loop slots (`K=2 -> {0}`, `K=4 -> {1,2}`, `K=6 -> {3,4}`),
     - whereas `bptt_window=1` permanently orphans slots `1` and `3`, and dropping `K=6` permanently orphans slots `3` and `4`.
3. **Monotonic LoopGain hinge & `ignore_index = -100` safety:**
   - `monotonic_hinge_weights_f32` computes per-token effective weights and masked hinge losses in one SM 8.7 pass, guaranteeing exact `0.0` output on `target == -100` (even for NaN logits) and strictly boosting degraded deep passes (`nll + margin > ref_nll`).
4. **Related serving & 3-tier router failover contracts:**
   - `effectiveKRef` proves `is_pretrain => k_ref_eff == 0` (preventing frozen-SAT instant 0-token EOS) while preserving `champion` `0 <= k_ref <= 5`.
   - `backendEligible` proves cold-staging backends (`staging=true, loaded=false`) are excluded whenever a warm healthy GPU exists.

## Verification Commands

```sh
# 1. Zero-axiom AnTT proof + 12 adversarial negative control mutants
python3 -B rattle/examples/jetson_loopgain/check_proof.py --antt /path/to/antt --lib antt/lib

# 2. PTX compiler + refusal tests (sm_80/sm_87/sm_90 positive, sm_70/sm_75 and bad_clamp refused)
RATTLE=/path/to/rattle rattle/tests/ptx/build_check.sh /tmp/ptx_work /path/to/emit_ptx

# 3. Physical Jetson AGX Orin (SM 8.7) assembly (0 spills) + silicon parity & NaN/ignore_index tests
python3 -B rattle/examples/jetson_loopgain/check_device.py \
  --ptx rattle/examples/jetson_loopgain/sm_87.ptx \
  --cubin /tmp/jetson_loopgain.sm87.cubin \
  --ptxas /usr/local/cuda/bin/ptxas
```
