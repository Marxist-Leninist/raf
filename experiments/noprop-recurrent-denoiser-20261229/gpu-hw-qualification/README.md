# GPU PTX Emitter Build & Hardware Qualification (`experiments/noprop-recurrent-denoiser-20261229`)

Completes the PTX emitter build and real NVIDIA GPU hardware qualification for the merged FP32 `EX2` builtin (`rattle/compiler/backend/ptx/src/builtins.rt`) and the fused zero-scratch NoProp + DiffusionBlocks CE+MSE logit gradient kernel (`gpu/raf_dblock_ce_mse_grad_f32.rt`).

## What Was Built & Verified

1. **Compatible RAF PTX Emitter Built From Branch Source (`4d9930710`):**
   - Built matching pure-Rattle `rattle_bodies` (`sha256: 4dc854da...`) and `emit_ptx` (`3.8 MB`, `sha256: fa2b3ebb...`) directly from this branch's `rattle/compiler/backend/ptx/src/builtins.rt` (no AnTT/prover dependency, seeded with `rattle v0.1.0-preview.4`).
2. **PTX Emission & Negative ABI Controls:**
   - `good-ex2.rt` -> `good_ex2.ptx` (`438 B`, `sha256: 16505b31...`): emits `ex2.approx.f32 %f1, %f0;`.
   - All 3 negative ABI fixtures (`wrong-ex2-arg.rt`, `wrong-ex2-arity.rt`, `wrong-ex2-result.rt`) were **rejected** by `emit_ptx` with `it declares rattle_gpu_ex2_approx_f32 with types other than its own` (logs saved in `wrong-ex2-*.err`).
   - `gpu/raf_dblock_ce_mse_grad_f32.rt` -> `raf_dblock_ce_mse_grad_f32.ptx` (`5,523 B`, `sha256: 41b0638f...`): emits `.version 8.0`, `.target sm_70`, `.visible .entry raf_dblock_ce_mse_grad_f32`, `%ctaid.x`, `%tid.x`, `div.rn.f32`, and 2x `ex2.approx.f32`.
3. **SASS Assembly (`ptxas -O3` + `cuobjdump`) on Both `sm_75` and `sm_87`:**
   - `good_ex2`: `sm_75` (`3,112 B`, 5 regs, `0` spill, `1x MUFU.EX2`); `sm_87` (`3,624 B`, 10 regs, `0` spill, `1x MUFU.EX2`).
   - `raf_dblock_ce_mse_grad_f32`: `sm_75` (`7,592 B`, 26 regs, `0` spill, `2x MUFU.EX2`); `sm_87` (`7,976 B`, 24 regs, `0` spill, `2x MUFU.EX2`).
4. **Live CUDA Hardware Execution on NVIDIA Jetson AGX Orin (`sm_87`, CUDA Driver `13.02`):**
   - `ex2_kernel` (`good_ex2.ptx`): 12 FP32 inputs across `[-46.17, +10.0]` -> `max_rel_err = 1.014e-7` vs IEEE FP64 `2^x` (`0.0` on exact integer powers).
   - `raf_dblock_ce_mse_grad_f32`: 7 shapes from `(1, 1)` up to the contract maximum `(256, 4096)` = **`1,328,159` FP32 cells** (including extreme `[-32, 32]` boundary rows):
     - `status == 1` on every valid row.
     - Global `max_abs_err` vs FP64 exact reference = **`1.138e-7`** (mean abs err `6.43e-10` on `(256, 4096)`).
     - Max row gradient sum `|sum_j g[r,j]| = 4.50e-6`.
     - Measured kernel latency under concurrent Jetson load (vs CPU NumPy FP32): `(64, 256)` `0.105 ms` vs `0.321 ms`; `(256, 1024)` `0.456 ms` vs `3.298 ms`; `(256, 4096)` `7.749 ms` vs `13.856 ms`.
   - **7/7 Runtime Guard & Rejection Status Controls PASSED on real Orin `sm_87` silicon:** `width == 0` (`status=2`), `width == 4097` (`status=2`), `target >= width` (`status=3`), `NaN`/`+Inf`/`-Inf`/`+32.5`/`-32.5` mixed with valid row (`status=[4,4,4,4,4,1]`, bad rows leave gradient untouched), `rows == 0` (`status=255`), `rows == 257` (`status=255`), and `block_x=4` `tid.x != 0` guard (`status=1`, exact parity).

## Scope & Honesty Notes

- `emit_ptx` and PTX lowering are outside Rattle's machine-checked proof verdict (`// Written by rattle's emit_ptx. No theorem covers this code.`).
- Live GTX 1650 (`vast:67907896`) execution was skipped because resident `llama-server` held `3,684 / 4,096 MiB` VRAM (`CUDA_ERROR_OUT_OF_MEMORY` on new context); `ptxas -O3 --gpu-name=sm_75` + `cuobjdump` SASS passed there, and full live hardware execution ran on NVIDIA Jetson AGX Orin (`sm_87`) without interrupting active workloads.
- `raf_dblock_ce_mse_grad_f32` launches `block=(1,1,1)` (one thread per row by specification); a warp-parallelized variant is a natural follow-up for wide vocabularies (`width=4096`).
