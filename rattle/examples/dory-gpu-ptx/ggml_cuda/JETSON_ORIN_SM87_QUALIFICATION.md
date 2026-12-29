# Jetson AGX Orin 64 GB (SM 8.7) Dory 2.0 4B Qualification — Upgraded Rattle PTX Compiler, AnTT Formal Proofs & Pure-Rattle v4 Kernels

- **Hardware**: NVIDIA Jetson AGX Orin 64 GB (`sm_87`, Ampere, 16 SMs, 204.8 GB/s LPDDR5, CUDA 13.2, `MAXN` + `jetson_clocks`: GPU 1300.5 MHz, EMC 3199 MHz, CPU 2201.6 MHz).
- **Workload**: NVIDIA Nemotron-Labs Dory 2.0 4B (`-ngl 999 -c 2048 --flash-attn on --temp 0`, `per_loop` recurrent KV cache, 1 / 2 / 4 recurrent loops, uncontended idle GPU `GPU_LOAD=0`).

## 1. Rattle PTX Compiler Upgrade (`rattle/compiler/backend/ptx/src/builtins.rt`)

Expanded Rattle's PTX backend from 7 to **16 hardware GPU builtins** (SM 75+ / SM 87):
- Added `rattle_gpu_fma_f32` (`fma.rn.f32`), `rattle_gpu_prmt_b32` (`prmt.b32`), `rattle_gpu_bf16_to_f32` (`shl.b32` + `mov.b32`), `rattle_gpu_f32_from_bits` (`mov.b32`), and read-only cache loads `rattle_gpu_ldg_{u8,u16,u32,u64,f32}` (`cvta.to.global.u64` + `ld.global.nc.*`).
- Rebuilt `emit_ptx` (`sha256=5749ad202a9b7c662e7a8300fd69f250226095d916e11a1e6a8afb04f7522491`) and emitted the **unified 17-kernel pure-Rattle v4 PTX** (`dory_raf_ggml_mmvq.ptx`, `171,143 bytes`, `sha256=44652ccd600f50e61fe9cfae78e08f8e6d0850f377addcc0f520e8e9a7415f78`) combining:
  - Turing v3 `Q6_K` (`1row_4w`, `2row`, `4row`, `dp4a.u32.s32` bias cancellation + even/odd aligned `u32` loads)
  - Turing v3 `Q8_0` (`1row_4w`, `2row`, `4row`, even/odd aligned `u32` loads)
  - New Orin v4 `Q5_K` (`1row_4w`, `2row`, `4row`), `Q4_K` (`1row_4w`, `2row`, `4row`), `BF16` (`1row_4w`, `2row`, `4row`, vectorized 64-bit `ld.global.nc.u64` + `mov.b32` + `fma.rn.f32`), plus `raf_ggml_rmsnorm_scale_bias` and `raf_ggml_gated_residual`.

## 2. `ptxas --gpu-name=sm_87 -O3 -v` Zero-Spill Audit (All 17 Kernels)

- Assembled CUBIN: `dory_raf_ggml_mmvq_v4.sm87.cubin` (`sha256=69dd3d7a4b12c59d49deb4997b56a61d19a93e9fe0e1fbf91ca2a3dcad7cf0c8`).
- **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** across all 17 entry points:
  - `bf16_vec`: `1row_4w` 19 regs (1 bar), `2row` 28 regs (0 bar), `4row` 40 regs (0 bar)
  - `q4k_dp4a`: `1row_4w` 39 regs (1 bar), `2row` 40 regs (0 bar), `4row` 48 regs (0 bar)
  - `q5k_dp4a`: `1row_4w` 40 regs (1 bar), `2row` 40 regs (0 bar), `4row` 48 regs (0 bar)
  - `q6k_dp4a`: `1row_4w` 40 regs (1 bar), `2row` 53 regs (0 bar), `4row` 72 regs (0 bar)
  - `q8_0_dp4a`: `1row_4w` 22 regs (1 bar), `2row` 35 regs (0 bar), `4row` 40 regs (0 bar)
  - `rmsnorm_scale_bias`: 32 regs (1 bar), `gated_residual`: 14 regs (0 bar)
- Physical Orin SM 87 microbenchmark parity (`verify_orin_kernels`): `cos_sim = 1.00000000` across all tested kernels (`BF16 2row` up to **177.8 GB/s = 86.8%** of Orin LPDDR5 peak; `Q8_0 2row` up to 170.3 GB/s; `Q5_K 2row` up to 161.3 GB/s; `Q6_K` up to 157.6 GB/s).
- Host concurrency & publication check (`tests/check_publication.py` with `-Wall -Wextra -Werror`): **`passed: true`**, `8002` launches, `0` concurrent failures, `0` premature null launches, `1` module load.

## 3. Machine-Checked AnTT Formal Proofs (`ptx-model/antt/`)

Verified natively on Jetson AGX Orin ARM64 (`antt --no-cache`) with `ptx-model/antt/tools/check_dory2_mutants.py`:
- **Clean proof check**: `7 module(s), 100 declaration(s) admitted, 0 not, 0 rejected, 0 with holes, 0 warnings` (`2.11 s`), adding `fmul`, `ffma`, `dp4aNat`, `mulF32`, `fmaF32`, and 46 declarations in `Dory2Opt.antt` proving:
  1. Fused Norm-Scale-Bias PTX equivalence, OOB safety, instruction-count reduction, `fmaF32` exactness, and `dp4aNat` soundness (`thm-dory2-fused-norm-equiv`, `thm-dory2-fused-oob-safe`, `thm-dory2-fused-fewer-instrs`, `thm-dory2-fma-binary32`, `thm-dory2-fma-vs-mul-add`, `thm-dory2-dp4a-exact`).
  2. Static loop-conditioning token-state independence (`∀`, `thm-cond-token-independent`) and 4x52 cache indexing bounds (`thm-dory2-cond-cache-4x52-valid`) justifying `dory2-static-cond-cache.patch`.
  3. 32-lane coalesced MMVQ superblock bounds & alignment safety for `Q6_K`, `Q5_K`, `Q4_K`, `Q8_0`, and `BF16`.
- **Negative mutant suite**: **4/4 mutants rejected** (`wrong_fused_norm_output`, `q5k_oob_offset_49`, `q4k_oob_stride_5`, `cond_cache_accepts_oob_loop`).
- Combined with `rattle/examples/dory-gpu-ptx/codeproof/` (31 theorems + 10/10 mutants rejected via `rattle-cdylib`), the repository carries **131 machine-checked AnTT declarations and 14/14 rejected negative mutants**.

## 4. Measured Idle-GPU A1 / Pure-Rattle v4 / A2 Benchmarks on Jetson AGX Orin SM 87

### A. BF16 (Pure-Rattle `raf_ggml_bf16_vec` vs Stock `ggml-cuda` `mmvf.cu`) — Bit-Exact Parity, Zero Drift

| Loops | Pre-clocks Stock | Pure Stock @ `jetson_clocks` | Opt A + Stock CUDA (`A1` / `A2`) | **Opt A + Pure-Rattle v4 `BF16` (`auto` & `2row`)** | **Pure-Rattle Gain vs Opt A+StockCU** | **Total Gain vs Pure Stock (`jetson_clocks`)** | **Total Gain vs Pre-clocks Stock** | Greedy Text SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1L** | `16.60 t/s` | `17.1 t/s` | `18.8 / 18.8 t/s` | **`20.8 t/s`** | **`+10.6%`** | **`+21.6%`** | **`+25.3%`** | `1f11a4099789` (bit-exact) |
| **2L** | `11.74 t/s` | `11.9 t/s` | `13.3 / 13.3 t/s` | **`14.7 t/s`** | **`+10.5%`** | **`+23.5%`** | **`+25.2%`** | `1f11a4099789` (bit-exact) |
| **4L** | `7.36 t/s` | `7.4 t/s` | `8.4 / 8.4 t/s` | **`9.3 t/s`** | **`+10.7%`** | **`+25.7%`** | **`+26.4%`** | `24f60c5712dc` (bit-exact) |

### B. Full 5-Model Stack (`libllama.so` Opt A + SM-87 Auto-Tuned `libggml-cuda.so` v4 + `jetson_clocks`)

| Model | Loops | Pure Stock @ `jetson_clocks` (Prompt / Decode) | **Full Stack** (Prompt / Decode) | **Decode Gain vs Stock @ `jetson_clocks`** | **Decode Gain vs Original Pre-clocks Stock** | Greedy Text SHA-256 |
|---|---|---:|---:|---:|---:|---|
| **`BF16`** | 1L | `117.4 / 17.1 t/s` | **`131.2 / 20.8 t/s`** | **`+21.6%`** | **`+25.3%`** | `1f11a4099789` (exact) |
| **`BF16`** | 2L | `89.7 / 11.9 t/s` | **`99.2 / 14.7 t/s`** | **`+23.5%`** | **`+25.2%`** | `1f11a4099789` (exact) |
| **`BF16`** | 4L | `59.7 / 7.4 t/s` | **`67.4 / 9.3 t/s`** | **`+25.7%`** | **`+26.4%`** | `24f60c5712dc` (exact) |
| **`Q4_K_M-Q8IO`** | 1L | `235.7 / 41.4 t/s` | **`265.9 / 48.5 t/s`** | **`+17.1%`** | — | `928025623f01` (exact) |
| **`Q4_K_M-Q8IO`** | 4L | `105.0 / 17.8 t/s` | **`122.9 / 22.0 t/s`** | **`+23.6%`** | — | `fb69232371a3` (exact) |
| **`Q5_K_M-Q8IO`** | 1L | `227.2 / 37.4 t/s` | **`262.6 / 44.8 t/s`** | **`+19.8%`** | **`+23.8%`** | `abe93b4606f3` (exact) |
| **`Q5_K_M-Q8IO`** | 4L | `99.3 / 16.0 t/s` | **`119.4 / 20.1 t/s`** | **`+25.6%`** | **`+29.0%`** | `c175b8b54665` (exact) |
| **`Q6_K-Q8IO`** | 1L | `217.9 / 35.1 t/s` | **`250.4 / 41.6 t/s`** | **`+18.5%`** | **`+23.7%`** | `b1efa71d3a1e` (exact) |
| **`Q6_K-Q8IO`** | 4L | `95.2 / 14.9 t/s` | **`113.0 / 18.5 t/s`** | **`+24.2%`** | **`+26.9%`** | `84e3a91cfa48` (exact) |
| **`Q8_0`** | 1L | `207.3 / 33.4 t/s` | **`231.4 / 37.2 t/s`** | **`+11.4%`** | **`+17.0%`** | `8557a5ce4264` (exact) |
| **`Q8_0`** | 4L | `92.6 / 14.4 t/s` | **`104.9 / 16.5 t/s`** | **`+14.6%`** | **`+16.6%`** | `7b41b79c04b3` (exact) |

## 5. Honest Scope Limits & Runtime SM Auto-Tuning

- **Quantized MMVQ on SM 87 vs SM 75**: On Jetson AGX Orin SM 87 (16 Ampere SMs), stock `llama.cpp-dory` `mmvq.cu` + `mmq_few` outperforms our current pure-Rattle quantized MMVQ kernels (`Q4_K`: 48.8 vs 42.3 t/s, `Q5_K`: 44.7 vs 40.2 t/s, `Q6_K`: 41.5 vs 39.3 t/s, `Q8_0`: 37.4 vs 33.3 t/s — all bit-exact and CUDA-graph compatible, but slower than Ampere stock `mmvq`). Therefore `raf-mmvq.cu` detects CUDA compute capability at runtime:
  - **SM 87 (`cc == 87`)**: enables `BF16` by default (`+10.5%–10.7%` verified speedup over stock `mmvf.cu`), avoiding any quantized regression while keeping all 17 kernels opt-in via `GGML_CUDA_RAF_MMVQ_FMTS=all`.
  - **SM 75 (`cc == 75`, Turing RTX 2060)**: enables `Q6_K + Q8_0 + BF16` by default, preserving the verified `+11.8% Q6_K` / `+9.2% Q7_K_M` Turing speedup.
- **Formal assurance boundary**: Machine-checked AnTT proofs cover the `ptx-model/antt` PTXModel semantics, fused norm-scale equivalence, static loop-conditioning token independence & 4x52 cache indexing, and 32-lane MMVQ superblock bounds/alignment (100/100 admitted, 0 holes, 4/4 mutants rejected), plus `codeproof/` C ABI contracts (31 theorems, 10/10 mutants rejected). Lowering through `emit_ptx -> ptxas -> CUDA driver JIT -> NVIDIA hardware` remains **assurance level A1** (empirically verified via `ptxas -O3`, `cos_sim = 1.00000000`, and bit-exact greedy text parity).
