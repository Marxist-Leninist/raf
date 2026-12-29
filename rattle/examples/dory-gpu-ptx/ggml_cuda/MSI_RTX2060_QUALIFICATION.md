# MSI RTX 2060 (SM 7.5) Dory 2.0 4B Qualification — Pure-Rattle v3 & v2 vs Stock `ggml-cuda`

Hardware: NVIDIA GeForce RTX 2060 Mobile (6 GB GDDR6, SM 7.5, 30 SMs) on `DESKTOP-IE6N3FB`.
Model workload: Dory 2.0 4B (`K=4` recurrent loops, `64K` context, `52/52` layers on GPU, `q4_0` per-loop KV cache, `temperature=0`, `top_k=1`, `seed=42`, 3 runs/config, uncontended GPU).

## v3 Pure-Rattle PTX (`dory_raf_ggml_mmvq.ptx`, sha256 `a5bc4648d6cfe766...`)

- **ptxas `--gpu-name=sm_75 -O3 -v` audit**: **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** across all 8 kernels (`100%` SM 7.5 warp occupancy: `q6k_1row` 41 regs, `q6k_2row` 60 regs / 0 barriers, `q6k_4row` 64 regs / 0 barriers, `q8_0_1row` 22 regs, `q8_0_2row` 36 regs / 0 barriers, `q8_0_4row` 54 regs / 0 barriers).
- **Optimizations**:
  1. Hardware `dp4a.u32.s32` bias cancellation (`neg32_x = dp4a.s32.s32(0xE0E0E0E0, x, 0)` shared across rows) removing 10 ALU sign-extension ops/row-superblock.
  2. Even/odd superblock pairing on `Q6_K`: even superblocks (`(2k)*210`) use single 4-byte aligned `ld.global.u32` for `ql` and `qh`.
  3. Even/odd block pairing on `Q8_0`: odd blocks (`(2k+1)*34 + 2 + q`) use single 4-byte aligned `ld.global.u32` with zero warp divergence.
  4. 3-tier dispatch (`<512 -> 1row_4w`, `512..4row_min-1 -> 2row`, `>=4row_min -> 4row`) + `GGML_CUDA_RAF_MMVQ_MODE=auto|1row|2row|4row`, `0` CUDA graph reallocs (`333`/`378` graphs reused).

## Uncontended A1 / v2 / v3 / A2 Results (`msi_rtx2060_v3_receipt.json`)

| Model (`64K`, `K=4`, 52/52 GPU) | Stock A1 | Stock A2 | Stock Mid | Pure-Rattle v2 | Pure-Rattle v3 `auto` (`4r>=12K`) | Pure-Rattle v3 `2row` | Speedup (v3 `2row` vs Stock Mid / A2) | Speedup vs v2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q6_K`** (`3.43 GB`) | `23.212` | `22.614` | `22.913` | `24.166` | `25.605` | **`25.626 tok/s`** | **`+11.8%` / `+13.3%`** | **`+6.0%`** |
| **`Q7_K_M`** (`3.77 GB`, `7.32 bpw`) | `22.021` | `21.969` | `21.995` | `22.274` | `23.825` | **`24.015 tok/s`** | **`+9.2%` / `+9.3%`** | **`+7.8%`** |

- Prior spilled baseline (`Q6_K`, 46/52 GPU, `q8_0` KV): `16.62 tok/s` -> v3 `25.63 tok/s` (**`+54.2%`** end-to-end).
- `Q7_K_M` on pure-Rattle v3 (`24.02 tok/s`) now outperforms stock `ggml-cuda` `Q6_K` (`22.91 tok/s` mid / `23.21` A1).
- Parity: `Q7_K_M` v3 matches stock character-for-character through char 411 (~90 tokens) before a single FP32 reduction-order tiebreak (`4 loop iterations` vs `4 recurrent passes`); all 3 v3 modes are 100% deterministic and identical across 9 runs/model.
- Promoted live DLL: `C:\Users\Home\AppData\Local\ScAGI\Dory2-LMS\native\bin\ggml-cuda.dll` (`sha256=fe11e4c3db29b8d8899bcd343ea4c0239c8c373fd3e669b28e4581ada3cce0c3`); rollbacks preserved (`orig-db3a192e`, `v2-93c1aa71`).

## Formal Rattle + AntT Codeproof (`../codeproof/`)

- **31 AntT theorems** (`DoryRafMmvqBounds.antt`) + **10 foreign-caller-safe `#[total]` `extern "C"` exports** (`dory_raf_mmvq_proved.rt`) verified via `rattle-cdylib` `theorem -> typing -> verdict -O3 --no-fallback` (`unproved_flag_used: false`).
- **1180/1180 C11 `-O3` parity vectors** matched; **10/10 negative mutants rejected** (`rc=1`) by `rattle-cdylib theorem`.
- **Assurance boundary (honest scope)**: Formal proof covers all Q6_K/Q8_0 addressing, even/odd 4-byte alignment, `dp4a.u32.s32` bias equivalence & non-overflow, 1/2/4-row grid coverage, dispatch contracts, and KV cache monotonicity. PTX lowering (`emit_ptx -> ptxas -> NVIDIA GPU`) remains assurance level A1 (`emit_ptx proved=False`).
