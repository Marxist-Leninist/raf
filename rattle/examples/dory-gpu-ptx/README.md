# Pure-Rattle NVIDIA GPU Kernels for Dory 2.0 4B (`Q6_K` / `Q8_0` / `RMSNorm-FiLM` / `SwiGLU`)

This branch (`dory-gpu-ptx-accel-20261229`) upgrades `rattle-foundation/rattle`'s native `emit_ptx` compiler backend (`compiler/backend/ptx`) with 7 hardware NVIDIA PTX builtins and qualifies pure-Rattle GPU kernels for `Nemotron-Labs-Dory2.0-4B-Q6_K.gguf` on physical SM 7.5 hardware (NVIDIA GeForce GTX 1660 SUPER, 336 GB/s GDDR6).

> **Note:** `compiler/backend/ptx` and `emit_ptx` carry `proved = False` (no AnTT theorem covers generated PTX).

## Compiler Upgrade (`compiler/backend/ptx/src/{builtins.rt,kernel.rt}`)

Added 7 hardware NVIDIA PTX builtins to `emit_ptx` (`PTX 8.0`):
- `rattle_gpu_shfl_down_f32(val: f32, delta: u32) -> f32` (`shfl.sync.down.b32`)
- `rattle_gpu_shfl_xor_f32(val: f32, mask: u32) -> f32` (`shfl.sync.bfly.b32`)
- `rattle_gpu_cvt_f16_to_f32(bits: u16) -> f32` (`cvt.f32.f16`)
- `rattle_gpu_dp4a_s32(a: u32, b: u32, c: i32) -> i32` (`dp4a.s32.s32`)
- `rattle_gpu_dp4a_u32_s32(a: u32, b: u32, c: i32) -> i32` (`dp4a.u32.s32`)
- `rattle_gpu_rsqrt_approx_f32(x: f32) -> f32` (`rsqrt.approx.f32`)
- `rattle_gpu_ex2_approx_f32(x: f32) -> f32` (`ex2.approx.f32`)

## Physical GPU Verification (GTX 1660 SUPER, SM 7.5, `ptxas -O3`)

All 9 pure-Rattle kernels assemble with **0 stack frame, 0 spill stores, 0 spill loads**:
- **Hardware `cvt.f32.f16` (`dory_f16_lut_verify`)**: 65,536 / 65,536 IEEE-754 binary16 bit-exact (`0` diffs).
- **Real `Nemotron-Labs-Dory2.0-4B-Q6_K.gguf` `blk.0.attn_gate.weight` (`Q6_K`)**: `max_rel = 4.73e-8` (FP32 kernel vs FP64 GGML), `max_rel = 6.04e-8` (`dp4a` vs matched `nvcc -O3`), `cos_sim = 0.9999986` vs FP64.
- **Real `Nemotron-Labs-Dory2.0-4B-Q6_K.gguf` `loop_entry_beta.weight` (`Q8_0`)**: `max_rel = 7.43e-8` (`dp4a` vs matched `nvcc -O3`), `cos_sim = 0.999907` vs FP64.
- **Bit-exact vs `nvcc -O3`**: `dory_quantize_q8_1` (`d_max_abs = 0.0, qs_max_diff = 0`) and `dory_swiglu_v3` (`max_abs = 0.0`).

## Head-to-Head vs Matched `nvcc -O3 -arch=sm_75` CUDA C (GTX 1660 SUPER)

| Shape | Quant | Count/tok | Rattle v3 `dp4a` | `nvcc -O3` `dp4a` | Rattle vs NVCC |
|---|---|---:|---:|---:|---:|
| `131072×3072` (`lm_head`) | `Q6_K` | 1 | **1.3559 ms (243.6 GB/s)** | 1.3844 ms (238.6 GB/s) | **1.021×** |
| `12288×3072` | `Q6_K` | 53 | **0.1721 ms (179.9 GB/s)** | 0.1764 ms (175.6 GB/s) | **1.025×** |
| `9216×3072` | `Q6_K` | 56 | **0.1321 ms (175.9 GB/s)** | 0.1352 ms (171.8 GB/s) | **1.024×** |
| `3072×3072` | `Q6_K` | 142 | **0.0526 ms (147.2 GB/s)** | 0.0534 ms (144.9 GB/s) | **1.016×** |
| `3072×12288` | `Q6_K` | 53 | 0.1532 ms (202.1 GB/s) | **0.1476 ms (209.7 GB/s)** | 0.964× |
| `1536×3072` | `Q6_K` | 56 | **0.0307 ms (126.0 GB/s)** | 0.0313 ms (123.8 GB/s) | **1.018×** |
| `1024x3072` | `Q6_K` | 30 | **0.0201 ms (128.4 GB/s)** | 0.0205 ms (126.0 GB/s) | **1.019×** |
| `3072×256` (loop adapters) | `Q8_0` | 456 | 0.0109 ms (76.8 GB/s) | 0.0108 ms (77.0 GB/s) | 0.997× |
| `3072×3072` (ref) | `Q8_0` | — | 0.0444 ms (225.8 GB/s) | **0.0425 ms (235.8 GB/s)** | 0.957× |
| **1-token matvec sum (1,127 ops, 6.86 GB)** | **Mix** | **1,127** | **43.80 ms (156.6 GB/s)** | 44.05 ms (155.7 GB/s) | **1.006×** |

*Scope limit:* Weighted kernel-level matvec sum across the 124 effective Dory 2.0 layers; excludes attention, Householder SSM recurrence, Q8_1 quantization (~2.8 ms/tok), and host dispatch overhead.

## Reproducible Build

```bash
./build_ptx.sh /path/to/rattle_seed /path/to/core_cache_dir
```
See `RECEIPT.json` for full hashes, register counts, and parity details.
