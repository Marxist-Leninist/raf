# MSI RTX 2060 (SM 7.5) Qualification — Pure-Rattle `Marxist-Leninist/raf` v2 MMVQ + Dory 2.0 4B (6-bit & 7-bit)

- **Host**: `DESKTOP-IE6N3FB` (NVIDIA GeForce RTX 2060 6 GB, SM 7.5, CUDA 12.8.1, Windows 11)
- **Compiler**: Upgraded `Marxist-Leninist/raf` (`rattle-foundation/rattle` fork, branch `dory-gpu-ptx-accel-20261229`) `emit_ptx` (`proved = False`)
- **PTX (`dory_raf_ggml_mmvq.ptx`)**: `sha256=d3de55a42938db2f912f3aa3fd3f0911ce5643a8cc5dd732db22f57738637f26` — `ptxas --gpu-name=sm_75 -O3 -v`: **0 bytes spill stores/loads across all 6 kernels** (`14, 20, 32, 37, 42, 50` regs)
- **Promoted `ggml-cuda.dll`**: `sha256=93c1aa717ffe4dc638679cd31e2af85e921c7e4410f370f1e84edbaa7ead5e5f` (rollback saved at `D:\SG\agy-dory-raf-mmvq-20261229\rollback\ggml-cuda.dll.orig-db3a192e`, instant runtime disable `GGML_CUDA_RAF_MMVQ=0`)
- **7-bit Model (`Dory2.0-4B-Q7_K_M.gguf`)**: imatrix mixed `Q8_0` (attn, ssm_in/out, loop adapters, output.weight) + `Q6_K` (ffn, token_embd), `3,772,255,168 B` (`3589.95 MiB`, `7.3161 BPW`), `sha256=87a812448b37ef4bf42729e252ee78466a3ac1ce2cfe17c28480d41fab8ff4c4`

## Uncontended Matched A1 / B / A2 Results (`64K` ctx, `K=4` loops, `cache_prompt=false`, 860 prompt tok, 128 gen tok, `temp=0`, 3 runs/config)

| Config | Model / Plan | Median Decode (tok/s) | Median Prefill (tok/s) | Median TTFT | VRAM | Temp | Parity vs A1 |
|---|---|---:|---:|---:|---:|---:|---|
| `Q6_old_spilled` | Q6_K · 46/52 GPU · `q8_0` KV · `b=64` (old DoryChat) | 16.62 | 270.7 | 3.21 s | 5067 MiB | 57→69°C | old baseline |
| `Q6_A1_stock` | Q6_K · 52/52 GPU · `q4_0` KV · `b=512` · stock `nvcc` | 23.09 | 526.2 | 1.66 s | 4549 MiB | 63→73°C | reference (`12c001dd`) |
| **`Q6_B_v2_auto`** | **Q6_K · 52/52 GPU · `q4_0` KV · `b=512` · pure-Rattle v2** | **24.18** | **518.3** | **1.70 s** | **4549 MiB** | **64→73°C** | coherent (`+4.7%` vs A1, `+9.3%` vs A1/A2 mid) |
| `Q6_B_v2_1row` | Q6_K · 52/52 GPU · `q4_0` KV · `b=512` · pure-Rattle 1row | 22.60 | 500.9 | 1.77 s | 4549 MiB | 66→74°C | **509/509 bit-exact (`12c001dd`)** |
| `Q6_A2_stock` | Q6_K · 52/52 GPU · `q4_0` KV · `b=512` · stock `nvcc` | 21.15 | 443.5 | 1.97 s | 4549 MiB | 67→75°C | 509/509 bit-exact (`12c001dd`) |
| `Q7_A1_stock` | Q7_K_M · 52/52 GPU · `q4_0` KV · `b=256` · stock `nvcc` | 21.75 | 490.1 | 1.78 s | 4813 MiB | 68→78°C | reference (`9040c088`) |
| **`Q7_B_v2_auto`** | **Q7_K_M · 52/52 GPU · `q4_0` KV · `b=256` · pure-Rattle v2** | **22.50** | **495.5** | **1.77 s** | **4813 MiB** | **70→78°C** | **536/536 bit-exact (`9040c088`, `+3.3%` vs A1/A2 mid)** |
| `Q7_A2_stock` | Q7_K_M · 52/52 GPU · `q4_0` KV · `b=256` · stock `nvcc` | 21.82 | 496.0 | 1.76 s | 4813 MiB | 72→80°C | 536/536 bit-exact (`9040c088`) |

- On the longer 2,706-token prompt (matching a mid-chat turn), fixing `engine.js` (`q6.embedding=315` + `q4_0` KV) improved Q6_K `64K K=4` TTFT from `10.08 s` (`271.6 tok/s`, `13.42 tok/s` decode) to `4.63 s` (`590.4 tok/s`, `22.33 tok/s` stock decode — `2.18×` faster TTFT and `+66.4%` decode before adding the pure-Rattle MMVQ gain).
- CUDA 12.8 Graph reuse confirmed across all pure-Rattle runs (`graphs reused = 114/228/342` on Q6_K and `126/252/378` on Q7_K_M, `0` graph reallocs).
