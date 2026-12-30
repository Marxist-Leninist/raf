# Rattle SM87 v4: AGILLM-3 700M Looped Training & Inference Speed + Intelligence Suite

Formally proved (AnTT `PTXModelV4`, `164/164` declarations admitted, `0` axioms, `0` holes, `10/10` proof mutants + `8/8` compiler mutants rejected) zero-spill NVIDIA Jetson AGX Orin (`sm_87`) PTX/CUBIN kernel suite and matched A/B training & inference qualification for `AGILLM-3 700M` continued pretraining.

## Verified Results

### 1. Formally Proved Zero-Spill SM87 Kernels (`rattle_v4_kernels.rt` / `rattle_sm87_v4_all.ptx`)
- `10` zero-spill `sm_87` kernels (`0` bytes stack, `0` spill stores, `0` spill loads, `14-40` regs, dynamic `.extern .shared` `smem_x[]`).
- **Training kernels (`v4_silicon_receipt.json`):**
  - `vpad64_to_128 + FlashAttn-2 + vunpad128_to_64`: bit-exact pad/unpad, `gv_cos=1.000000`, `11.83x-12.45x` faster than materialized Math attention (`1.24-2.16 ms` vs `15.4-25.6 ms`), `1.09x-1.17x` faster than MemEff.
  - `fused_bias_relu` fwd/bwd: bit-exact fwd & bwd, `2.52x-2.69x` faster than PyTorch.
- **Inference kernels (`v4_silicon_receipt.json`, `w8a16_nll_and_pingpong_receipt.json`, `v4_infer_runner.py`):**
  - Per-row symmetric INT8 W8A16 GEMV (`qkv` `1.92x`, `ar_head 128k->f32` `1.62x`, `ff0+ReLU` `1.23x`, `ff2+res` `1.11x`), held-out NLL delta `-0.00014` to `+0.00367` vs BF16, cutting live Jetson demo VRAM from `1,465-1,838 MiB` to `987-1,076 MiB`.
  - Maskless `decode_attn_bf16` (CUDA-graph GPU `pos_ptr`): `cos=0.999998`, `1.99x` faster than masked SDPA.
  - Shared-KV Ping-Pong CUDA Graph decode under training load: `K1 41.89 tok/s (2.32x)`, `K2 26.50 tok/s (1.84x)`, `K4 17.71 tok/s (1.55x)`, `K6 12.92 tok/s`.

### 2. Matched Training Qualification (`train_v4_matched_speed_receipt.json`, `train_v4_ab_receipt.json`)
- **Strictly FLOP-matched interleaved full training step** (identical 4,096-tok `dblock_1pass(K=4)` fwd+bwd+opt): **`1.42x` faster** (`296.8` vs `209.5 tok/s`; Round 1 `1.39x`, Round 2 `1.44x`), plus **`1.26x`** faster held-out eval (`47.2s` vs `59.49s`, NLL diff `0.00044`).
- **Matched 12-step (98,304 unseen tokens) Intelligence & Loop-Revival A/B** (100% 324-tensor schema-exact, zero new params):
  - Combined held-out K4 NLL: **`4.51942`** vs Control `4.52416` (**`-0.00474` better**).
  - Dory-4B dev K4 NLL: **`3.01995`** vs Control `3.06939` (**`-0.04944` better**).
  - Loop scaling `K4 - K1`: flipped from `+0.00047` baseline (loops hurt) to **`-0.00412`** (**`6.06x`** stronger than Control `-0.00068`), and `-0.00574` after 16 steps (`K6 - K1 = -0.00414`).

### 3. Multi-Domain Inference Hyperparameter Sweep (Step 5,600 `af76ed30946bfbca`)
- 14 configs x 24 prompts (Math, Science, Python, Chat) on Vast GTX 1660S v4 (`fused-qkv-sdpa-sharedkv-cudagraph-v4`):
  - Domain-aware `auto` mode + `K_core=2, K_ref=0, T=0.3-0.45, rep=1.15, freq=0.18-0.20, ngram=3, min_p=0.06, top_p=0.90` boosted composite multi-domain score **`7.3x`** (`0.0666` -> `0.4874`), eliminating math-equation hijack (`0%`) and repetition loops (`100%` loop-free) at **`48.7-52.0 tok/s`**.
