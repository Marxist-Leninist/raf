# Rattle SM87 v4 — 100%-GPU (163/163 Tensors) Multi-Node Coupled DiffusionBlocks Engine

Formally verified SM87 PTX/CUBIN kernel suite and drop-in Python engine for AGILLM-3 700M 3-node training (Jetson AGX Orin SM87 + MSI RTX 2060 + Vast GTX 1660S).

## Verified Results (Jetson AGX Orin SM87, 163 core tensors, 151,470,604 params)

| Metric | v2 (`clb_3node_hub.py`) | v4 (`rattle_clb_v4_engine.py`) | Improvement |
|---|---:|---:|---:|
| Rattle SM87 GPU tensor coverage | 84 / 163 (51.5%) | **163 / 163 (100.0%)** | **0 CPU fallbacks** (down from 79) |
| Score + Merge latency (median, 3 rounds) | 187.89 ms | **39.65 ms** | **4.74x faster** |
| Post-merge Snapshot latency (median) | 426.09 ms | **22.25 ms** | **19.15x faster** |
| Full `poll_and_merge` + Snapshot cycle | 609.89 ms | **61.90 ms** | **9.85x faster** |
| `align_cos` abs error vs v2 | — | **0.0** (`dot` rel err `2e-8`) | Exact FP32 GPU anchor |
| Wire snapshot parity (`unpack_tensors_raw`) | — | **163 / 163 bit-exact** | 100% wire-compatible |
| Strict per-tensor sign gate (`dot` sum gain) | 1.892036 (62 opposing tensors merged) | **2.599685** (0 opposing merged) | **+37.4% aligned dot sum** |

## Formal Verification & Compiler Receipts

- **15 SM87 kernels** compiled with `ptxas -arch=sm_87 -O3 -v`: **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** (10–28 registers per kernel, CUBIN `45,864 B`, SHA-256 `26a867b53844cb395c3aff4ab24525a9ca43a7d25d5018f979021e3bb648a5c3`).
- **AnTT (`CLBThreeNodeV4.antt`)**: `antt check --no-cache` exit code `0`, **0 axioms, 0 holes**, **14/14 formal mutants rejected**.
- **Silicon edge cases**: `n=6` (`loop_retrofit.mix_logit`/`gamma_logit`) `0.0` rel err, NaN/Inf in `n=6` FP32 cleanly rejected on GPU, 163/163 dual-consensus verified.

No compiled `.cubin` binaries are committed; regenerate locally on SM87 with `python build_rattle_clb_v4.py`.
