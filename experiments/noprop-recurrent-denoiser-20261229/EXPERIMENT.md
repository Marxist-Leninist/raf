# NoProp + single-pass recurrent DiffusionBlocks: exploratory causal Transformer study
29 December 2026. Actual free CPU-only Dot Cloud, NumPy FP32 learning, no live AGILLM model changes or GPU rental. This is a toy algorithmic sequence task, not a reproduction of the papers on natural language or a Rattle-native/GPU benchmark.

## Protocol
References: [NoProp](https://proceedings.mlr.press/v330/li26a.html), [DiffusionBlocks recurrent depth](https://arxiv.org/html/2506.14202v3#S5.SS5). The adaptation uses a shared attention/FFN block, 5,040 parameters, causal attention, Adam; 3 deterministic initializations/seeds. Two eight-token procedural grammars: copy lag two plus one modulo 8, or lag three plus two modulo 8, controlled by a mode token. Four initial tokens are random. 6,000 training keys, 512 ID and 512 length-transfer keys exact-disjoint by seed. Train sequence T=13 (nine scored targets), transfer T=21 (17 scored targets); no target leakage at inference. Label-free inference initializes from independent Gaussian noise, evaluates K=1,2,4,8; final logits score next-token CE. Replay includes free autoregressive rollouts of 128 prefixes for each equal-time checkpoint.

One-pass DiffusionBlocks-inspired arm trains a CE denoiser, NoProp-style arm trains squared error from predicted label distribution to clean one-hot vector; hybrid uses CE+sum squared error. All three train a single gradient-bearing block at noise sampled independently per example. The BPTT4 control unrolls four blocks and backpropagates through all four. All share parameter count. Exact equal-call comparison: 28,800 forward and 28,800 backward block calls per seed; count excludes optimizer and extra operations, not actual FLOP equivalence. Equal-time comparison: 8 seconds per arm measured training wall time excluding setup and evaluation. CPU timing can vary across sequential runs; no GPU throughput claim.

Follow-ups:
- target-free anchors: 50% of examples use pure Gaussian input independent of y, half of selected anchors at sigma=8, rest at sampled noise level.
- clean-context: preserve original clean input prefix as the attention key and value source, noisy or recurrent query separate. All recurrent control arms use same clean-context architecture. Exact four denoising K/V invariance assertions, five causal future-mutation checks, 120 finite-difference gradients. No target enters inference.
- clean-mix25: keep clean K/V and anchor, reduce both noisy-state and log-sigma injection amplitudes to 25% of preceding variant. 24 additional gradients checked. Exploratory post-hoc improvement, not a pre-registered test; seed-matched same frozen datasets. It changes noise amplitude, not a claim of identical prior input-mixing implementation.

## K=4 results; primary comparison recurrent models only
| Architecture/objective | Equal-block ID | Long | Equal-time ID | Long |
|---|---:|---:|---:|---:|
| Original recurrent BPTT4 | 84.93 | 56.85 | 93.68 | 60.04 |
| Original one-pass DB-CE | 35.81 | 30.82 | 39.07 | 32.92 |
| Original NoProp-MSE | 33.13 | 28.16 | 33.59 | 28.30 |
| Original hybrid | 34.90 | 29.74 | 35.17 | 29.48 |
| Original hybrid + target-free anchor | 42.12 | 35.19 | 50.42 | 42.45 |
| Clean-context recurrent BPTT4 | 77.31 | 52.89 | 96.30 | 63.37 |
| Clean-context DB-CE | 69.55 | 51.85 | 69.81 | 54.08 |
| Clean-context NoProp-MSE | 69.26 | 50.56 | 69.39 | 54.31 |
| Clean-context hybrid | 69.09 | 51.41 | 70.01 | 55.30 |
| Clean-context hybrid + anchor | 70.12 | 52.81 | 70.75 | 54.83 |
| Clean-context hybrid + anchor + 25% injection | **79.13** | **60.11** | **81.36** | **63.07** |

Metrics are percentages (exact next-token accuracy); all three seeds included, mean. Against its clean-context BPTT4 control, the final hybrid improves ID by 1.82 points and long transfer by 7.22 points at exactly matched forward/backward block calls. At equal time it is 14.94 points behind ID and 0.30 behind long. The matched-call run took 5.58s versus BPTT4's 3.78s, so no CPU wall-time training speedup where equal calls. Core result: single gradient-bearing pass can become competitive at equal calls with carefully designed clean conditioning; not enough for production transfer or a universal superiority claim. Separate Rattle structural contract source has independent index/provenance checks; native theorem compilation not established for this package. No claims of proof of Python execution, floating-point graph, whole model, compiler or hardware.

## Reproduce
Run root experiment.py, verify.py, summarize.py; anchor.py from anchored/ with PYTHONPATH=.., and anchored/verify.py with PYTHONPATH=..; then clean-context/experiment.py, verify.py, summarize.py; then clean-mix25/experiment.py and verify.py. Each run writes exact checkpoint data and JSON results; no external downloads. Raw original AR reference retained for full transparency but excluded from primary recurrent ranking after owner feedback.
