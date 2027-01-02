# Rattle-Proved Weight-Editing Diff Pipeline (`rattle_weight_diff_v1`)

Hard-science, formally verified, reproducible weight-editing diff pipeline built for **AGILLM-3 700M** and deployed live across **SG1 & SG2 MCP** (`sg-weight-edit-diff`).

## 1. Zero-Axiom Formal Proof (`rattle_weight_diff_v1`)
- **Toolchain**: `/opt/sg-private/rattle-verified-toolchain-20261226/rattle-cdylib` (`-O3 --no-fallback`, zero `--unproved`, zero `--fallback`, zero `libm`)
- **Proof Obligations**: `87/87` proved (`theorem` + `typing` + `verdict` PASS)
- **User Axioms**: `0` (only the 9 `export` C-ABI declarations appear in `.axioms`)
- **Negative Mutants Rejected**: `7/7` (manifest slab overflow, inverse-law wrong sign, missing FP32 finite guard, nullspace gate ignoring retention drift, promotion gate ignoring control regression, cross-checkpoint drift gate ignoring base drift, and composition budget overflow)
- **Proved Shared Library**: `librattle_weight_diff_proved.so` (`134,496` bytes, SHA-256 `25ffe2626ec4f47a509017cff60f6df6c474879683e1da2fd515d40e3ac6cd7a`)

### 9 Formally Proved C-ABI Exports
1. `rattle_wdiff_validate_manifest` — canonical strictly-ascending unique `row_ids`, matrix bounds, sparsity cap, per-row/cumulative L2 norm budgets (ppm), and non-overlapping packed slab offsets
2. `rattle_wdiff_exact_inverse_law` — formal group-inverse proof `revert(apply(w, +-d), +-d) === w` over offset-encoded Q16 weights
3. `rattle_wdiff_apply_q16_chunk` — overflow/underflow-free exact Q16 apply
4. `rattle_wdiff_revert_verify_q16_chunk` — overflow/underflow-free exact Q16 revert + bit-exact roundtrip verification (`0` mismatches)
5. `rattle_wdiff_fp32_diff_and_bounds` — IEEE-754 `IsFinite`/`NotNan`-proved FP32 diff & max-abs cap check
6. `rattle_wdiff_nullspace_geometry_gate` — soundness-proved target margin lift, retention drift cap, perturbation norm cap, and solver conditioning gate
7. `rattle_wdiff_promotion_gate` — soundness-proved promotion gate requiring provenance SHA match, bit-exact revert, W8A16 survival, replay verification, seen + unseen paraphrase gain, zero control regressions, and bounded held-out NLL delta
8. `rattle_wdiff_cross_ckpt_drift_gate` — soundness-proved classifier (`RAW_DELTA_SAFE` vs `RECOMPUTE_RECIPE_REQUIRED` vs `REJECT_*`)
9. `rattle_wdiff_compose_budgets_ppm` — overflow-free triangle-inequality cumulative budget guard for up to 64 stacked sequential edits

## 2. Live SG MCP Upgrade (`sg-weight-edit-diff` on SG1 & SG2)
- Hardened systemd service on `geth` (`10.0.1.10:18886/mcp`, `DynamicUser=yes`, `ProtectSystem=strict`, private VLAN allowlist only, `7/7` unit tests PASS against the live `.so`)
- Registered & cluster-refreshed across **both SG1 and SG2** with 4 read-only stateless tools:
  - `weight_diff_status`
  - `weight_diff_verify`
  - `weight_diff_solve_preview`
  - `weight_diff_replay_audit`

## 3. Empirical Reproducibility on Frozen AGILLM-3 700M Checkpoints
Tested pure-CPU (`0 MiB` VRAM, zero live writes) across frozen checkpoints **Step `30,400`**, **`30,500`**, **`30,600`**, and **`16,500`** (14,100 steps / 115.5M tokens span), editing only 5 rows (`0.00072%` of parameters) of `ar.proj.weight` with closed-form covariance/nullspace preservation:
- **Naive `Assistant:`-slot edit (Study v1)**: correctly **REJECTED** by `weight_diff_verify` (`CONTROL_REGRESSION_DETECTED`; caused `"Paris Paris Paris"` loop and `+0.007`–`+0.020` held-out NLL drift).
- **Entity-slot + self-loop anti-repeat nullspace edit (Study v2)**:
  - Passed **`PROMOTE`** on SG1/SG2 across all 4 frozen checkpoints (`seen 0..1/8 -> 8/8`, strictly unseen paraphrases `0/10 -> 7/10`, unseen margin `-2.8` to `-3.0` -> `+1.58` to `+1.76` nats, `0` control regressions, held-out FineWeb/FineMath NLL shift **`+0.00005` to `+0.00007` nats**, `100%` W8A16 quantization survival, `0`-mismatch Q16 bit-exact revert).
  - Cross-checkpoint replay audit: `30,400 -> 30,500` (`drift=1,593 ppm`, `cos=0.999`) & `30,400 -> 30,600` (`drift=2,057 ppm`, `cos=0.999`) classified **`RAW_DELTA_SAFE`**; backwards `30,400 -> 16,500` classified **`REJECT_STEP_ORDER`**; long-horizon `16,500 -> 30,400` (`drift=21,095 ppm > 20,000 ppm`) classified **`RECOMPUTE_RECIPE_REQUIRED`**.
  - **Honest E2E caveat**: On full multi-token greedy chat at Step `30,600`, unrelated controls (`UK -> London`, `Japan -> Tokyo`) stayed bit-for-bit identical, while `"User: What is the capital of France?\nAssistant:"` echoed `"The capital of Paris is Paris."` because suppressing `" France"` leaked onto the pre-`"is"` subject-echo slot (`"The capital of [France]"`), showing why subject-echo positions must be included in `H_retain` (or edits applied to positive-only/mid-layer FFN rows) before any live serving promotion.
