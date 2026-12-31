# Pure-Rattle Direct-X11 ELR Looped Transformer-Mamba v2 i5 Display Governor (`0.5x` Sensitivity)

Branch: `experiments/i5-x11-looped-v2-20261231` on `Marxist-Leninist/raf` & `Marxist-Leninist/raf-private`
Date: 2026-12-31 UTC
Workstream: `i5-display/rattle-looped-transformer-v2` (complementary to `dot-i5-display-v2`'s live Python hotfix `/usr/local/bin/sg-display-bump-guard`)

## 1. What Was Upgraded Over v1 (`689` params, `K=1`) and the Live Python v2 Hotfix
1. **Closes Both Native-Daemon Blockers Flagged in `ops` Chat (`dot-i5-display-v2`) — Formally Proved in `#![dialect(Rattle)]`:**
   - **Strict `prior-off` DPMS Transition State Machine (`step_dpms_monitor_state`)**: mathematically proved that a wake-classification window can ONLY open on `dpms_enabled == true && was_off == true && dpms_level != DPMSModeOff(3)`, and `decide_display_action_safe_v2` proves `(prior_off == false) -> (action == ACTION_KEEP_ON)`. Impossible to blank an already-on display.
   - **Full `>8..256` Event Burst Support & Overflow Fail-Safe**: replaces v1's 8-event truncation / early stop and the Python v2 hotfix's `len(events) > 8` rejection with full 352 ms 8-bin temporal folding (`44 ms/bin`) over `1..=256` raw XI2 events, plus a formally proved `events_overflow -> ACTION_KEEP_ON` fail-safe and `1500 ms` reblank cooldown gate.
   - **Proved XI2 Valuator Mask & Raw FP3232 Decoder (`parse_xi2_raw_motion_payload`)**: inspects the full XI2 valuator bitmask; any non-XY axis (`axis >= 2`, e.g. scroll wheel) or empty/malformed mask immediately forces `ACTION_KEEP_ON`.
2. **Upgraded ELR-Style Shared-Weight Looped Transformer-Mamba v2 (`1,712` params, `K=3`):**
   - Dimensions: `T=8` temporal bins (44 ms each = 352 ms), `F=8` features/bin (`sum_abs_dx`, `sum_abs_dy`, `net_disp = |sum_dx|+|sum_dy|`, `sign_flips`, `event_count`, `max_step`, `non_motion`, `active_bin`), `D_MODEL=12`, `3` attention heads (`HEAD_DIM=4`), `FFN_DIM=16`.
   - True multi-loop architectural upgrades (fixing v1's flat `K=2/3` scaling): per-loop ELR input reinjection (`reinj_gate[k] * x_enc`), per-loop step bias (`step_bias[k]`), per-loop learned residual gate (`loop_alpha[k]`), and multi-depth `concat(mean, max, last)` (`36 -> 1`) consensus readout trained with deep supervision.
3. **Formally Proved `0.5x` Lower Wake Sensitivity (`DEFAULT_SENSITIVITY_Q8 = 128`, `--sensitivity 0.5`):**
   - `scale_sensitivity_q8(val, sens_q8)` (`sens_q8 in [64, 256]`) halves motion magnitude sensitivity at default `0.5`, absorbing 2x heavier desk bumps, unidirectional nudges, and high-rate optical jitter bursts while preserving deliberate sweeps, slow tracking, quick flicks, wake-wiggles, clicks, scrolls, and keypresses.

## 2. Honest 3-Seed GPU Benchmark (`NVIDIA GeForce GTX 1660 SUPER`, Bit-Exact Q8 Integer)
Evaluated across 4,800 ID traces, 4,000 unseen OOD traces, and 3,600 Hard Overlapping Boundary traces (amplitude-, duration-, and event-count-matched bump vs user pairs) at `sensitivity = 0.5` (`model_training/k_comparison_v2_receipt.json`):

| Model (bit-exact Q8 integer) | Params | ID Acc (Recall / FPR) | Unseen OOD Acc (Recall / FPR) | Hard Boundary Acc (Recall / FPR) |
| :--- | :---: | :---: | :---: | :---: |
| Old i5 baseline (`sum <= 8`) | — | `55.58%` (`11.61%` / `0.00%`) | `50.48%` (`0.00%` / `0.00%`) | `50.44%` (`0.00%` / `0.00%`) |
| Dot Python v2 hotfix (`sum<=24, len<=8, flip, v1 K1/K2`) | 689 | `62.10%` (`24.59%` / `0.00%`) | `52.10%` (`3.28%` / `0.00%`) | `53.03%` (`5.21%` / `0.00%`) |
| ELR Looped Transformer-Mamba v2 (`K=1`) | 1,638 | `100.00%` (`100.00%` / `0.00%`) | **`99.96%`** (`99.95%` / **`0.03%`**) | `99.90%` (`99.85%` / `0.06%`) |
| ELR Looped Transformer-Mamba v2 (`K=2`) | 1,675 | `100.00%` (`100.00%` / `0.00%`) | `99.94%` (`99.93%` / `0.05%`) | `99.89%` (`99.83%` / `0.06%`) |
| **ELR Looped Transformer-Mamba v2 (`K=3`, selected)** | **1,712** | **`100.00%`** (`100.00%` / **`0.00%`**) | `99.95%` (`99.95%` / `0.05%`) | **`99.97%`** (**`100.00%`** / **`0.06%`**) |
| ELR Looped Transformer-Mamba v2 (`K=4`) | 1,749 | `99.99%` (`99.99%` / `0.00%`) | `99.94%` (`99.95%` / `0.07%`) | `99.93%` (`99.94%` / `0.10%`) |

- **Why `K=3` was selected**: highest Hard-Boundary accuracy (`99.97%`) and **`100.00%` Hard-Boundary bump recall across all 3 seeds** (zero seed variance), `100.00%` float-to-Q8 agreement, `100.00%` ID accuracy (`0.00%` FPR), and `99.95%` OOD accuracy (`K=1` edged OOD FPR by 1 sample / 4,000 at `0.03%` vs `0.05%`).
- **Key per-regime gains over Dot's Python v2 hotfix**: `high_rate_optical_jitter_burst` (`0.00% -> 100.00%`), `unidirectional_desk_nudge` (`1.57% -> 100.00%`), `oscillatory_vibration` (`14.63% -> 100.00%`), `hard_delayed_double_vibration` (`1.29% -> 100.00%`), `ood_heavy_table_thump` (`0.00% -> 100.00%`), `ood_highfreq_resonant_hum` (`0.00% -> 100.00%`).

## 3. Formal Verification (`cargo-rattle prove --offline --no-cache`) & 8/8 Negative Mutants
- **Whole-Program Proof**: `Proved i5_x11_mamba_display_v2 (5 steps, 71.7s)` under strict `#![dialect(Rattle)]` (`0` unsafe, `0` axioms, `0 --unproved`, `0` subprocesses).
- **8/8 Negative Proof Mutants Rejected** (`i5-x11-mamba-display-v2/display_v2_mutants_receipt.json`):
  1. `mutant1_allow_sleep_action_2` -> rejected (`display_only_bound`)
  2. `mutant2_drop_prior_off_gate` -> rejected (`prior_off_required`)
  3. `mutant3_drop_non_motion_override` -> rejected (`non_motion_forces_keep_on`)
  4. `mutant4_drop_overflow_failsafe` -> rejected (`overflow_forces_keep_on`)
  5. `mutant5_drop_cooldown_gate` -> rejected (`cooldown_required`)
  6. `mutant6_start_window_when_already_on` -> rejected (`step_dpms_monitor_state::already_on_never_starts`)
  7. `mutant7_wrong_dpms_level_suspend` -> rejected (`exact_dpms_force_off_pkt`)
  8. `mutant8_wrong_dpms_minor_opcode` -> rejected (`exact_dpms_force_off_pkt`)

## 4. Physical Ivy Bridge (`i5-3330`) ISA Audit & Live X11 Verification
- Built statically from the exact same proved `.rt` sources (`scripts/rt_to_rust_v2.py`) for `x86_64-unknown-linux-musl` (`target-cpu=x86-64-v2`, `-avx,-avx2,-bmi1,-bmi2,-fma,-lzcnt`):
  - **ISA Audit**: `89,718` disassembled instructions, **`0` SIGILL/AVX2/BMI/LZCNT**, `0` crate `tzcnt`, stripped size `508,680` bytes (`sha256: c227bb0a4a5ed58f83dfb093452a5a18745fc316976b5b93c376fa3f3c820b14`).
- **Staged Isolated on Physical i5 (`home-5c6180db46842fc59dcfd357`)**: `/opt/sg-rattle-i5-x11-display-v2/i5_x11_mamba_display_v2` (Dot's live `/usr/local/bin/sg-display-bump-guard` PID `1215376` and `sg-counts13b-rattle` PID `599` untouched):
  - `--self-test`: `K=3 sens_q8=128 jitter24=(1,6333) prior_off_guard=ok overflow_guard=ok scroll_guard=ok parity=64/64`
  - `--benchmark`: **`97 µs` (`0.097 ms`) per `K=3` inference** on `Intel(R) Core(TM) i5-3330 CPU @ 3.00GHz`, bit-exact `checksum=463308` matching Python Q8 and Rattle-proved `x86-64-v3` ELF!
  - `--probe` (as `sg`, `DISPLAY=:0`): `root=0x3b6 dpms_opcode=147 xi_opcode=131 dpms_enabled=true dpms_level=3 K=3 sens_q8=128`
  - `--verify-dpms-off` (as `sg`): `level_before=3 level_after=3 enabled=true packet_only=DPMSForceLevel(3)`

## 5. Honest Scope & Boundaries
- **Machine-code proof boundary**: Rattle's compiler-level machine-code refinement (`x86-model/UserConfig.antt`) currently proves `x86-64-v3`; the Ivy Bridge `x86-64-v2` static-musl binary is mechanically compiled from the exact proved `.rt` source with `64/64` parity and `checksum=463308` match, while full compiler-level `x86-64-v2` refinement remains upstream work.
- **Data boundary**: Training and evaluation used synthetic raw XI2 wake traces calibrated to physical bump/vibration/user kinematics (not yet logged live traces from the i5's specific optical mouse). Real-world live soak testing on the physical desk is recommended when swapping from Dot's Python v2 hotfix to `--daemon --sensitivity 0.5`.
- **Live activation**: Binary is staged and live-verified in `/opt/sg-rattle-i5-x11-display-v2/i5_x11_mamba_display_v2` without overwriting `dot-i5-display-v2`'s live `/usr/local/bin/sg-display-bump-guard` (PID `1215376`).
