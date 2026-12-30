# Pure-Rattle i5 Direct-X11 Looped Transformer-Mamba Display Controller + Issue #91 Linux Process-Family Proofs

Branch: `experiments/i5-x11-mamba-proc91-20261229` on `Marxist-Leninist/raf`
Date: 2026-12-29 / 2026-12-30 UTC

## 1. Direct-X11-Socket Pure-Rattle i5 Display Controller (`i5-x11-mamba-display/`)
- **Architecture**: `100%` Pure `#![dialect(Rattle)]` (`0` unsafe, `0` axioms, `0 --unproved`, `0` subprocesses / zero `fork`/`execve`/`xset`/Python/`libX11`).
  - Speaks X11 wire protocol directly over already-proved `std::os::unix::net::UnixStream` (`/tmp/.X11-unix/X0`) with read-only MIT-MAGIC-COOKIE-1 from `/home/sg/.Xauthority` (cookie bytes never logged).
  - Embeds a bit-exact Q8 fixed-point **Shared-Weight Recurrent Looped Transformer-Mamba Hybrid** (`689` params: Mamba Selective SSM scan with input-dependent $\Delta_t, B_t, C_t$ + 2-head Transformer Self-Attention with zero-division-impossible integer softmax + ReLU FFN + damped residual update).
  - **Formally Proved Safety & Protocol Invariants** (whole-program `cargo-rattle prove --offline --no-cache`, strict `#![dialect(Rattle)]` — zero overflow, zero OOB, zero div-by-zero, zero panic):
    - `decide_display_action_safe`: `result <= 1` (`ACTION_KEEP_ON = 0` or `ACTION_DPMS_OFF = 1`; NEVER suspend/sleep/poweroff), ANY non-motion input (key/button/scroll) unconditionally forces `ACTION_KEEP_ON (0)`, zero motion forces `ACTION_KEEP_ON (0)`.
    - `classify_wake_window`: end-to-end neural + safety-gate output strictly bounded `result.0 <= 1`.
    - `encode_dpms_force_off`: exact 8-byte X11 wire packet `[dpms_opcode, 6, 2, 0, 3, 0, 0, 0]` (`DPMSForceLevel(DPMSModeOff=3)` ONLY).
    - `encode_dpms_info`, `classify_xi2_raw_header`, `clamp_i64`, `hard_sigmoid_q8`, `clip_state_q8`, `relu_clip_q8`, `mul_small_q8`, `dot6_q8`, `dot8_q8`, `softmax_weights_q8`.
  - **Negative Proof Mutants**: `5/5` deliberate safety/protocol mutants strictly rejected by `cargo-rattle prove --offline --no-cache` (`display_mutants_receipt.json`).

### Honest 3-Seed Matched-Parameter (`689` params) `K=1` vs `K=2` vs `K=3` Wake Classifier Benchmark (`model_training/k_comparison_receipt.json`)
| Model (bit-exact Q8 integer) | ID Acc | ID Bump Recall | ID False-Reblank | Unseen OOD Acc | OOD Bump Recall | OOD False-Reblank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Current i5 baseline (`sum <= 8`) | `58.69%` | `15.04%` | `0.00%` | `63.12%` | `0.00%` | `0.00%` |
| Looped Transformer-Mamba (`K=1`) | **`99.69%`** | **`99.40%`** | **`0.04%`** | `99.75%` | `99.32%` | **`0.00%`** |
| Looped Transformer-Mamba (`K=2`) | `99.64%` | `99.36%` | `0.08%` | `99.71%` | `99.21%` | **`0.00%`** |
| Looped Transformer-Mamba (`K=3`) | `99.66%` | **`99.40%`** | `0.08%` | **`99.79%`** | **`99.43%`** | **`0.00%`** |

Selected `K=1` (lowest ID false-reblank rate `0.04%`, highest ID accuracy `99.69%`, 3x faster inference; `K=3` edged OOD by `+0.04%`). Verified **32/32 bit-exact parity** across Python Q8, the Rattle-proved `x86-64-v3` ELF, and the Ivy Bridge `x86-64-v2` static-musl binary.

## 2. Physical i5 Ivy Bridge (`x86-64-v2`) ISA Audit & Live X11 Verification (`i5-x11-mamba-display/IVY_BRIDGE_ISA_AUDIT.md`)
- Audited stock Rattle Preview 4 proved ELFs via `objdump -d`: **15 functions** emit `x86-64-v3` ops (`rattle_fill`: `vpbroadcastq`; `rattle_compare`: `vpcmpeqq` + `tzcnt`; `core::cmp::scalars::has`: `vpbroadcastb`/`vpcmpeqb`/`vpmovmskb`; `core::str::chars::count`: AVX2 `vp*`; `decimal::spell` & `core::panicking`: BMI2 `mulx`), explaining `SIGILL` on physical `Intel Core i5-3330` (Ivy Bridge, no AVX2/BMI1/BMI2/FMA/LZCNT).
- Built `i5_x11_mamba_display` mechanically from the **exact same proved `.rt` sources** (`scripts/rt_to_rust_v2.py`) targeting `x86-64-v2` static musl (`0` SIGILL/LZCNT instructions across `87,472` disassembled instructions, `0` crate `tzcnt`), deployed to isolated `/opt/sg-rattle-i5-x11-display/` on physical i5, and verified live (`live_i5_verification_receipt.json`):
  - `--self-test`: exit 0, `0 SIGILL`, `parity=32/32`, `bump=(1,3150)`, `sweep=(0,-3410)`, `key_override=(0,-2740)`.
  - `--probe` (as `sg`, `DISPLAY=:0`): direct `/tmp/.X11-unix/X0` handshake -> `root=0x3b6`, `dpms_opcode=147`, `xi_opcode=131`, `dpms_enabled=true`, `dpms_level=3`.
  - `--verify-dpms-off`: `level_before=3`, `level_after=3`, `packet_only=DPMSForceLevel(3)`, existing `sg-display-bump-guard` (PID 1117) and Dot's directory untouched.
- **Honest Proof Boundary**: Rattle's compiler-level machine-code refinement (`x86-model/UserConfig.antt`) currently proves only `x86-64-v3`. The Ivy Bridge binary executes the exact proved `.rt` source natively today while full RAF `x86-64-v2` codegen + `LegacyUserConfig` proof remains future compiler work.

## 3. Issue #91 / RFC #1125 Process-Launch Proofs & Linux Syscall Model (`issue91-process-proofs/`)
- **Pure-Rattle `process_contract_91/`**: whole-program `cargo-rattle prove --offline --no-cache` -> **`8/8 proved`**, `cargo-rattle strength` -> **`8 fixed, 0 loose, 0 open`**, **`3/3` negative mutants rejected** (`process_contract_mutants_receipt.json`).
- **Standalone AnTT `syscall-model/` (`ProcessSyscallModel.antt` + `TwoPhaseRefinement.antt`)**: checked with `antt check --no-cache` -> **`24/24` declarations admitted, `0` rejected, `0` warnings, `0` holes, `0` axioms**, **`4/4` negative AnTT proof mutants rejected** (`antt_mutants_receipt.json`):
  - Proves Phase-1 `above_two` non-clobbering (`s0, s1, s2, err_fd >= 3`), `close_range_cloexec(3, ∞)` zero-FD-leak (plus constructive leak counterexample for the old `< 4096` fallback), AlxcBTW's PR #1125 **Airtight `fail()` Signal-Death Theorem** (`pipe==EOF ∧ exited(code) ⇒ execve succeeded`), exact `pipe==EOF ∧ signaled(s)` disjunction, error-pipe zero-zombie reap, constructive counterexample to old `exit_group(127)` `fail()`, and Phase-2 parent private memory isolation under explicit named `IsolationAssumptions` (`no_ptrace`, `no_proc_pid_mem`, `no_shared_writable_mmap`).
- **Real Linux Kernel Syscall Oracle (`linux_syscall_oracle.py`)**: **`10/10` passed** on live Linux kernel (`linux_syscall_oracle_receipt.json`), empirically confirming the old `fail()` `(EOF, exited(127))` bug and fixed signal-death behavior, high-fd `close_range`, shebang argv rewrite, `ECHILD`, `WNOHANG`/no-`WUNTRACED`, and pre-exec vs post-exec `SIGKILL`.
- **RAF Soundness & Tooling Patches (`raf-patch/`)**:
  - `spawn_and_calls_91.patch`: fixes AlxcBTW's `spawn.rt::fail()` (signal death via `abort()` on pipe-write error) and removes the silent `< 4096` fd-leak fallback.
  - `cargo_rattle_strength_nested_array.patch`: fixes real Preview 4 `cargo_rattle.py:14545` `RecursionError` in `cargo-rattle strength` on nested fixed-size arrays (`[[i32; 6]; 8]`) discovered during this work.
- **Honest Scope Note**: No competing upstream PR opened on `rattle-foundation/rattle#91` (active RFC #1125 by `feanor5555`). Compiler-wide multi-process refinement in `Executable.antt` / `Follows/Modeled.antt` remains upstream post-RFC work.
