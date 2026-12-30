# Compositional 5-Layer Linux Kernel Subsystem Verification in Pure Rattle

Pure Rattle (`#![dialect(Rattle)]`, zero `unsafe`, zero axioms, zero `--unproved`) 5-layer compositional Linux kernel subsystem model, machine-checked zero-axiom AnTT refinement proofs, 12-mutant proof-rejection suite, and live Linux 6.8 / Linux 6.1 KVM differential conformance harness.

> **Scope & Honesty Boundary:** This track does **not** formally verify the ~40M-line upstream C source of the Linux kernel, nor does it pull physical wall power on any active machine.
> - **Machine-checked (`cargo-rattle prove --offline --no-cache`):** All 35 `#[total]` kernels in `linux_kernel_comp/src/kernel.rt`, the `fd_alloc_lowest` loop invariant in `proofs/Invariants.antt`, all 22 standalone zero-axiom compositional theorems in `proofs/Lib.antt`, and whole-program memory/overflow/bounds safety of the compiled x86-64-v3 binary `linux_kernel_comp` (SHA-256 `97ed88b03da4e0f7e87672b4108c770ca875d953ca5e959c43f0c1f5c86b5125`, Preview 4 Linux proof kit).
> - **Contract tightness (`cargo-rattle strength --offline --deny-loose`):** `35 fixed, 0 loose (0 on purpose), 0 open`.
> - **Empirically tested (`verify_linux_conformance.py`):** 33/33 real Linux kernel behavioral conformance checks running the proved x86-64-v3 ELF side-by-side against live Linux `6.8.0-107-generic` syscalls (17/17 checks across Layers 2–5) and Track B's 16-trial real Linux `6.1.0-59-amd64` KVM QEMU `ext4`+`jbd2`+NBD torn-sector power-cut receipt (16/16 checks on Layer 1, branch `experiments/rattle-powerloss-physics-20261230` @ `baac3afebb42`).
> - **Hardware safety audit:** All online machines in the fleet (`geth`, `mcp`, `prime`, MSI GP65, Jetson AGX Orin 64GB, `i5` + pinned USB root) are active hosts; no physical wall-plug pull or destructive block-device test was run against live hardware.

## 1. Five-Layer Compositional Kernel Architecture (`linux_kernel_comp/`)

| Layer | Subsystem | Proved `#[total]` Kernels (`src/kernel.rt`) | Alignment with Upstream Rattle / Linux ABI |
| :--- | :--- | :--- | :--- |
| **Layer 1 (`blk_plp`)** | Block storage & power-loss barrier recovery | `blk_barrier_admits_ack`, `blk_crash_outcome`, `blk_crash_is_safe` | Bridges upstream `rattle/logic/linux/disk/src/{Disk,Replace}.antt` (`OldOrNew`) and Track B (`powerloss_physics`) barrier/PLP durability |
| **Layer 2 (`vfs_cache`)** | VFS inode lifecycle, page cache & POSIX atomic replace | `vfs_can_reclaim_inode`, `vfs_inode_unlink`, `vfs_inode_open_inc`, `vfs_inode_close_dec`, `vfs_page_cache_write`, `vfs_page_cache_fsync`, `vfs_replace_next_stage`, `vfs_stage_to_blk_outcome` | Enforces POSIX unlink-while-open (`nlink == 0 && open_refs > 0` stays alive), `fsync` dirty-page flush, and ordered 5-stage `Replace.antt` protocol refining Layer 1 |
| **Layer 3 (`fd_table`)** | Per-process FD table, `O_*` flags, `dup2` & `O_CLOEXEC` | `fd_open_flags_admitted`, `fd_may_read`, `fd_may_write`, `fd_is_open`, `fd_alloc_lowest` (with proved loop invariant), `fd_set_bit`, `fd_clear_bit`, `fd_exec_cloexec_sweep`, `fd_dup2_ref_inc`, `fd_dup2_ref_dec` | Matches Linux x86-64 `O_*` flags (`RattleLinux.SystemCalls.may_open`) and `RattleLinux.Descriptors.Table` (`dup2(fd, fd)` no-op, lowest-free-FD, atomic `execve` `O_CLOEXEC` sweep) |
| **Layer 4 (`mm_vma`)** | Page-table isolation (KPTI), W^X, `mprotect` & CoW `fork` | `mm_pte_wx_safe`, `mm_user_access_allowed`, `mm_mprotect_admits`, `mm_mprotect_apply`, `mm_cow_fork_pte`, `mm_cow_fault_action`, `mm_cow_fault_old_ref`, `mm_cow_fault_new_ref`, `mm_cow_fault_free_after` | Enforces user/kernel frame separation, W^X (`!(W && X)`), read-only CoW PTE transition on `fork`, and exact frame & refcount conservation on CoW write fault |
| **Layer 5 (`proc_sched`)** | Process lifecycle, orphan reparenting & 5-layer syscall gate | `proc_state_transition_valid`, `proc_can_reap`, `proc_reparent_ppid`, `kernel_global_invariant`, `kernel_syscall_admits` | Bridges upstream Issue #91 (`fork`/`exec`/`exit`/`waitpid`), orphan reparenting to PID 1, and composes Layers 1–5 under one global invariant & syscall admission gate |

## 2. Verification Receipts

| Check | Verdict | Evidence |
| :--- | :--- | :--- |
| `cargo-rattle fmt --check` | PASS | Formatted cleanly |
| `cargo-rattle check --offline` | PASS (0 warnings) | Preview 4 Linux toolchain |
| `cargo-rattle test --offline` | 1/1 PASS | `kernel::test_all_five_layers_and_composition` |
| `cargo-rattle prove --offline -j 2 --no-cache` | **Proved `linux_kernel_comp`** (`rc=0`, 5 steps, 35.0s) | `receipts/prove_nocache.txt`, ELF SHA-256 `97ed88b03da4e0f7e87672b4108c770ca875d953ca5e959c43f0c1f5c86b5125` |
| Standalone zero-axiom AnTT theorems (`proofs/Lib.antt`) | **22/22 proved** (0 axioms) | Per-layer safety + vertical L2->L1 crash refinement + 5-layer atomic-write & `fork`/`exec`/`exit`/`waitpid` composition theorems |
| `cargo-rattle strength --offline --deny-loose` | **35 fixed, 0 loose (0 on purpose), 0 open** (107.6s) | `receipts/strength.txt` |
| Proved ELF `--self-test` | `SELF_TEST_PASS` | `receipts/proved_self_test.txt` |
| Negative proof mutant suite (`run_mutants.py`) | **12/12 REJECTED** (`rc=101`) | `receipts/mutants.json` (2–4 planted bugs per layer across all 5 layers; `src/kernel.rt` byte-verified restored after every run) |
| Real Linux 6.8 + Linux 6.1 KVM conformance (`verify_linux_conformance.py`) | **33/33 MATCHED** | `receipts/linux_conformance.json` |

## 3. Real Linux 6.x Differential Conformance Summary (`receipts/linux_conformance.json`)

- **Layer 1 (Linux `6.1.0-59-amd64` KVM `ext4`+`jbd2`+NBD, 16 trials from Track B):** **16/16** exact classification match (`3/3 RECOVERED_NEW_CLEAN`, `7/7 RECOVERED_OLD_CLEAN`, `4/4 PHANTOM_ACK_LOST`, `2/2 CORRUPT_TORN_WRITE`).
- **Layer 2 (Live Linux `6.8.0-107-generic` VFS):** **5/5** passed (`nlink=2 -> 1 -> 0` unlink-while-open stays alive until final `close`, plus 10 consecutive `write -> fsync -> rename -> fsync(dir)` atomic replace epochs).
- **Layer 3 (Live Linux `6.8.0-107-generic` FD table):** **6/6** passed (`O_RDONLY`/`O_WRONLY`/`O_RDWR` `EBADF` capability enforcement, **20/20** randomized lowest-free-FD allocations via `fcntl(F_GETFD)`, `dup2` self no-op vs shared-offset overwrite, and **8/8** real `execve` `O_CLOEXEC` `/proc/self/fd` sweeps).
- **Layer 4 (Live Linux `6.8.0-107-generic` VM):** **3/3** passed (`mmap` RW, real `fork()` CoW private page isolation `0xAA` vs `0xBB`, and `mprotect(PROT_READ)` write trapping with real `SIGSEGV`).
- **Layer 5 (Live Linux `6.8.0-107-generic` process lifecycle):** **3/3** passed (`waitpid(WNOHANG)` rejecting running child, observing real `/proc/<pid>/stat` `'Z'` zombie state then reaping cleanly, and real orphan reparenting `2008001 -> 1`).

## 4. What Remains for Full Upstream Linux Kernel Verification

1. **C/Assembly-to-spec refinement:** Proving refinement between upstream Linux C subsystem implementations (`fs/ext4`, `fs/file.c`, `mm/memory.c`, `kernel/exit.c`) and the verified Rattle layer specs.
2. **Concurrency & SMP memory model:** Extending sequential syscall transitions to Linux LKMM / RCU / spinlock / page-table shootdown (TLB IPI) interleavings.
3. **Physical hardware power-cut rig:** Coupling an isolated disposable SBC/NVMe target with a hardware smart-plug or USB power relay once dedicated spare hardware is attached (never touching active hosts).

## 5. Reproducing Locally

```bash
export PATH="$RATTLE_KIT:$RATTLE_KIT/bin:$PATH"
cd linux_kernel_comp
cargo-rattle fmt --check
cargo-rattle check --offline
cargo-rattle test --offline
cargo-rattle prove --offline -j 2 --no-cache
cargo-rattle strength --offline --deny-loose
./target/prove/bin/linux_kernel_comp --self-test
cd ..
python3 verify_linux_conformance.py
python3 run_mutants.py
```
