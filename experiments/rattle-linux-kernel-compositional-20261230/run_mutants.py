#!/usr/bin/env python3
"""Negative proof mutant suite across all 5 Linux kernel layers.

Plants 12 concrete security/durability bugs in `linux_kernel_comp/src/kernel.rt`,
runs `cargo-rattle prove --offline -j 2` on each, verifies that 100% are rejected
by the proof checker (non-zero exit code), and byte-verifies restoration of
`src/kernel.rt` after every mutant.
"""

import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(ROOT, "linux_kernel_comp")
KERNEL_RT = os.path.join(PKG, "src", "kernel.rt")
KIT = os.environ.get(
    "RATTLE_KIT",
    "/mnt/geth-vol1/agy-rattle-upgrade-20261229/toolchain/preview4-linux/rattle-x86_64-linux",
)

MUTANTS = [
    {
        "id": "M01_L1_drop_dir_synced_barrier",
        "layer": "Layer 1 (blk_plp)",
        "description": "Skip dir_synced check in blk_barrier_admits_ack (allows phantom ACK)",
        "old": "    mode == MODE_ATOMIC_BARRIER && data_synced && dir_synced && (pending_dirty == 0 || plp_admitted)",
        "new": "    mode == MODE_ATOMIC_BARRIER && data_synced && (pending_dirty == 0 || plp_admitted)",
    },
    {
        "id": "M02_L1_hide_inplace_torn_write",
        "layer": "Layer 1 (blk_plp)",
        "description": "Misclassify inplace torn sector as CRASH_OLD_CLEAN instead of CRASH_CORRUPT_TORN",
        "old": "    if mode == MODE_INPLACE {\n        if torn_sectors > 0 {\n            CRASH_CORRUPT_TORN",
        "new": "    if mode == MODE_INPLACE {\n        if torn_sectors > 0 {\n            CRASH_OLD_CLEAN",
    },
    {
        "id": "M03_L2_premature_inode_reclaim_uaf",
        "layer": "Layer 2 (vfs_cache)",
        "description": "Reclaim unlinked inode even while open_refs > 0 (POSIX unlink-while-open UAF)",
        "old": "    nlink == 0 && open_refs == 0",
        "new": "    nlink == 0",
    },
    {
        "id": "M04_L2_skip_fsync_tmp_before_rename",
        "layer": "Layer 2 (vfs_cache)",
        "description": "Allow RENAME directly from STAGE_TMP_WRITTEN skipping FSYNC_TMP barrier",
        "old": "    } else if stage == STAGE_TMP_SYNCED && op == VFS_OP_RENAME {\n        STAGE_RENAMED",
        "new": "    } else if (stage == STAGE_TMP_SYNCED || stage == STAGE_TMP_WRITTEN) && op == VFS_OP_RENAME {\n        STAGE_RENAMED",
    },
    {
        "id": "M05_L3_rdonly_write_capability_bypass",
        "layer": "Layer 3 (fd_table)",
        "description": "Allow write capability on O_RDONLY file descriptors",
        "old": "    access_mode == O_WRONLY || access_mode == O_RDWR",
        "new": "    access_mode <= O_RDWR",
    },
    {
        "id": "M06_L3_exec_cloexec_fd_leak",
        "layer": "Layer 3 (fd_table)",
        "description": "Forget to mask out O_CLOEXEC FDs during execve sweep",
        "old": "    open_mask & (u64::MAX - cloexec_mask)",
        "new": "    open_mask",
    },
    {
        "id": "M07_L3_fd_alloc_skip_fd0",
        "layer": "Layer 3 (fd_table)",
        "description": "Skip FD 0 in fd_alloc_lowest (breaks POSIX lowest-free-FD rule)",
        "old": "    let mut fd: u64 = 0;\n    while fd < 64 {",
        "new": "    let mut fd: u64 = 1;\n    while fd < 64 {",
    },
    {
        "id": "M08_L4_kpti_kernel_frame_bypass",
        "layer": "Layer 4 (mm_vma)",
        "description": "Drop !is_kernel_frame check in mm_user_access_allowed (breaks KPTI isolation)",
        "old": "    !is_kernel_frame\n        && present\n        && user",
        "new": "    present\n        && user",
    },
    {
        "id": "M09_L4_mprotect_wx_bypass",
        "layer": "Layer 4 (mm_vma)",
        "description": "Drop !(new_write && new_exec) in mm_mprotect_admits (allows W+X mapping)",
        "old": "    !is_kernel_vma && !(new_write && new_exec)",
        "new": "    !is_kernel_vma",
    },
    {
        "id": "M10_L4_cow_fork_keeps_write_bit",
        "layer": "Layer 4 (mm_vma)",
        "description": "Fail to strip PTE_WRITE on fork() (silently aliases writable private pages)",
        "old": "    if (parent_pte / PTE_WRITE) % 2 == 1 {\n        parent_pte - PTE_WRITE",
        "new": "    if (parent_pte / PTE_WRITE) % 2 == 1 {\n        parent_pte",
    },
    {
        "id": "M11_L4_cow_fault_refcount_leak",
        "layer": "Layer 4 (mm_vma)",
        "description": "Forget to decrement old frame refcount on CoW allocation (frame leak)",
        "old": "    if frame_refcount > 1 && free_frames > 0 {\n        frame_refcount - 1",
        "new": "    if frame_refcount > 1 && free_frames > 0 {\n        frame_refcount",
    },
    {
        "id": "M12_L5_reap_running_process",
        "layer": "Layer 5 (proc_sched)",
        "description": "Allow waitpid to reap a PROC_RUNNING process instead of only PROC_ZOMBIE",
        "old": "    child_state == PROC_ZOMBIE && caller_pid > 0 && child_ppid == caller_pid",
        "new": "    (child_state == PROC_ZOMBIE || child_state == PROC_RUNNING) && caller_pid > 0 && child_ppid == caller_pid",
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    orig_bytes = open(KERNEL_RT, "rb").read()
    orig_text = orig_bytes.decode("utf-8")
    orig_sha = sha256_bytes(orig_bytes)

    env = os.environ.copy()
    env["PATH"] = f"{KIT}:{KIT}/bin:" + env.get("PATH", "")
    env["TMPDIR"] = os.path.join(ROOT, "tmp")

    results = []
    rejected = 0
    try:
        for m in MUTANTS:
            assert m["old"] in orig_text, f"Target pattern missing for {m['id']}"
            assert orig_text.count(m["old"]) == 1, f"Target pattern not unique for {m['id']}"
            mutated = orig_text.replace(m["old"], m["new"], 1)
            with open(KERNEL_RT, "w", encoding="utf-8") as f:
                f.write(mutated)
            t0 = time.time()
            proc = subprocess.run(
                ["cargo-rattle", "prove", "--offline", "-j", "2"],
                cwd=PKG,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            dt = round(time.time() - t0, 2)
            was_rejected = proc.returncode != 0
            if was_rejected:
                rejected += 1
            first_err = ""
            for line in proc.stdout.splitlines():
                if "error:" in line:
                    first_err = line.strip()
                    break
            results.append(
                {
                    "id": m["id"],
                    "layer": m["layer"],
                    "description": m["description"],
                    "rc": proc.returncode,
                    "rejected": was_rejected,
                    "elapsed_sec": dt,
                    "first_error": first_err,
                }
            )
            print(
                f"[{m['id']}] rc={proc.returncode} rejected={was_rejected} ({dt}s) :: {first_err}",
                flush=True,
            )
            with open(KERNEL_RT, "wb") as f:
                f.write(orig_bytes)
            assert sha256_bytes(open(KERNEL_RT, "rb").read()) == orig_sha
    finally:
        with open(KERNEL_RT, "wb") as f:
            f.write(orig_bytes)
        assert sha256_bytes(open(KERNEL_RT, "rb").read()) == orig_sha

    report = {
        "total_mutants": len(MUTANTS),
        "rejected_count": rejected,
        "all_rejected": rejected == len(MUTANTS),
        "original_kernel_rt_sha256": orig_sha,
        "mutants": results,
    }
    out_path = os.path.join(ROOT, "receipts", "mutants.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSUMMARY: {rejected}/{len(MUTANTS)} mutants rejected by cargo-rattle prove")
    return 0 if report["all_rejected"] else 1


if __name__ == "__main__":
    sys.exit(main())
