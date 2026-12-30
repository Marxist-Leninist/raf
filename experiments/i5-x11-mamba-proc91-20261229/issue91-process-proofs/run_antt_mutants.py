#!/usr/bin/env python3
"""
Negative Proof Mutant Harness for Issue #91 AnTT Syscall & Two-Phase Refinement Model.
Every mutant deliberately weakens an assumption or restores a known spawn.rt bug, then
verifies that `antt check --no-cache` STRICTLY REJECTS it (non-zero exit code).
"""
import json
import os
import shutil
import subprocess
import sys

TC_ANTT = "/mnt/geth-vol1/agy-rattle-upgrade-20261229/toolchain/preview4-linux/rattle-x86_64-linux/antt"
BASE_DIR = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/issue91-process-proofs/syscall-model"
TMP_ROOT = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/tmp/antt_mutants"
OUT_RECEIPT = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/issue91-process-proofs/antt_mutants_receipt.json"

MUTANTS = {
    "mutant1_old_exit127_breaks_airtight_theorem": {
        "file": "src/TwoPhaseRefinement.antt",
        "find": "trace_wait_obs policy_fixed_signal_death tr ≡ ws_exited code →",
        "replace": "trace_wait_obs policy_old_exit127 tr ≡ ws_exited code →",
        "why": "Old buggy spawn.rt::fail() exits 127 on pipe write failure; EOF+exited(127) no longer implies execve succeeded!",
    },
    "mutant2_drop_above_two_stdout_clobber": {
        "file": "src/TwoPhaseRefinement.antt",
        "find": "pub above_two_binds_stdout :\n    (tbl : FdTable) (s0 s1 s2 id1 : ℕ) (c1 : Bool) →\n    nat_ge3 s1 ≡ true →",
        "replace": "pub above_two_binds_stdout :\n    (tbl : FdTable) (s0 s1 s2 id1 : ℕ) (c1 : Bool) →\n    nat_ge3 s1 ≡ false →",
        "why": "Without above_two (s1 >= 3), dup2(s0, 0) can clobber s1 when s1 == 0!",
    },
    "mutant3_bounded_4096_fallback_leaks_fd": {
        "file": "src/TwoPhaseRefinement.antt",
        "find": "post_execve_fds (step_close_range_3_inf tbl) fd ≡ fd_closed",
        "replace": "post_execve_fds (step_close_range_bounded 4096 tbl) fd ≡ fd_closed",
        "why": "The old <4096 fallback fails to mark fd >= 4096 with FD_CLOEXEC, leaking descriptors across execve!",
    },
    "mutant4_drop_ptrace_isolation_assumption": {
        "file": "src/TwoPhaseRefinement.antt",
        "find": "a.no_ptrace ≡ true →",
        "replace": "a.no_ptrace ≡ false →",
        "why": "Without the explicit no_ptrace assumption, Phase-2 parent memory isolation does NOT hold!",
    },
}


def main():
    os.makedirs(TMP_ROOT, exist_ok=True)
    results = {"mutants_tested": len(MUTANTS), "mutants_rejected": 0, "cases": {}}
    all_rejected = True
    for name, spec in MUTANTS.items():
        mdir = os.path.join(TMP_ROOT, name)
        if os.path.exists(mdir):
            shutil.rmtree(mdir)
        shutil.copytree(BASE_DIR, mdir)
        target = os.path.join(mdir, spec["file"])
        src = open(target).read()
        assert spec["find"] in src, f"Pattern missing for {name}"
        open(target, "w").write(src.replace(spec["find"], spec["replace"], 1))
        proc = subprocess.run(
            [TC_ANTT, "check", "--no-cache", os.path.join(mdir, "src/TwoPhaseRefinement.antt")],
            capture_output=True,
            text=True,
        )
        rejected = proc.returncode != 0
        if rejected:
            results["mutants_rejected"] += 1
        else:
            all_rejected = False
        first_err = next((ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if "rejected" in ln or "TypeMismatch" in ln or "Error" in ln or "error" in ln), "")
        results["cases"][name] = {
            "rejected": rejected,
            "exit_code": proc.returncode,
            "why": spec["why"],
            "diagnostic": first_err[:240],
        }
        print(f"[{'REJECTED-OK' if rejected else 'UNEXPECTED-PASS'}] {name}: rc={proc.returncode} | {first_err[:120]}")
        shutil.rmtree(mdir)

    with open(OUT_RECEIPT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"MUTANT SUMMARY: {results['mutants_rejected']}/{results['mutants_tested']} rejected -> {OUT_RECEIPT}")
    sys.exit(0 if all_rejected else 1)


if __name__ == "__main__":
    main()
