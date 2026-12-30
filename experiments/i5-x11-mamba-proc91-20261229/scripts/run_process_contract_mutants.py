#!/usr/bin/env python3
"""Negative Proof Mutant Harness for Pure-Rattle `process_contract_91` (Issue #91)."""
import json
import os
import shutil
import subprocess
import sys

CARGO_RATTLE = "/mnt/geth-vol1/agy-rattle-upgrade-20261229/toolchain/preview4-linux/rattle-x86_64-linux/cargo-rattle"
BASE_DIR = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/issue91-process-proofs/process-contract"
TMP_ROOT = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/tmp/proc_mutants"
OUT_RECEIPT = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/issue91-process-proofs/process_contract_mutants_receipt.json"

MUTANTS = {
    "mutant1_allow_fd2_clobber": {
        "find": "fd == NO_STREAM || fd >= 3",
        "replace": "fd == NO_STREAM || fd >= 2",
        "why": "Allowing fd=2 breaks above_two non-clobbering invariant!",
    },
    "mutant2_misclassify_pipe_short_as_exec_ok": {
        "find": "    } else {\n        OUTCOME_PROTOCOL_INVALID\n    }",
        "replace": "    } else {\n        OUTCOME_EXEC_SUCCEEDED_EXITED\n    }",
        "why": "Treating partial error-pipe read (1..3 bytes) as exec success violates exec_ok_iff!",
    },
    "mutant3_skip_nul_check": {
        "find": "        if bytes[i] == 0 {\n            return false;\n        }",
        "replace": "        if bytes[i] == 1 {\n            return false;\n        }",
        "why": "Skipping NUL byte check violates nul_free_iff!",
    },
}


def main():
    os.makedirs(TMP_ROOT, exist_ok=True)
    env = os.environ.copy()
    env["TMPDIR"] = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/tmp"
    results = {"mutants_tested": len(MUTANTS), "mutants_rejected": 0, "cases": {}}
    all_rejected = True
    for name, spec in MUTANTS.items():
        mdir = os.path.join(TMP_ROOT, name)
        if os.path.exists(mdir):
            shutil.rmtree(mdir)
        shutil.copytree(BASE_DIR, mdir, ignore=shutil.ignore_patterns("target"))
        target = os.path.join(mdir, "src/main.rt")
        src = open(target).read()
        assert spec["find"] in src, f"Pattern missing for {name}"
        open(target, "w").write(src.replace(spec["find"], spec["replace"], 1))
        proc = subprocess.run(
            [CARGO_RATTLE, "prove", "--offline", "--no-cache"],
            cwd=mdir,
            env=env,
            capture_output=True,
            text=True,
        )
        rejected = proc.returncode != 0
        if rejected:
            results["mutants_rejected"] += 1
        else:
            all_rejected = False
        diag = next(
            (ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if "error:" in ln or "open goal" in ln or "failed" in ln),
            "",
        )
        results["cases"][name] = {"rejected": rejected, "exit_code": proc.returncode, "why": spec["why"], "diagnostic": diag[:240]}
        print(f"[{'REJECTED-OK' if rejected else 'UNEXPECTED-PASS'}] {name}: rc={proc.returncode} | {diag[:120]}", flush=True)
        shutil.rmtree(mdir)
    with open(OUT_RECEIPT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"PROC91 MUTANT SUMMARY: {results['mutants_rejected']}/{results['mutants_tested']} rejected -> {OUT_RECEIPT}")
    sys.exit(0 if all_rejected else 1)


if __name__ == "__main__":
    main()
