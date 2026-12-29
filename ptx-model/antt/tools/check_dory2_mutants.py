#!/usr/bin/env python3
"""Negative-control mutant suite for ptx-model/antt Dory 2.0 proofs.

Verifies that:
  1. Clean ptx-model/antt passes `antt check --no-cache src` with 0 rejected, 0 holes.
  2. Each semantic/bounds mutant is REJECTED by `antt check --no-cache`.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ANTT_BIN = os.environ.get("ANTT_BIN", "/home/a/SSD/Builds/rattle-antt/release/antt")
PROJ_DIR = Path(__file__).resolve().parent.parent

MUTANTS = [
    (
        "wrong_fused_norm_output",
        "src/Dory2Opt.antt",
        "fusedExpectedMem = [ 2, 3, 4, 9, 12, 15, 1, 7, 15, 19, 43, 75, 999 ]",
        "fusedExpectedMem = [ 2, 3, 4, 9, 12, 15, 1, 7, 15, 19, 43, 76, 999 ]",
    ),
    (
        "q5k_oob_offset_49",
        "src/Dory2Opt.antt",
        "let qsOff = 48 + lane * 4 in",
        "let qsOff = 49 + lane * 4 in",
    ),
    (
        "q4k_oob_stride_5",
        "src/Dory2Opt.antt",
        "let qsOff = 16 + lane * 4 in",
        "let qsOff = 16 + lane * 5 in",
    ),
    (
        "cond_cache_accepts_oob_loop",
        "src/Dory2Opt.antt",
        "cond (ltb k nLoops && ltb layer nLayers) (some (k * nLayers + layer)) none",
        "cond (leb k nLoops && ltb layer nLayers) (some (k * nLayers + layer)) none",
    ),
]


def run_check(cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [ANTT_BIN, "check", "--no-cache", "src"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=60,
    )


def main() -> int:
    print(f"Using AnTT: {ANTT_BIN}")
    print(f"Checking clean project: {PROJ_DIR}")
    clean = run_check(PROJ_DIR)
    combined = (clean.stdout + "\n" + clean.stderr).strip()
    print(combined)
    if clean.returncode != 0 or "0 rejected, 0 with holes" not in combined or "warning:" in combined:
        print("FAIL: clean check did not pass cleanly!", file=sys.stderr)
        return 1
    print("PASS: clean ptx-model/antt verified with 0 rejected, 0 holes, 0 warnings.")

    # Resolve absolute paths to std/native mounts for isolated tmp copies
    cfg = PROJ_DIR / "antt-project.json"
    import json
    meta = json.loads(cfg.read_text(encoding="utf-8"))
    resolved_mounts = {k: str((PROJ_DIR / v).resolve()) for k, v in meta["mounts"].items()}

    for name, rel_path, old, new in MUTANTS:
        with tempfile.TemporaryDirectory(prefix=f"antt-mutant-{name}-") as td:
            dst = Path(td) / "antt"
            shutil.copytree(PROJ_DIR / "src", dst / "src")
            meta_copy = dict(meta)
            meta_copy["mounts"] = resolved_mounts
            (dst / "antt-project.json").write_text(json.dumps(meta_copy, indent=2), encoding="utf-8")
            target = dst / rel_path
            txt = target.read_text(encoding="utf-8")
            assert old in txt, f"pattern not found for mutant {name}"
            target.write_text(txt.replace(old, new, 1), encoding="utf-8")
            res = run_check(dst)
            if res.returncode == 0:
                print(f"FAIL: mutant '{name}' was unexpectedly ACCEPTED!", file=sys.stderr)
                return 1
            first_err = (res.stdout + "\n" + res.stderr).strip().splitlines()
            summary = next((l for l in first_err if "rejected" in l or "error" in l.lower() or "mismatch" in l.lower()), first_err[-1] if first_err else "rejected")
            print(f"PASS (rejected mutant '{name}'): rc={res.returncode} | {summary[:140]}")

    print(f"ALL CHECKS PASSED: 1 clean + {len(MUTANTS)} negative mutants rejected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
