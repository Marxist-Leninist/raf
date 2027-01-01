#!/usr/bin/env python3
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Negative-control mutant verification for `python_proved_loopgate`.

Plants 6 concrete semantic bugs into `src/lib.rt` and verifies that `cargo rattle prove --no-cache`
rejects EVERY SINGLE ONE (6/6), and also verifies that `cargo rattle pyext --require-proved`
refuses an `unsafe extern "C"` export.
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


EXAMPLE_DIR = Path(__file__).resolve().parent
CARGO_RATTLE = EXAMPLE_DIR.parents[2] / "stack" / "cargo-rattle" / "cargo-rattle"

MUTANTS = [
    (
        "drop_gate_floor_guard",
        "    if g_min == 0u32 || g_max < g_min || g_max >= 1000u32 || s > 1000u32 {",
        "    if g_max < g_min || g_max >= 1000u32 || s > 1000u32 {",
    ),
    (
        "zero_out_interior_deriv",
        "    let d: u64 = (span * s64) * rem;",
        "    let d: u64 = 0u64;",
    ),
    (
        "flip_anti_collapse_margin",
        "    if collapse < restore {\n        *out_margin = restore - collapse;",
        "    if collapse < restore {\n        *out_margin = 0u64;",
    ),
    (
        "break_barrier_midpoint_zero",
        "    *out_abs = bounded;",
        "    *out_abs = lam;",
    ),
    (
        "keep_floor_downward_latch",
        "    if boundary == 1u32 {\n        if m_dir == 1u32 { 0u32 } else { m_dir }",
        "    if boundary == 1u32 {\n        m_dir",
    ),
    (
        "drop_elr_exit_bound",
        "        || exit_milli > 1000u32\n        || alpha_sub_milli > 1000u32",
        "        || exit_milli > 2000u32\n        || alpha_sub_milli > 1000u32",
    ),
]


def main() -> int:
    src_orig = (EXAMPLE_DIR / "src" / "lib.rt").read_text(encoding="utf-8")
    results = []
    for name, old, new in MUTANTS:
        assert old in src_orig, f"mutant pattern not found for {name}"
        with tempfile.TemporaryDirectory(prefix=f"rattle_lg_mut_{name}_") as tmp:
            work = Path(tmp) / "pkg"
            shutil.copytree(EXAMPLE_DIR, work, ignore=shutil.ignore_patterns("target", "__pycache__"))
            (work / "src" / "lib.rt").write_text(src_orig.replace(old, new, 1), encoding="utf-8")
            pr = subprocess.run(
                [sys.executable, "-B", str(CARGO_RATTLE), "prove", "--no-cache", "--message-format", "json"],
                cwd=str(work), capture_output=True, text=True,
            )
            rejected = pr.returncode != 0
            reason = ""
            for line in pr.stdout.splitlines():
                if '"broken_by"' in line or '"verdict"' in line:
                    reason = line[:220]
            results.append({"mutant": name, "rejected": rejected, "rc": pr.returncode, "excerpt": reason})
            if not rejected:
                raise RuntimeError(f"CRITICAL: mutant {name} was NOT rejected by cargo rattle prove!")

    # Verify `--require-proved` refuses an `unsafe extern "C"` export
    with tempfile.TemporaryDirectory(prefix="rattle_lg_unsafe_gate_") as tmp:
        work = Path(tmp) / "pkg"
        shutil.copytree(EXAMPLE_DIR, work, ignore=shutil.ignore_patterns("target", "__pycache__"))
        unsafe_fn = '\n#[total]\n#[unsafe(no_mangle)]\npub unsafe extern "C" fn bad_unsafe(x: u64) -> u64 ensures { result ≡ x } { x }\n'
        (work / "src" / "lib.rt").write_text(src_orig + unsafe_fn, encoding="utf-8")
        ur = subprocess.run(
            [sys.executable, "-B", str(CARGO_RATTLE), "pyext", "--require-proved", "--emit-only"],
            cwd=str(work), capture_output=True, text=True,
        )
        unsafe_rejected = (ur.returncode != 0) and ("unsafe" in (ur.stderr + ur.stdout).lower())
        if not unsafe_rejected:
            raise RuntimeError(f"--require-proved did not reject unsafe export: rc={ur.returncode}\n{ur.stderr}")

    receipt = {
        "ok": True,
        "mutants_rejected": sum(1 for r in results if r["rejected"]),
        "mutants_total": len(results),
        "require_proved_rejected_unsafe": unsafe_rejected,
        "mutants": results,
    }
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
