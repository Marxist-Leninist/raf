#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Negative-control mutant verification for `python_proved_lrgov`.

Plugs 5 concrete bugs into `src/lib.rt` and verifies that `cargo rattle prove --no-cache`
rejects EVERY SINGLE ONE (5/5), and also verifies that `cargo rattle pyext --require-proved`
refuses an `unsafe extern "C"` export.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


EXAMPLE_DIR = Path(__file__).resolve().parent
CARGO_RATTLE = EXAMPLE_DIR.parents[2] / "stack" / "cargo-rattle" / "cargo-rattle"

MUTANTS = [
    (
        "drop_spike_brake",
        "    let eff_up: u64 = if loss_spike != 0u32 {\n        if prev_lr < up_cap { prev_lr } else { up_cap }\n    } else {\n        up_cap\n    };",
        "    let eff_up: u64 = up_cap;",
    ),
    (
        "swap_floor_cap_in_clamp",
        "    } else if x < lo {\n        lo",
        "    } else if x < lo {\n        hi",
    ),
    (
        "allow_mid_accum_hotload",
        "    if micro != 0u32 {\n        return 0u32;\n    }",
        "    if micro == 999999u32 {\n        return 0u32;\n    }",
    ),
    (
        "self_lock_manual_mode",
        "    if mode > 1u32 {\n        return 0u32;\n    }",
        "    if mode != 1u32 {\n        return 0u32;\n    }",
    ),
    (
        "broken_disjoint_overlap",
        "    if a_end <= b_start || b_end <= a_start {",
        "    if a_start <= b_start || b_end <= a_start {",
    ),
]


def main() -> int:
    src_orig = (EXAMPLE_DIR / "src" / "lib.rt").read_text(encoding="utf-8")
    results = []
    for name, old, new in MUTANTS:
        assert old in src_orig, f"mutant pattern not found for {name}"
        with tempfile.TemporaryDirectory(prefix=f"rattle_mut_{name}_") as tmp:
            work = Path(tmp) / "pkg"
            shutil.copytree(EXAMPLE_DIR, work, ignore=shutil.ignore_patterns("target", "__pycache__"))
            (work / "src" / "lib.rt").write_text(src_orig.replace(old, new, 1), encoding="utf-8")
            pr = subprocess.run(
                [sys.executable, str(CARGO_RATTLE), "prove", "--no-cache", "--message-format", "json"],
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

    # Also verify `--require-proved` refuses an `unsafe extern "C"` export
    with tempfile.TemporaryDirectory(prefix="rattle_unsafe_gate_") as tmp:
        work = Path(tmp) / "pkg"
        shutil.copytree(EXAMPLE_DIR, work, ignore=shutil.ignore_patterns("target", "__pycache__"))
        unsafe_fn = '\n#[total]\n#[unsafe(no_mangle)]\npub unsafe extern "C" fn bad_unsafe(x: u64) -> u64 ensures { result ≡ x } { x }\n'
        (work / "src" / "lib.rt").write_text(src_orig + unsafe_fn, encoding="utf-8")
        ur = subprocess.run(
            [sys.executable, str(CARGO_RATTLE), "pyext", "--require-proved", "--emit-only"],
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
