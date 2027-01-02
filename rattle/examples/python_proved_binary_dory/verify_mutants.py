#!/usr/bin/env python3
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Adversarial mutant verification for `python_proved_binary_dory`.

Proves that `cargo rattle prove --no-cache` actively rejects 6 distinct semantic
mutations across all Binary Transformer + Binary Looped Dory 4B 2.0 invariants, and
that `cargo rattle pyext --require-proved` refuses any `unsafe extern "C"` export.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent
CARGO_RATTLE = EXAMPLE_DIR.parents[2] / "stack" / "cargo-rattle" / "cargo-rattle"

MUTANTS = [
    (
        "drop_l1_zero_n_guard",
        "    if n == 0u64 {\n        return 1u32;\n    }\n    let alpha: u64 = sum_abs / n;",
        "    let alpha: u64 = if n == 0u64 { 0u64 } else { sum_abs / n };",
    ),
    (
        "break_ste_outside_clip",
        "    if abs_w_milli <= bound_milli {\n        *out_grad = grad_mag;\n    } else {\n        *out_grad = 0u32;\n    }",
        "    if abs_w_milli <= bound_milli {\n        *out_grad = grad_mag;\n    } else {\n        *out_grad = grad_mag;\n    }",
    ),
    (
        "break_symlog4_upper_saturation",
        "        if rank < 15u32 { rank + 1u32 } else { 15u32 }",
        "        rank + 1u32",
    ),
    (
        "break_hysteresis_below_tau_reset",
        "    if snr_milli < tau_milli {\n        *out_flip = 0u32;\n        *out_count = 0u32;",
        "    if snr_milli < tau_milli {\n        *out_flip = 0u32;\n        *out_count = count;",
    ),
    (
        "admit_unstable_q1_0_rho_ge_1",
        "    if rho_milli >= 1000u32\n        || eps_bin_milli > 100000u32",
        "    if rho_milli > 1000u32\n        || eps_bin_milli > 100000u32",
    ),
    (
        "admit_unstable_gdp_beta_gt_2",
        "    if beta_milli > 2000u32 {\n        return 1u32;\n    }",
        "    if beta_milli > 2500u32 {\n        return 1u32;\n    }",
    ),
]


def main() -> int:
    src_orig = (EXAMPLE_DIR / "src" / "lib.rt").read_text(encoding="utf-8")
    results = []
    for name, old, new in MUTANTS:
        assert old in src_orig, f"mutant pattern not found for {name}"
        with tempfile.TemporaryDirectory(prefix=f"rattle_bd_mut_{name}_") as tmp:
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

    with tempfile.TemporaryDirectory(prefix="rattle_bd_unsafe_gate_") as tmp:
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
