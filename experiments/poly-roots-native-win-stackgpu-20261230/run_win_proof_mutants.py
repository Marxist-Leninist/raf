#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""Run 4 negative proof mutants natively on Windows 11 via windows_prove.py."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WS = Path(r"C:\Users\Home\.gemini\antigravity\scratch\poly-roots-native-win-stackgpu-20261230")
SRC_CRATE = WS / "proved_win_core"
WIN_PROVE = Path(r"C:\ML\SG\rattle-ml-public-v2\rattle\bootstrap\windows_prove.py")
RATTLE_EXE = Path(r"C:\ML\SG\rattle-dist-20261229-v2\rattle-windows-x86_64\rattle.exe")
WORK_DIR = Path(r"C:\ML\SG\rattle-win-prove-cache")

MUTANTS = [
    (
        "m1_add_carry_dropped",
        "(wide / 0x1_0000_0000_0000_0000u128) as u64,\n    )\n}\n\n#[total]\npub fn sub_borrow",
        "0u64,\n    )\n}\n\n#[total]\npub fn sub_borrow",
    ),
    (
        "m2_mul_u64_wide_dropped_carry",
        "let carry_hi = (mid1 / base) + (p1 / base) + (p2 / base);",
        "let carry_hi = (p1 / base) + (p2 / base);",
    ),
    (
        "m3_gpu_coord_domain_off_by_one",
        "if mag <= 4611686018427387903u64 { 1 } else { 0 }",
        "if mag <= 4611686018427387904u64 { 1 } else { 0 }",
    ),
    (
        "m4_gpu_status_silent_bypass_overflow",
        "if in_domain != 1 {\n        return 2;\n    }",
        "if in_domain != 1 {\n        return 1;\n    }",
    ),
]


def main() -> int:
    results = []
    with tempfile.TemporaryDirectory(prefix="win_mut_") as td:
        td_path = Path(td)
        for name, needle, repl in MUTANTS:
            m_dir = td_path / name
            shutil.copytree(SRC_CRATE, m_dir)
            main_rt = m_dir / "src" / "main.rt"
            orig = main_rt.read_text(encoding="utf-8").replace("\r\n", "\n")
            if needle not in orig:
                raise RuntimeError(f"Needle not found for mutant {name}")
            mutated = orig.replace(needle, repl, 1)
            main_rt.write_text(mutated, encoding="utf-8", newline="\n")
            verdict = td_path / f"{name}.verdict"
            t0 = time.monotonic()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(WIN_PROVE),
                    "--rattle",
                    str(RATTLE_EXE),
                    "--work-dir",
                    str(WORK_DIR),
                    "--threads",
                    "8",
                    "prove",
                    "--crate",
                    f"poly_win_core={m_dir}",
                    "--output",
                    str(verdict),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            dt = round(time.monotonic() - t0, 2)
            rejected = proc.returncode != 0 and not verdict.exists()
            print(f"[{name}] rc={proc.returncode} rejected={rejected} elapsed={dt}s", flush=True)
            results.append(
                {
                    "mutant": name,
                    "returncode": proc.returncode,
                    "verdict_written": verdict.exists(),
                    "rejected": rejected,
                    "elapsed_s": dt,
                }
            )
            if not rejected:
                print(proc.stdout[-800:])
                print(proc.stderr[-800:])
    out = {
        "total": len(results),
        "rejected": sum(1 for r in results if r["rejected"]),
        "all_rejected": all(r["rejected"] for r in results),
        "results": results,
    }
    (WS / "win-proof-mutants-receipt.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if out["all_rejected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
