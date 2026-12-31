#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify LoopUncollapsePolicy.antt with zero axioms/holes and reject 8 negative control mutants."""
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANTT = "/mnt/jetson-ssd/Jetson-Storage/Builds/rattle-antt/release/antt"
LIB = Path("/home/a/rattle/antt/lib").resolve(strict=True)
SRC = HERE / "LoopUncollapsePolicy.antt"

MUTANTS = [
    (
        "admit_forbidden_per_token_hinge",
        "pub thm_per_token_hinge_forbidden : validMonoMode 1 ≡ false",
        "pub thm_per_token_hinge_forbidden : validMonoMode 1 ≡ true",
    ),
    (
        "allow_zero_gate_collapse",
        "0 < gMin → gMin ≤ gMax →\n    0 < uncollapseClampGate",
        "0 ≤ gMin → gMin ≤ gMax →\n    0 < uncollapseClampGate",
    ),
    (
        "allow_unit_gate_blowup",
        "gMin ≤ gMax → gMax < 1000 →\n    uncollapseClampGate",
        "gMin ≤ gMax → gMax ≤ 1000 →\n    uncollapseClampGate",
    ),
    (
        "keep_downward_momentum_at_floor",
        "pub thm_floor_clears_downward_m : projectedMomentumSign 1 1 ≡ 0",
        "pub thm_floor_clears_downward_m : projectedMomentumSign 1 1 ≡ 1",
    ),
    (
        "drop_upward_escape_momentum_at_floor",
        "pub thm_floor_keeps_upward_m : projectedMomentumSign 1 2 ≡ 2",
        "pub thm_floor_keeps_upward_m : projectedMomentumSign 1 2 ≡ 0",
    ),
    (
        "seq_mono_penalizes_improving_seq",
        "seqMonoWeight true lossK lossRef margin lamScaled ≡ 1000",
        "seqMonoWeight true lossK lossRef margin lamScaled ≡ 1000 + lamScaled",
    ),
    (
        "admit_unsafe_trunk_lr_140",
        "pub thm_lr140_rejected : safeTrunkLr 140 ≡ false",
        "pub thm_lr140_rejected : safeTrunkLr 140 ≡ true",
    ),
    (
        "admit_corrupted_smartmix_v1",
        "pub thm_smartmix_v1_rejected : validCleanSmartMix 1 ≡ false",
        "pub thm_smartmix_v1_rejected : validCleanSmartMix 1 ≡ true",
    ),
]


def run_antt(source: str, report: bool = False):
    with tempfile.TemporaryDirectory(prefix="loop-uncollapse-proof-") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src/Lib.antt").write_text(source, encoding="utf-8")
        cfg = {
            "name": "LoopUncollapsePolicy",
            "src": "src",
            "native-extensions": ["nat"],
            "mounts": {"std": str(LIB), "native": str(LIB / "native")},
        }
        (root / "antt-project.json").write_text(json.dumps(cfg), encoding="utf-8")
        r = subprocess.run(
            [ANTT, "check", "--no-cache", "-j", "2", str(root)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        rep = ""
        if report and r.returncode == 0:
            rr = subprocess.run(
                [ANTT, "report", "--no-cache", str(root)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180,
            )
            rep = rr.stdout
        return r.returncode, r.stdout, rep


def main():
    src = SRC.read_text(encoding="utf-8")
    assert not any(ln.lstrip().startswith("axiom ") for ln in src.splitlines()), "Unexpected axiom"
    rc, out, rep = run_antt(src, report=True)
    print("=== CLEAN CHECK rc =", rc, "===")
    print(out)
    lib_rep = {}
    try:
        rj = json.loads(rep)
        for m in rj.get("modules", []):
            if m.get("library") == "LoopUncollapsePolicy":
                lib_rep = {
                    "name": m["name"],
                    "verdict": m.get("verdict"),
                    "counts": m.get("counts"),
                    "holes": m.get("holes"),
                    "kernel_checked": m.get("kernel_checked"),
                }
    except Exception:
        lib_rep = {"raw_tail": rep[-400:]}
    print("=== LIB REPORT ===", json.dumps(lib_rep))
    assert rc == 0, "Clean proof failed!"

    rejected = {}
    for name, old, new in MUTANTS:
        assert old in src, f"Mutant pattern missing: {name}"
        m_src = src.replace(old, new, 1)
        mrc, mout, _ = run_antt(m_src, report=False)
        assert mrc != 0, f"MUTANT UNEXPECTEDLY PASSED: {name}"
        rejected[name] = {
            "rc": mrc,
            "msg": mout.strip().splitlines()[-1] if mout.strip() else "",
        }
        print(f"  [MUTANT REJECTED] {name}: rc={mrc}")

    receipt = {
        "source": SRC.name,
        "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
        "antt": ANTT,
        "clean_rc": rc,
        "lib_report": lib_rep,
        "mutants_total": len(MUTANTS),
        "mutants_rejected": len(rejected),
        "mutants": rejected,
    }
    (HERE / "proof_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"ALL PASSED: 0 errors, {len(rejected)}/{len(MUTANTS)} negative mutants rejected!")


if __name__ == "__main__":
    main()
