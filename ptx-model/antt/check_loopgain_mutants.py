#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify PTXModel.LoopGainRecurrence passes cleanly (0 axioms, 0 holes) and rejects 12 broken mutants."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

MUTANTS = [
    (
        "gate_floor_zero_allows_collapse",
        "pub clamp_nonzero_jacobian_floor : (is_nan : Bool) (x gmin gmax : ℕ) →\n    0 < gmin → gmin ≤ gmax → 0 < clampF32Model is_nan x gmin gmax",
        "pub clamp_nonzero_jacobian_floor : (is_nan : Bool) (x gmin gmax : ℕ) →\n    0 ≤ gmin → gmin ≤ gmax → 0 < clampF32Model is_nan x gmin gmax",
    ),
    (
        "nan_gate_not_sanitized_to_floor",
        "pub smartfast_nan_revived : clampF32Model true 9999 60 650 ≡ 60",
        "pub smartfast_nan_revived : clampF32Model true 9999 60 650 ≡ 9999",
    ),
    (
        "step0_discontinuity_breaks_healthy_gate",
        "pub smartfast_healthy_unchanged : clampF32Model false 120 60 650 ≡ 120",
        "pub smartfast_healthy_unchanged : clampF32Model false 120 60 650 ≡ 60",
    ),
    (
        "convex_residual_allows_unit_gamma",
        "pub clamp_strictly_convex_residual : (is_nan : Bool) (x gmin gmax : ℕ) →\n    gmin ≤ gmax → gmax < 1000 → 0 < 1000 - clampF32Model is_nan x gmin gmax",
        "pub clamp_strictly_convex_residual : (is_nan : Bool) (x gmin gmax : ℕ) →\n    gmin ≤ gmax → gmax ≤ 1000 → 0 < 1000 - clampF32Model is_nan x gmin gmax",
    ),
    (
        "dblock_1pass_claims_slot1_covered",
        "pub dblock_1pass_orphans_slot1 : fast2CoversSlot 1 1 ≡ false",
        "pub dblock_1pass_orphans_slot1 : fast2CoversSlot 1 1 ≡ true",
    ),
    (
        "dblock_1pass_claims_slot3_covered",
        "pub dblock_1pass_orphans_slot3 : fast2CoversSlot 3 1 ≡ false",
        "pub dblock_1pass_orphans_slot3 : fast2CoversSlot 3 1 ≡ true",
    ),
    (
        "no_k6_claims_slot4_covered",
        "pub no_k6_orphans_slot4 : (slotTrained 4 2 2 || slotTrained 4 4 2) ≡ false",
        "pub no_k6_orphans_slot4 : (slotTrained 4 2 2 || slotTrained 4 4 2) ≡ true",
    ),
    (
        "bptt2_claims_1_live_pass",
        "pub bptt2_live_passes_bounded : (k : ℕ) → livePasses k 2 ≤ 2",
        "pub bptt2_live_passes_bounded : (k : ℕ) → livePasses k 2 ≤ 1",
    ),
    (
        "ignore_index_leaks_nonzero_weight",
        "pub ignore_index_zero_weight : (bw mw nll ref_nll margin : ℕ) →\n    effTokenWeight false bw mw nll ref_nll margin ≡ 0",
        "pub ignore_index_zero_weight : (bw mw nll ref_nll margin : ℕ) →\n    effTokenWeight false bw mw nll ref_nll margin ≡ bw",
    ),
    (
        "degraded_deep_boost_missing_mw_pos",
        "pub degraded_deep_gets_boost : (bw mw nll ref_nll margin : ℕ) →\n    0 < mw → ref_nll < nll + margin →",
        "pub degraded_deep_gets_boost : (bw mw nll ref_nll margin : ℕ) →\n    0 ≤ mw → ref_nll < nll + margin →",
    ),
    (
        "pretrain_allows_frozen_sat_kref",
        "pub pretrain_forces_kref_zero : (req : ℕ) → effectiveKRef true req ≡ 0",
        "pub pretrain_forces_kref_zero : (req : ℕ) → effectiveKRef true req ≡ req",
    ),
    (
        "cold_staging_leaks_when_warm_exists",
        "pub cold_staging_excluded_when_warm_exists : (h : ℕ) → 0 < h →\n    backendEligible true true false h ≡ false",
        "pub cold_staging_excluded_when_warm_exists : (h : ℕ) → 0 < h →\n    backendEligible true true false h ≡ true",
    ),
]


def find_antt() -> str:
    env = os.environ.get("ANTT")
    if env and Path(env).is_file():
        return env
    for cand in (
        shutil.which("antt"),
        "/home/a/SSD/Builds/rattle-antt/release/antt",
        "/mnt/geth-vol1/agy-rattle-upgrade-20261229/toolchain/preview4-linux/rattle-x86_64-linux/antt",
        "/usr/local/bin/antt",
    ):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("could not locate `antt` binary; set $ANTT")


def run_check(antt: str, proj: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [antt, "check", "--no-cache", "-j", "1", str(proj)],
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> int:
    antt = find_antt()
    target_src = HERE / "src/LoopGainRecurrence.antt"
    src_text = target_src.read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*(?:pub\s+)?(?:axiom|postulate)\b", src_text):
        raise SystemExit("LoopGainRecurrence.antt must have 0 axioms")

    clean = run_check(antt, HERE)
    if clean.returncode != 0:
        sys.stderr.write(clean.stdout + clean.stderr)
        raise SystemExit(f"clean LoopGainRecurrence check failed (rc={clean.returncode})")
    combined = clean.stdout + clean.stderr
    if "0 rejected, 0 with holes" not in combined or "LoopGainRecurrence.antt:" not in combined:
        raise SystemExit("unexpected clean check output:\n" + combined[-1200:])

    decl_line = ""
    for line in combined.splitlines():
        if "LoopGainRecurrence.antt:" in line:
            decl_line = line.strip()
            print("[CLEAN]", decl_line)

    # Also verify antt report reports 0 axioms on every declaration
    rep = subprocess.run(
        [antt, "report", "--no-cache", str(HERE)],
        capture_output=True,
        text=True,
        check=False,
    )
    if rep.returncode != 0:
        sys.stderr.write(rep.stdout + rep.stderr)
        raise SystemExit(f"antt report failed (rc={rep.returncode})")
    for line in (rep.stdout + rep.stderr).splitlines():
        if "axioms:" in line and "axioms: none" not in line and "axioms: 0" not in line:
            raise SystemExit("unexpected axiom in report: " + line)

    rejected = []
    for name, needle, replacement in MUTANTS:
        assert src_text.count(needle) == 1, f"mutant needle missing or ambiguous: {name}"
        with tempfile.TemporaryDirectory(prefix=f"loopgain_mut_{name}_") as td:
            tmp_root = Path(td)
            tmp_proj = tmp_root / "ptx-model/antt"
            shutil.copytree(HERE, tmp_proj)
            os.symlink(REPO / "antt", tmp_root / "antt")
            (tmp_proj / "src/LoopGainRecurrence.antt").write_text(
                src_text.replace(needle, replacement, 1), encoding="utf-8"
            )
            res = run_check(antt, tmp_proj)
            if res.returncode == 0:
                raise SystemExit(f"MUTANT ESCAPED: {name}")
            rejected.append(name)
            print(f"[MUTANT REJECTED {len(rejected)}/{len(MUTANTS)}] {name} (rc={res.returncode})")

    summary = {
        "status": "PASS",
        "axioms": 0,
        "holes": 0,
        "clean_line": decl_line,
        "mutants_rejected": len(rejected),
        "mutants_total": len(MUTANTS),
        "rejected_names": rejected,
        "source_sha256": hashlib.sha256(src_text.encode("utf-8")).hexdigest(),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
