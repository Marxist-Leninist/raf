#!/usr/bin/env python3
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify BinaryDoryMath.antt with zero axioms/holes/warnings and reject 20 adversarial mutants."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

MUTANTS = (
    # Family 1: Binary 1-bit projection, Pythagorean, ReLU^2, STE
    ("opt_scale_wrong_dir", "n * optScale1Bit sumAbs n ≤ sumAbs", "sumAbs ≤ n * optScale1Bit sumAbs n"),
    ("pythagorean_drop_gap", "(a + (a + d)) * (a + (a + d)) + d * d ≡ 2 * (a * a + (a + d) * (a + d))",
                             "(a + (a + d)) * (a + (a + d)) ≡ 2 * (a * a + (a + d) * (a + d))"),
    ("relu2_strict_allows_eq", "x < y → relu2Nat true x < relu2Nat true y", "x ≤ y → relu2Nat true x < relu2Nat true y"),
    ("ste_clip_outside_nonzero", "bound < absX → steClipNat g absX bound ≡ 0", "bound < absX → steClipNat g absX bound ≡ g"),
    # Family 2: SYMLOG4 & Soft-SNR-Hyst
    ("symlog4_oob_rank", "r ≤ 15 → symlog4NextRank r dirUp moveOk ≤ 15", "r ≤ 16 → symlog4NextRank r dirUp moveOk ≤ 15"),
    ("symlog4_skip_rank", "r ≤ 15 → symlog4NextRank r dirUp moveOk ≤ r + 1", "r ≤ 15 → symlog4NextRank r dirUp moveOk ≤ r"),
    ("symlog4_flip_7_dn_false", "symlog4IsFlip 7 false true ≡ false", "symlog4IsFlip 7 false true ≡ true"),
    ("soft_snr_drop_end_brake", "softSnrHystProb zBp isFlip true zMinBp zFlipBp slopeBp pMaxBp flipDampBp * 4 ≤ pMaxBp",
                                "softSnrHystProb zBp isFlip true zMinBp zFlipBp slopeBp pMaxBp flipDampBp * 8 ≤ pMaxBp"),
    ("soft_snr_flip_unblocked", "softSnrHystProb 10000 true false 4500 12500 1600 3800 4500 ≡ 0",
                                "softSnrHystProb 10000 true false 4500 12500 1600 3800 4500 ≡ 880"),
    # Family 3: Adafactor variance floor & shrink-only RowNorm
    ("rc_floor_weak_alpha", "100 ≤ alphaBp → rcFloorMaxGain alphaBp ≤ 100", "50 ≤ alphaBp → rcFloorMaxGain alphaBp ≤ 100"),
    ("row_shrink_amplifies", "rowShrinkScale globalRms rowRms ≤ 1000", "rowShrinkScale globalRms rowRms ≤ 500"),
    # Family 4: LCTX static FP16 bound
    ("lctx_bad_pow14_bound", "2048 * 6 < 16384", "2048 * 8 < 16384"),
    # Family 5: Binary Looped Dory 4B 2.0 coherent quantization compounding vs ELR contraction
    ("naive_q1_0_wrong_val", "loopQuantErr 4 1200 100 ≡ 536", "loopQuantErr 4 1200 100 ≡ 400"),
    ("elr_uniform_allows_rho1000", "rho < 1000 → eps * 1000 ≤ B * (1000 - rho) →\n    loopQuantErr K rho eps ≤ B",
                                   "rho ≤ 1000 → eps * 1000 ≤ B * (1000 - rho) →\n    loopQuantErr K rho eps ≤ B"),
    ("elr_4loop_wrong_val", "loopQuantErr 4 700 100 ≡ 253", "loopQuantErr 4 700 100 ≡ 200"),
    # Family 6: Elastic Prelude Anchor & Dory 4B depth
    ("anchor_allows_alpha_gt1000", "a ≤ 1000 → x ≤ B → y ≤ B → convexMix a x y ≤ B",
                                   "a ≤ 1500 → x ≤ B → y ≤ B → convexMix a x y ≤ B"),
    ("dory4b_wrong_k4_depth", "dory4bEffDepth 14 24 14 4 ≡ 124", "dory4bEffDepth 14 24 14 4 ≡ 96"),
    # Family 7: Binary Gated DeltaProduct Householder contraction
    ("gdp_allows_beta_2500", "beta ≤ 2000 → householderEigAbs beta ≤ 1000", "beta ≤ 2500 → householderEigAbs beta ≤ 1000"),
    ("gdp_allows_alpha_1000", "alpha < 1000 → beta ≤ 2000 → writeNorm * 1000 ≤ B * (1000 - alpha) →\n    gdpStateLoop T alpha beta writeNorm ≤ B",
                              "alpha ≤ 1000 → beta ≤ 2000 → writeNorm * 1000 ≤ B * (1000 - alpha) →\n    gdpStateLoop T alpha beta writeNorm ≤ B"),
    # Family 8: 1/K core flip & 1x KV invariance
    ("kv_invariance_allows_k1", "0 < lCore → 2 ≤ K →\n    lastLoopKvLayers lPre lCore lCoda < dory4bEffDepth lPre lCore lCoda K",
                                "0 < lCore → 1 ≤ K →\n    lastLoopKvLayers lPre lCore lCoda < dory4bEffDepth lPre lCore lCoda K"),
)


def check_source(antt: Path, antt_lib: Path, source: str) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="bd_proof_") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src" / "Lib.antt").write_text(source, encoding="utf-8")
        proj = {
            "name": "BinaryDoryMathCheck",
            "src": "src",
            "mounts": {"native": str(antt_lib / "native"), "std": str(antt_lib)},
            "native-extensions": ["nat"],
        }
        (root / "antt-project.json").write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
        p = subprocess.run([str(antt), "check", "--no-cache", str(root)], capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--antt", type=Path, required=True)
    ap.add_argument("--antt-lib", type=Path, default=HERE.parents[2] / "antt" / "lib")
    ap.add_argument("--skip-mutants", action="store_true")
    args = ap.parse_args()

    proof_path = HERE / "proof" / "src" / "Lib.antt"
    source = proof_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in source.splitlines())
    for forbidden in ("postulate", "axiom", "sorry", "admit"):
        if re.search(rf"\b{forbidden}\b", code_only):
            raise SystemExit(f"forbidden keyword {forbidden!r} in proof code")

    rc, out, err = check_source(args.antt, args.antt_lib, source)
    combined = out + "\n" + err
    if rc != 0:
        raise SystemExit(f"positive check failed rc={rc}:\n{combined}")
    if "warning:" in combined.lower():
        raise SystemExit(f"positive check produced warnings:\n{combined}")
    ms = re.findall(r"src/Lib\.antt:\s*(\d+)\s*declaration\(s\)\s*admitted,\s*0 rejected,\s*0 with holes", combined)
    m = ms[-1] if ms else None
    if not m:
        raise SystemExit(f"could not parse admission summary:\n{combined}")
    admitted = int(m)

    mutants_rejected = 0
    if not args.skip_mutants:
        for name, needle, replacement in MUTANTS:
            if needle not in source:
                raise SystemExit(f"mutant `{name}` needle not found")
            mutated = source.replace(needle, replacement, 1)
            mrc, mout, merr = check_source(args.antt, args.antt_lib, mutated)
            if mrc == 0:
                raise SystemExit(f"MUTANT ACCEPTED (PROOF TOO WEAK): {name}\n{mout}\n{merr}")
            mutants_rejected += 1

    receipt = {
        "proof": str(proof_path.relative_to(HERE)),
        "proof_sha256": hashlib.sha256(proof_path.read_bytes()).hexdigest(),
        "admitted": admitted,
        "rejected": 0,
        "holes": 0,
        "axioms": 0,
        "warnings": 0,
        "mutants_tested": 0 if args.skip_mutants else len(MUTANTS),
        "mutants_rejected": mutants_rejected,
        "verdict": "PASS",
    }
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
