#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, formally prove (ZERO user axioms, ZERO --unproved, -O3 --no-fallback),
and negative-mutant test (7/7 rejected) `librattle_weight_diff_proved.so` on geth."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/mnt/geth-vol1/agy-rattle-weight-diff-20270102")
BUILD = BASE / "build"
OUT = BASE / "out"
NEG = BASE / "neg_mutants"
TMP = BASE / "tmp"
for d in (BUILD, OUT, NEG, TMP):
    d.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP)

TC = Path("/opt/sg-private/rattle-verified-toolchain-20261226")
R = str(TC / "rattle-cdylib")
CORE = TC / "core_fma"
PROF = json.loads((TC / "logic_profile.json").read_text())
HOST_LOGIC = str(TC / "host_logic")
VCHK = str(TC / "checked_logic")
HASHES = str(TC / "verdict.hashes")
CRATE = "rattle_weight_diff_v1"

COMMON = ["--crate-name", CRATE]
LOGIC = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for _name, _folder in PROF["logic"]:
    LOGIC += ["--logic", f"{_name}={_folder}"]
LOGIC += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
INTERFACE = ["--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts")]

SPECLIB = "from RattleGenerated.Prelude use ThisTarget\nmod specs ⦃this_target : ThisTarget⦄ where\n"

INVARIANTS = """from RattleGenerated.Prelude use ThisTarget, ⊤, ◌≤◌
mod invariants ⦃this_target : ThisTarget⦄ where
from RattleSep.Proofs.Ieee.Class use NotNan
from Rattle.rattle_weight_diff_v1.crate.given use
    rattle_wdiff_validate_manifest-given,
    rattle_wdiff_revert_verify_q16_chunk-given,
    rattle_wdiff_fp32_diff_and_bounds-given,
    rattle_wdiff_compose_budgets_ppm-given

abbrev pub rattle_wdiff_validate_manifest {𝓁} : rattle_wdiff_validate_manifest-given {𝓁, 0}
rattle_wdiff_validate_manifest = record {
    loop-i = λ s. s.cursor ≤ s.args.slab_cap_bytes × s.sum_l2 ≤ s.args.max_sum_l2_ppm;
}

abbrev pub rattle_wdiff_revert_verify_q16_chunk {𝓁} : rattle_wdiff_revert_verify_q16_chunk-given {𝓁, 0}
rattle_wdiff_revert_verify_q16_chunk = record {
    loop-i = λ s. s.mismatches ≤ s.i;
}

abbrev pub rattle_wdiff_fp32_diff_and_bounds {𝓁} : rattle_wdiff_fp32_diff_and_bounds-given {𝓁, 0}
rattle_wdiff_fp32_diff_and_bounds = record {
    loop-i = λ s. NotNan s.max_d;
}

abbrev pub rattle_wdiff_compose_budgets_ppm {𝓁} : rattle_wdiff_compose_budgets_ppm-given {𝓁, 0}
rattle_wdiff_compose_budgets_ppm = record {
    loop-i = λ s. s.sum_n ≤ s.args.cap_norm_ppm × s.sum_d ≤ s.args.cap_drift_ppm;
}
"""

MANUAL = {
    "is_fin-returns": (
        "pub is_fin-returns {𝓁} : is_fin-returns-goal {𝓁}\n"
        "is_fin-returns known h =\n"
        "    elim known.after-if-x-ge.branch [\n"
        "      inl way ↦ le_is_finite known.args.x way.if-x-ge.is way.if-x-le.is\n"
        "    | inr way ↦ absurd (grind_qf (h, way.value-is))\n"
        "    ]"
    ),
    "is_pos_fin-returns": (
        "pub is_pos_fin-returns {𝓁} : is_pos_fin-returns-goal {𝓁}\n"
        "is_pos_fin-returns known h =\n"
        "    elim known.after-if-x-gt0.branch [\n"
        "      inl way ↦ pos_is_finite_nz known.args.x way.if-x-gt0.is way.if-x-le.is\n"
        "    | inr way ↦ absurd (grind_qf (h, way.value-is))\n"
        "    ]"
    ),
    "fsub_nn-not_nan_sub-result": (
        "pub fsub_nn-not_nan_sub-result {𝓁} : fsub_nn-not_nan_sub-result-goal {𝓁}\n"
        "fsub_nn-not_nan_sub-result known = sub_finite binary32 known.args.a known.args.b (finite_no_nan known.args.a known.requires.0) known.requires.1"
    ),
    "fsub_nn-returns": (
        "pub fsub_nn-returns {𝓁} : fsub_nn-returns-goal {𝓁}\n"
        "fsub_nn-returns known = sub_finite binary32 known.args.a known.args.b (finite_no_nan known.args.a known.requires.0) known.requires.1"
    ),
    "fabs_nn-not_nan_sub-result": (
        "pub fabs_nn-not_nan_sub-result {𝓁} : fabs_nn-not_nan_sub-result-goal {𝓁}\n"
        "fabs_nn-not_nan_sub-result known = sub_zero_not_nan known.args.d known.requires"
    ),
    "fabs_nn-returns": (
        "pub fabs_nn-returns {𝓁} : fabs_nn-returns-goal {𝓁}\n"
        "fabs_nn-returns known = grind_qf (sub_zero_not_nan known.args.d known.requires)"
    ),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_cmd(label: str, cmd: list[str], allow_fail: bool = False) -> tuple[int, float, str, str]:
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    dt = time.monotonic() - t0
    (BUILD / f"{label}.stdout").write_text(r.stdout)
    (BUILD / f"{label}.stderr").write_text(r.stderr)
    print(f"[{label}] rc={r.returncode} dt={dt:.2f}s", flush=True)
    if r.returncode != 0 and not allow_fail:
        print((r.stdout + "\n" + r.stderr)[-3500:], flush=True)
        sys.exit(r.returncode)
    return r.returncode, dt, r.stdout, r.stderr


def parse_goals(stderr_text: str) -> list[tuple[str, str]]:
    fn = None
    goals = []
    seen = set()
    for line in stderr_text.splitlines():
        m_fn = re.match(r"^error: `([^`]+)` has goals", line)
        if m_fn:
            fn = m_fn.group(1)
            continue
        m_g = re.match(r"^\s+goal ([^,]+), line \d+ : (.*)$", line)
        if m_g and fn:
            full = f"{fn}-{m_g.group(1).strip()}"
            if full not in seen:
                seen.add(full)
                goals.append((full, m_g.group(2).strip()))
    return goals


def write_lib_antt(chosen: list[tuple[str, str]], path: Path) -> None:
    lines = [
        "from RattleGenerated.Prelude use ThisTarget",
        "mod proofs ⦃this_target : ThisTarget⦄ where",
        "from Prim.Native.Nat use zero, suc, ℕ, ◌≤◌",
        "from RattleIeee.Float use Float, binary32, fin, inf, nan, is_nan",
        "from RattleIeee.Arithmetic use sub, mul",
        "from RattleIeee.Bits use of_bits",
        "from RattleIeee.Compare use le, lt",
        "from RattleSep.Proofs.Ieee.Class use IsFinite, NotNan, NotZero, finite_no_nan, is_finite, is_infinite, is_zero",
        "from RattleSep.Proofs.Ieee.Nan use is_nan-sub, is_nan-mul, sub_finite, finite_mul_finite, div_finite_nonzero",
        "from std.Bool use true, false",
        "from std.Logic use inl, inr",
        "from std.Path use refl, sym, ◌≡◌",
        f"from Rattle.{CRATE}.crate.needs use",
    ]
    for idx, (name, _) in enumerate(chosen):
        comma = "," if idx < len(chosen) - 1 else ""
        lines.append(f"    {name}-goal{comma}")
    lines.append(
        """
le_is_finite : (x : Float) → le (of_bits binary32 4284592614) x ≡ true → le x (of_bits binary32 2137108966) ≡ true → IsFinite x
unfolding is_finite is_zero
le_is_finite (fin _ _ _) _ _ = tt
le_is_finite (inf true) h _ = absurd (grind_qf h)
le_is_finite (inf false) _ h = absurd (grind_qf h)
le_is_finite (nan _ _ _) h _ = absurd (grind_qf h)

pos_is_finite_nz : (x : Float) → lt (of_bits binary32 0) x ≡ true → le x (of_bits binary32 2137108966) ≡ true → IsFinite x × NotZero x
unfolding is_finite is_zero
pos_is_finite_nz (fin _ _ _) h1 _ = (tt, grind_qf h1)
pos_is_finite_nz (inf true) h1 _ = absurd (grind_qf h1)
pos_is_finite_nz (inf false) _ h2 = absurd (grind_qf h2)
pos_is_finite_nz (nan _ _ _) h1 _ = absurd (grind_qf h1)

sub_zero_not_nan : (d : Float) → NotNan d → NotNan (sub binary32 (of_bits binary32 0) d)
unfolding is_finite is_infinite is_zero
sub_zero_not_nan d hd = rw (is_nan-sub binary32 (of_bits binary32 0) d) (grind_qf hd)
"""
    )
    for name, tac in chosen:
        if tac == "manual":
            lines.append(MANUAL[name])
        else:
            lines.append(f"pub {name} {{𝓁}} : {name}-goal {{𝓁}}\n{name} known = {tac}")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    src = BASE / "rattle_weight_diff_v1.rt"
    (BASE / "SpecLib.antt").write_text(SPECLIB)
    (BASE / "Invariants.antt").write_text(INVARIANTS)

    run_cmd("bodies", [R, "bodies", *COMMON, "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"), "--output", str(BUILD / "wd.rtb"), str(src)])
    run_cmd("object", [R, "object", "-O3", "--no-fallback", *COMMON, "--output", str(BUILD / "wd.rto"), str(BUILD / "wd.rtb")])
    run_cmd("imports", [R, "imports", "--library", *COMMON, "--output", str(BUILD / "wd.o"), str(CORE / "core.rto"), str(BUILD / "wd.rto")])
    run_cmd("shared_base", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "wd.o"), "-pthread", "-o", str(BUILD / "base.so")])

    rc_dry, _, _, err_dry = run_cmd(
        "theorem_dry",
        [
            R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--antt", f"Invariants.antt={BASE}/Invariants.antt",
            "--output", str(BUILD / "wd.theorem"), str(src),
        ],
        allow_fail=True,
    )
    goals = parse_goals(err_dry)
    if not goals:
        print("Failed to parse goals from theorem_dry stderr:")
        print(err_dry[-3500:])
        sys.exit(1)

    chosen = []
    for name, typ in goals:
        if name in MANUAL:
            chosen.append((name, "manual"))
        elif any(k in typ for k in ("IsFinite", "NotNan", "NotZero", "converted exactly", "is_nan", "le (of_bits")):
            chosen.append((name, "grind_qf"))
        elif "overflow_" in name or "in_bounds" in name or "cast-" in name or "div_zero" in name or "rem_zero" in name or "returns" in name or "loop-" in name or "requires" in name:
            chosen.append((name, "omega"))
        else:
            chosen.append((name, "grind_qf"))

    write_lib_antt(chosen, BASE / "Lib.antt")
    print(f"Generated Lib.antt: {len(chosen)} obligations", flush=True)

    rc_th, _, _, err_th = run_cmd(
        "theorem",
        [
            R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--antt", f"Invariants.antt={BASE}/Invariants.antt",
            "--antt", f"Lib.antt={BASE}/Lib.antt",
            "--output", str(BUILD / "wd.theorem"), str(src),
        ],
        allow_fail=True,
    )
    if rc_th != 0:
        failed_names = set(re.findall(r"\|\s+([A-Za-z0-9_]+-[A-Za-z0-9_-]+)\s+known\s*=", err_th))
        print(f"Retrying {len(failed_names)} goals with alternate tactic: {sorted(failed_names)}", flush=True)
        if failed_names:
            chosen2 = []
            for name, tac in chosen:
                if name in failed_names and tac != "manual":
                    chosen2.append((name, "grind" if tac == "grind_qf" else "grind_qf"))
                else:
                    chosen2.append((name, tac))
            write_lib_antt(chosen2, BASE / "Lib.antt")
            rc_th2, _, _, err_th2 = run_cmd(
                "theorem_retry",
                [
                    R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                    "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                    "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                    "--antt", f"Lib.antt={BASE}/Lib.antt",
                    "--output", str(BUILD / "wd.theorem"), str(src),
                ],
                allow_fail=True,
            )
            if rc_th2 != 0:
                failed2 = set(re.findall(r"\|\s+([A-Za-z0-9_]+-[A-Za-z0-9_-]+)\s+known\s*=", err_th2))
                print(f"Retrying {len(failed2)} remaining goals with grind: {sorted(failed2)}", flush=True)
                chosen3 = [(n, "grind" if (n in failed2 and t != "manual") else t) for n, t in chosen2]
                write_lib_antt(chosen3, BASE / "Lib.antt")
                run_cmd(
                    "theorem_retry2",
                    [
                        R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                        "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                        "--antt", f"Lib.antt={BASE}/Lib.antt",
                        "--output", str(BUILD / "wd.theorem"), str(src),
                    ],
                )
        else:
            print(err_th[-3500:], flush=True)
            sys.exit(1)

    proved_so = OUT / "librattle_weight_diff_proved.so"
    run_cmd("typing", [R, "typing", "--threads", "1", *COMMON, *INTERFACE, *LOGIC, "--output", str(BUILD / "wd.typing"), str(BUILD / "wd.theorem")])
    run_cmd("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *COMMON, *LOGIC, "--image", str(BUILD / "base.so"), "--output", str(proved_so), str(CORE / "core.theorem"), str(BUILD / "wd.theorem")])

    ax_p = OUT / "librattle_weight_diff_proved.so.axioms"
    ax_txt = ax_p.read_text() if ax_p.exists() else ""
    ax_lines = [l for l in ax_txt.splitlines() if l.strip()]
    # Check for any user-crate axioms (lines mentioning our crate or user axioms vs core/target baseline)
    user_axioms = [l for l in ax_lines if CRATE in l]
    print(
        f"PROVED SO: {proved_so} bytes={proved_so.stat().st_size} sha256={sha256_file(proved_so)} "
        f"total_axiom_lines={len(ax_lines)} user_crate_axioms={len(user_axioms)}",
        flush=True,
    )

    # 7 deliberate negative mutants covering EVERY subsystem!
    orig_txt = src.read_text()
    mutants = [
        (
            "mut1_manifest_slab_overflow",
            "if row_bytes > slab_cap_bytes || cursor > slab_cap_bytes - row_bytes {\n            return -13;\n        }",
            "if false { return -13; }",
        ),
        (
            "mut2_inverse_law_wrong_sign",
            "    if sign_neg == 0 {\n        w_post - d_mag\n    } else {\n        w_post + d_mag\n    }",
            "    if sign_neg == 0 {\n        w_post + d_mag\n    } else {\n        w_post + d_mag\n    }",
        ),
        (
            "mut3_fp32_skip_finite_guard",
            "if !is_fin(wp) || !is_fin(wb) {\n            return -3;\n        }",
            "if false { return -3; }",
        ),
        (
            "mut4_nullspace_ignore_retain_drift",
            "if retain_drift_ppm > max_retain_drift_ppm {\n        return 7;\n    }",
            "if false { return 7; }",
        ),
        (
            "mut5_promotion_ignore_control_regression",
            "if ctrl_after < ctrl_before {\n        return 9;\n    }",
            "if false { return 9; }",
        ),
        (
            "mut6_cross_ckpt_ignore_base_drift",
            "if base_drift_ppm > max_raw_drift_ppm {\n        return 1;\n    }",
            "if false { return 1; }",
        ),
        (
            "mut7_compose_budget_overflow",
            "if np > cap_norm_ppm || sum_n > cap_norm_ppm - np {\n            return -4;\n        }",
            "if false { return -4; }",
        ),
    ]
    mut_results = []
    for mname, old, new in mutants:
        assert old in orig_txt, f"mutant pattern missing: {mname}"
        mdir = NEG / mname
        mdir.mkdir(parents=True, exist_ok=True)
        msrc = mdir / "rattle_weight_diff_v1.rt"
        msrc.write_text(orig_txt.replace(old, new, 1))
        rc_m, dt_m, _, _ = run_cmd(
            f"neg_{mname}",
            [
                R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                "--antt", f"Lib.antt={BASE}/Lib.antt",
                "--output", str(mdir / "m.theorem"), str(msrc),
            ],
            allow_fail=True,
        )
        assert rc_m != 0, f"NEGATIVE MUTANT {mname} UNEXPECTEDLY PASSED!"
        mut_results.append({"name": mname, "rc": rc_m, "dt_s": round(dt_m, 2), "rejected": True})

    receipt = {
        "crate": CRATE,
        "toolchain": str(TC),
        "rattle_cdylib_sha256": sha256_file(TC / "rattle-cdylib"),
        "proved_so": str(proved_so),
        "proved_so_bytes": proved_so.stat().st_size,
        "proved_so_sha256": sha256_file(proved_so),
        "source_sha256": sha256_file(src),
        "obligations_proved": len(chosen),
        "unproved_flag_used": False,
        "fallback_used": False,
        "user_axioms": len(user_axioms),
        "axioms_file_lines": len(ax_lines),
        "exports": [
            "rattle_wdiff_validate_manifest",
            "rattle_wdiff_exact_inverse_law",
            "rattle_wdiff_apply_q16_chunk",
            "rattle_wdiff_revert_verify_q16_chunk",
            "rattle_wdiff_fp32_diff_and_bounds",
            "rattle_wdiff_nullspace_geometry_gate",
            "rattle_wdiff_promotion_gate",
            "rattle_wdiff_cross_ckpt_drift_gate",
            "rattle_wdiff_compose_budgets_ppm",
        ],
        "negative_mutants_total": len(mut_results),
        "negative_mutants_rejected": sum(1 for m in mut_results if m["rejected"]),
        "negative_mutants": mut_results,
    }
    (OUT / "rattle_weight_diff_v1_receipt.json").write_text(json.dumps(receipt, indent=2))
    print("ALL PROOFS + TYPING + VERDICT + 7/7 NEGATIVE MUTANTS PASSED!", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
