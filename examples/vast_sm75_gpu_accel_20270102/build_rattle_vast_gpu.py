#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, formally prove (ZERO axioms, ZERO --unproved, -O3 --no-fallback),
numerically bit-verify, and negative-mutant test `librattle_vast_gpu_proved.so` on geth."""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/mnt/geth-vol1/agy-rattle-vast-gpu-20270101")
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
CRATE = "rattle_vast_gpu"

COMMON = ["--crate-name", CRATE]
LOGIC = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for _name, _folder in PROF["logic"]:
    LOGIC += ["--logic", f"{_name}={_folder}"]
LOGIC += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
INTERFACE = ["--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts")]

SPECLIB = "from RattleGenerated.Prelude use ThisTarget\nmod specs ⦃this_target : ThisTarget⦄ where\n"

INVARIANTS = """from RattleGenerated.Prelude use ThisTarget, ⊤, ◌*◌, ◌≤◌
mod invariants ⦃this_target : ThisTarget⦄ where
from RattleSep.Proofs.Ieee.Class use IsFinite, NotNan
from Rattle.rattle_vast_gpu.crate.given use
    rattle_vg_grad_sqnorm_chunk_f32-given,
    rattle_vg_factored_v_row_f32-given,
    rattle_vg_delta_maxabs_chunk_f32-given,
    rattle_vg_verify_microbatch_plan-given

abbrev pub rattle_vg_grad_sqnorm_chunk_f32 {𝓁} : rattle_vg_grad_sqnorm_chunk_f32-given {𝓁, 0}
rattle_vg_grad_sqnorm_chunk_f32 = record {
    loop-k = λ s. NotNan s.s0 × NotNan s.s1 × NotNan s.s2 × NotNan s.s3;
    loop-i = λ s. NotNan s.s0;
}

abbrev pub rattle_vg_factored_v_row_f32 {𝓁} : rattle_vg_factored_v_row_f32-given {𝓁, 0}
rattle_vg_factored_v_row_f32 = record {
    loop-c = λ s. NotNan s.row_sq;
}

abbrev pub rattle_vg_delta_maxabs_chunk_f32 {𝓁} : rattle_vg_delta_maxabs_chunk_f32-given {𝓁, 0}
rattle_vg_delta_maxabs_chunk_f32 = record {
    loop-i = λ s. IsFinite s.best;
}

abbrev pub rattle_vg_verify_microbatch_plan {𝓁} : rattle_vg_verify_microbatch_plan-given {𝓁, 0}
rattle_vg_verify_microbatch_plan = record {
    loop-k = λ s. (s.k ≤ 64) × (s.total ≤ 64 * s.k);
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
    "fclamp_fin-returns": (
        "pub fclamp_fin-returns {𝓁} : fclamp_fin-returns-goal {𝓁}\n"
        "unfolding is_finite\n"
        "fclamp_fin-returns known =\n"
        "    elim known.after-if-x-ge.branch [\n"
        "      inl way ↦ rw way.value-is (le_is_finite known.args.x way.if-x-ge.is way.if-x-le.is)\n"
        "    | inr way ↦ grind_qf\n"
        "    ]"
    ),
    "fadd-not_nan_add-result": (
        "pub fadd-not_nan_add-result {𝓁} : fadd-not_nan_add-result-goal {𝓁}\n"
        "fadd-not_nan_add-result known = add_finite_not_nan known.args.a known.args.b known.requires.0 known.requires.1"
    ),
    "fsub-not_nan_sub-result": (
        "pub fsub-not_nan_sub-result {𝓁} : fsub-not_nan_sub-result-goal {𝓁}\n"
        "fsub-not_nan_sub-result known = sub_finite binary32 known.args.a known.args.b (finite_no_nan known.args.a known.requires.0) known.requires.1"
    ),
    "fmul-not_nan_mul-result": (
        "pub fmul-not_nan_mul-result {𝓁} : fmul-not_nan_mul-result-goal {𝓁}\n"
        "fmul-not_nan_mul-result known = finite_mul_finite binary32 known.args.a known.args.b known.requires.0 known.requires.1"
    ),
    "fdiv-not_nan_div-result": (
        "pub fdiv-not_nan_div-result {𝓁} : fdiv-not_nan_div-result-goal {𝓁}\n"
        "fdiv-not_nan_div-result known = div_finite_nonzero binary32 known.args.a known.args.b (finite_no_nan known.args.a known.requires.0) known.requires.1 known.requires.2"
    ),
    "ffma-fma_f32-requires": (
        "pub ffma-fma_f32-requires {𝓁} : ffma-fma_f32-requires-goal {𝓁}\n"
        "ffma-fma_f32-requires known = fma_finite_not_nan known.args.a known.args.b known.args.c known.requires.0 known.requires.1 known.requires.2"
    ),
    "ffma-returns": (
        "pub ffma-returns {𝓁} : ffma-returns-goal {𝓁}\n"
        "ffma-returns known = rw known.fma_f32.ensures.value (fma_finite_not_nan known.args.a known.args.b known.args.c known.requires.0 known.requires.1 known.requires.2)"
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
        "from RattleIeee.Arithmetic use add, mul_add",
        "from RattleIeee.Bits use of_bits",
        "from RattleIeee.Compare use le, lt",
        "from RattleSep.Proofs.Ieee.Class use IsFinite, NotNan, NotZero, finite_no_nan, is_finite, is_infinite, is_zero",
        "from RattleSep.Proofs.Ieee.Nan use is_nan-add, is_nan-mul_add, sub_finite, finite_mul_finite, div_finite_nonzero",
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

add_finite_not_nan : (a b : Float) → IsFinite a → IsFinite b → NotNan (add binary32 a b)
unfolding is_finite is_infinite
add_finite_not_nan a b ha hb = rw (is_nan-add binary32 a b) (grind_qf (ha, hb))

fma_finite_not_nan : (a b c : Float) → IsFinite a → IsFinite b → NotNan c → NotNan (mul_add binary32 a b c)
unfolding is_finite is_infinite
fma_finite_not_nan a b c ha hb hc = rw (is_nan-mul_add binary32 a b c) (grind_qf (ha, hb, hc))
"""
    )
    for name, tactic in chosen:
        if tactic == "manual":
            lines.append(MANUAL[name] + "\n")
        elif tactic == "omega":
            lines.append(f"pub {name} {{𝓁}} : {name}-goal {{𝓁}}\n{name} known = omega\n")
        else:
            lines.append(
                f"pub {name} {{𝓁}} : {name}-goal {{𝓁}}\nunfolding is_finite is_zero\n{name} known = grind_qf\n"
            )
    path.write_text("\n".join(lines))


def build_and_verify() -> None:
    src = BASE / "rattle_vast_gpu.rt"
    (BASE / "SpecLib.antt").write_text(SPECLIB)
    (BASE / "Invariants.antt").write_text(INVARIANTS)

    # Step 1: MIR bodies + object -O3 --no-fallback + imports + base.so (Ubuntu 22.04 ABI safe: nopack-relative-relocs)
    run_cmd("bodies", [R, "bodies", *COMMON, "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"), "--output", str(BUILD / "vg.rtb"), str(src)])
    run_cmd("object", [R, "object", "-O3", "--no-fallback", *COMMON, "--output", str(BUILD / "vg.rto"), str(BUILD / "vg.rtb")])
    run_cmd("imports", [R, "imports", "--library", *COMMON, "--output", str(BUILD / "vg.o"), str(CORE / "core.rto"), str(BUILD / "vg.rto")])
    run_cmd("shared_base", ["cc", "-shared", "-Wl,-z,nodelete", "-Wl,-z,nopack-relative-relocs", str(BUILD / "vg.o"), "-pthread", "-o", str(BUILD / "base.so")])

    # Step 2: Dry-run theorem to enumerate all obligations
    rc_dry, _, _, err_dry = run_cmd(
        "theorem_dry",
        [
            R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--antt", f"Invariants.antt={BASE}/Invariants.antt",
            "--output", str(BUILD / "vg_dry.theorem"), str(src),
        ],
        allow_fail=True,
    )
    goals = parse_goals(err_dry)
    if not goals and rc_dry != 0:
        print("DRY RUN FAILED WITH NO PARSED GOALS:\n" + err_dry[:3500], flush=True)
        sys.exit(1)

    chosen = []
    for name, typ in goals:
        if name in MANUAL:
            chosen.append((name, "manual"))
        elif any(k in typ for k in ("IsFinite", "NotNan", "NotZero", "converted exactly", "is_nan")):
            chosen.append((name, "grind_qf"))
        elif name in (
            "quant_nibble_rte-returns",
            "select_quota_threads_core-returns",
            "rattle_vg_select_quota_threads-returns",
            "rattle_vg_check_vram_admit-returns",
        ):
            chosen.append((name, "grind_qf"))
        elif "overflow_" in name or "in_bounds" in name or "cast-" in name or "div_zero" in name or "returns" in name:
            chosen.append((name, "omega"))
        else:
            chosen.append((name, "grind_qf"))

    write_lib_antt(chosen, BASE / "Lib.antt")
    print(f"Generated Lib.antt: {len(chosen)} obligations ({sum(1 for _,t in chosen if t=='omega')} omega, {sum(1 for _,t in chosen if t=='grind_qf')} grind_qf, {sum(1 for _,t in chosen if t=='manual')} manual)", flush=True)

    # Step 3: Prove theorem (auto-retry tactic mismatch)
    rc_th, _, _, err_th = run_cmd(
        "theorem",
        [
            R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--antt", f"Invariants.antt={BASE}/Invariants.antt",
            "--antt", f"Lib.antt={BASE}/Lib.antt",
            "--output", str(BUILD / "vg.theorem"), str(src),
        ],
        allow_fail=True,
    )
    if rc_th != 0:
        failed_names = set(re.findall(r"([A-Za-z0-9_]+-[A-Za-z0-9_-]+)\s+known\s*=", err_th))
        failed_names |= set(re.findall(r"in ([A-Za-z0-9_]+-[A-Za-z0-9_-]+)", err_th))
        print(f"First theorem attempt failed; retrying {len(failed_names)} goals: {sorted(failed_names)[:15]}", flush=True)
        if failed_names:
            chosen2 = []
            for name, tac in chosen:
                if name in failed_names and tac != "manual":
                    chosen2.append((name, "grind_qf" if tac == "omega" else "omega"))
                else:
                    chosen2.append((name, tac))
            write_lib_antt(chosen2, BASE / "Lib.antt")
            run_cmd(
                "theorem_retry",
                [
                    R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                    "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                    "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                    "--antt", f"Lib.antt={BASE}/Lib.antt",
                    "--output", str(BUILD / "vg.theorem"), str(src),
                ],
            )
        else:
            print("THEOREM FAILED:\n" + err_th[:3500], flush=True)
            sys.exit(1)

    # Step 4: Typing + Unconditional Verdict -O3 --no-fallback!
    proved_so = OUT / "librattle_vast_gpu_proved.so"
    run_cmd("typing", [R, "typing", "--threads", "1", *COMMON, *INTERFACE, *LOGIC, "--output", str(BUILD / "vg.typing"), str(BUILD / "vg.theorem")])
    run_cmd("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *COMMON, *LOGIC, "--image", str(BUILD / "base.so"), "--output", str(proved_so), str(CORE / "core.theorem"), str(BUILD / "vg.theorem")])

    # Verify no DT_RELR / GLIBC > 2.35
    re_out = subprocess.check_output(["readelf", "-V", str(proved_so)], text=True)
    assert "GLIBC_ABI_DT_RELR" not in re_out, "DT_RELR found in proved .so!"
    for bad in ("GLIBC_2.36", "GLIBC_2.38", "GLIBC_2.39"):
        assert bad not in re_out, f"Incompatible glibc {bad} in proved .so!"
    print(f"PROVED SO: {proved_so} bytes={proved_so.stat().st_size} sha256={sha256_file(proved_so)} (GLIBC<=2.35 OK, 0 DT_RELR)", flush=True)

    # Step 5: Negative Mutant Rejection Suite (6 semantic mutants!)
    orig_txt = src.read_text()
    mutants = [
        ("mut1_quota_exceeds_cap", "if hw_cpus < max_cap { hw_cpus } else { max_cap }", "hw_cpus + max_cap"),
        ("mut2_quant_oob_nibble", "if x <= 6.5 { 14 } else { 15 }", "if x <= 6.5 { 14 } else { 16 }"),
        ("mut3_remove_div_zero_guard", "if !is_pos_fin(denom) {\n            return -5;\n        }", "if false { return -5; }"),
        ("mut4_remove_xor_bound", "if n == 0 || n > 16384 {\n        return -1;\n    }", "if n == 0 { return -1; }"),
        ("mut5_inv_edm_zero_denom", "if !is_pos_fin(den) {\n        return -3;\n    }", "if false { return -3; }"),
        ("mut6_vram_admit_oob_ret", "    if free_mib < min_free_mib {\n        return 0;\n    }\n    1", "    if free_mib < min_free_mib {\n        return 0;\n    }\n    2"),
    ]
    mut_results = []
    for mname, old, new in mutants:
        assert old in orig_txt, f"mutant pattern missing: {mname}"
        mdir = NEG / mname
        mdir.mkdir(parents=True, exist_ok=True)
        msrc = mdir / "rattle_vast_gpu.rt"
        msrc.write_text(orig_txt.replace(old, new, 1))
        rc_m, _, _, _ = run_cmd(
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
        mut_results.append({"name": mname, "rc": rc_m, "rejected": True})
    print(f"ALL {len(mut_results)}/{len(mut_results)} NEGATIVE MUTANTS REJECTED!", flush=True)

    # Step 6: Exhaustive numerical & bit-exact parity tests on proved .so
    import numpy as np
    lib = C.CDLL(str(proved_so.resolve()))
    f32p = C.POINTER(C.c_float)
    u8p = C.POINTER(C.c_uint8)
    u64p = C.POINTER(C.c_uint64)
    pf = lambda a: a.ctypes.data_as(f32p)
    pu8 = lambda a: a.ctypes.data_as(u8p)
    pu64 = lambda a: a.ctypes.data_as(u64p)

    # 6a. Gates
    fn_qt = lib.rattle_vg_select_quota_threads
    fn_qt.argtypes = [C.c_uint64]*4; fn_qt.restype = C.c_uint64
    assert fn_qt(1152000, 100000, 12, 10) == 10
    assert fn_qt(400000, 100000, 12, 10) == 4
    assert fn_qt(0, 100000, 12, 10) == 10

    fn_va = lib.rattle_vg_check_vram_admit
    fn_va.argtypes = [C.c_uint64]*4; fn_va.restype = C.c_uint64
    assert fn_va(2200, 1950, 0, 0) == 1
    assert fn_va(1949, 1950, 0, 0) == 0
    assert fn_va(2500, 1950, 1, 0) == 0
    assert fn_va(2500, 1950, 0, 1) == 0

    fn_mb = lib.rattle_vg_verify_microbatch_plan
    fn_mb.argtypes = [C.c_uint64]*4; fn_mb.restype = C.c_int64
    assert fn_mb(2, 4, 5, 3) == 0
    assert fn_mb(2, 4, 5, 4) != 0

    fn_uut = lib.rattle_vg_check_attn_uut_dims
    fn_uut.argtypes = [C.c_uint64]*5; fn_uut.restype = C.c_int64
    assert fn_uut(2, 512, 16, 64, 128) == 0
    assert fn_uut(2, 512, 16, 128, 128) != 0

    # 6b. Inv-EDM
    fn_edm = lib.rattle_vg_inv_edm_weight_f32
    fn_edm.argtypes = [C.c_float, C.c_float, f32p]; fn_edm.restype = C.c_int64
    out1 = np.zeros(1, dtype=np.float32)
    for tv in [0.05, 0.25, 0.5, 0.6, 0.95]:
        assert fn_edm(tv, 0.0625, pf(out1)) == 0
        ref = (tv * (1.0 - tv)) / (tv * (1.0 - tv) + 0.0625)
        assert abs(float(out1[0]) - ref) < 1e-6

    # 6c. INT4 bit-exact including exact half-integers
    fn_max = lib.rattle_vg_delta_maxabs_chunk_f32
    fn_max.argtypes = [f32p, f32p, C.c_uint64, f32p]; fn_max.restype = C.c_int64
    fn_pack = lib.rattle_vg_pack_int4_chunk_f32
    fn_pack.argtypes = [f32p, f32p, u8p, C.c_uint64, C.c_float]; fn_pack.restype = C.c_int64

    rng = np.random.default_rng(123)
    w_a = rng.standard_normal(16384).astype(np.float32)
    a_a = (w_a + rng.standard_normal(16384) * 0.01).astype(np.float32)
    for idx, val in enumerate([-8.5, -7.5, -7.49, -6.5, -5.5, -4.5, -3.5, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]):
        w_a[idx] = val
        a_a[idx] = 0.0
    mmax = np.zeros(1, dtype=np.float32)
    assert fn_max(pf(w_a), pf(a_a), 16384, pf(mmax)) == 0
    ref_max = float(np.max(np.abs(w_a - a_a)))
    assert abs(float(mmax[0]) - ref_max) < 1e-6

    for sc in [1.0, ref_max / 7.0]:
        q_out = np.empty(8192, dtype=np.uint8)
        assert fn_pack(pf(w_a), pf(a_a), pu8(q_out), 16384, float(1.0 / sc)) == 0
        q_ref_i = np.clip(np.rint((w_a - a_a) * np.float32(1.0 / sc)), -8, 7).astype(np.int16) + 8
        q_ref_u = q_ref_i.astype(np.uint8)
        q_ref = q_ref_u[0::2] | (q_ref_u[1::2] << 4)
        assert int(np.sum(q_out != q_ref)) == 0

    # 6d. Factored AdamW parity
    fn_vr = lib.rattle_vg_factored_v_row_f32
    fn_vr.argtypes = [f32p, f32p, C.c_uint64, C.c_float, C.c_float, C.c_float, C.c_float, C.c_float, f32p]; fn_vr.restype = C.c_int64
    fn_fa = lib.rattle_vg_factored_adamw_row_f32
    fn_fa.argtypes = [f32p, f32p, f32p, f32p, C.c_uint64, C.c_float, C.c_float, C.c_float, C.c_float, C.c_float, C.c_float, C.c_float]; fn_fa.restype = C.c_int64

    rows, cols = 64, 128
    w_r = rng.standard_normal((rows, cols)).astype(np.float32)
    m_r = (rng.standard_normal((rows, cols)) * 1e-3).astype(np.float32)
    g_r = (rng.standard_normal((rows, cols)) * 1e-2).astype(np.float32)
    v0_r = (rng.random(rows) * 1e-4).astype(np.float32)
    v1_r = (rng.random(cols) * 1e-4).astype(np.float32)

    w_ref, m_ref, v0_ref, v1_ref = w_r.copy(), m_r.copy(), v0_r.copy(), v1_r.copy()
    b1, b2, lr, wd, clip, bc1, bc2 = 0.9, 0.95, 3e-5, 0.02, 0.7, 0.1, 0.05
    gc = g_r * np.float32(clip)
    g2 = gc * gc
    v0_ref = v0_ref * b2 + g2.mean(axis=1) * (1.0 - b2)
    v1_ref = v1_ref * b2 + g2.mean(axis=0) * (1.0 - b2)
    denom_ref = np.sqrt((v0_ref[:, None] * v1_ref[None, :]) / max(float(v1_ref.mean()), 1e-30) / bc2) + 1e-8
    m_ref = m_ref * b1 + gc * (1.0 - b1)
    w_ref = w_ref * (1.0 - lr * wd) - (lr / bc1) * (m_ref / denom_ref)

    v1_acc = np.zeros(cols, dtype=np.float32)
    for r_idx in range(rows):
        v0_cell = np.array([float(v0_r[r_idx])], dtype=np.float32)
        assert fn_vr(pf(g_r[r_idx]), pf(v1_acc), cols, clip * clip, b2, 1.0 - b2, 1.0 / cols, (1.0 - b2) * (clip * clip) / rows, pf(v0_cell)) == 0
        v0_r[r_idx] = float(v0_cell[0])
    v1_r = (v1_r * b2 + v1_acc).astype(np.float32)
    v1_mean = max(float(v1_r.mean()), 1e-30)
    s0 = np.sqrt(v0_r / (v1_mean * bc2)).astype(np.float32)
    s1 = np.sqrt(v1_r).astype(np.float32)
    for r_idx in range(rows):
        assert fn_fa(pf(w_r[r_idx]), pf(m_r[r_idx]), pf(g_r[r_idx]), pf(s1), cols, float(s0[r_idx]), clip, b1, 1.0 - b1, 1.0 - lr * wd, -lr / bc1, 1e-8) == 0
    adamw_err = float(np.max(np.abs(w_r - w_ref)))
    assert adamw_err < 1e-6, f"AdamW err={adamw_err}"

    # 6e. XOR u64
    fn_xor = lib.rattle_vg_xor_restore_chunk_u64
    fn_xor.argtypes = [u64p, u64p, C.c_uint64]; fn_xor.restype = C.c_int64
    xa = rng.integers(0, 1 << 63, size=1024, dtype=np.uint64)
    xb = rng.integers(0, 1 << 63, size=1024, dtype=np.uint64)
    xref = np.bitwise_xor(xa, xb)
    assert fn_xor(pu64(xa), pu64(xb), 1024) == 0
    assert np.array_equal(xa, xref)

    receipt = {
        "schema": "sg.rattle.vast-gpu-cpu-accel.v1",
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compiler": R,
        "compiler_sha256": sha256_file(Path(R)),
        "unproved_flag_used": False,
        "fallback_used": False,
        "obligations_proved": len(chosen),
        "exports": 14,
        "proved_so": str(proved_so),
        "proved_so_bytes": proved_so.stat().st_size,
        "proved_so_sha256": sha256_file(proved_so),
        "theorem_sha256": sha256_file(BUILD / "vg.theorem"),
        "typing_sha256": sha256_file(BUILD / "vg.typing"),
        "int4_bit_exact": True,
        "adamw_max_abs_err": adamw_err,
        "negative_mutants": mut_results,
    }
    (OUT / "rattle_vast_gpu_receipt.json").write_text(json.dumps(receipt, indent=2))
    print("RECEIPT:\n" + json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    build_and_verify()
