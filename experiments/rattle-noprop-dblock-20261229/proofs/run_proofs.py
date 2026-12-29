#!/usr/bin/env python3
import ctypes, hashlib, json, subprocess, time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-noprop-dblock-rattle-20261229/proof")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = ["--antt", f"Lib.antt={WORK}/Lib.antt", "--antt", f"NoPropDiffusionBlocks.antt={WORK}/NoPropDiffusionBlocks.antt"]

def run(cmd, lbl, allow_fail=False):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.time() - t0, 3)
    print(f"[{lbl}] rc={p.returncode} ({dt}s)", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:", p.stdout[-1500:], flush=True)
        print("STDERR:", p.stderr[-1500:], flush=True)
        raise SystemExit(p.returncode)
    return p, dt

def sha256_file(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rt = WORK / "noprop_dblock_rattle.rt"
    thm = WORK / "noprop_dblock_rattle.theorem"
    typ = WORK / "noprop_dblock_rattle.typing"
    elf = WORK / "noprop_dblock_rattle.elf"
    so = WORK / "libnoprop_dblock_rattle.so"
    c_src = WORK / "noprop_dblock_c.c"
    c_so = WORK / "libnoprop_dblock_c.so"

    _, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "noprop_dblock_rattle",
                     "--library-crates", "core", "--interface", str(CORE / "core.rti"),
                     "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
                     "--output", str(thm), str(rt)], "theorem")
    _, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "noprop_dblock_rattle",
                     "--library-crates", "core", "--interface", str(CORE / "core.rti"),
                     "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
                     "--output", str(typ), str(thm)], "typing")
    _, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1",
                     "--crate-name", "noprop_dblock_rattle", "--library-crates", "core",
                     *logic_args, "--output", str(elf), str(CORE / "core.theorem"), str(thm)], "verdict_elf")
    _, dt_run = run([str(elf)], "run_verdict_elf")

    run([R, "bodies", "--threads", "1", "--crate-name", "noprop_dblock_rattle",
         "--library-crates", "core", "--interface", str(CORE / "core.rti"),
         "--codegen-interface", str(CORE / "core.rtc"), "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
    run([R, "object", "-O3", "--no-fallback", "--threads", "1",
         "--crate-name", "noprop_dblock_rattle", "--library-crates", "core",
         "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
    run([R, "imports", "--library", "--crate-name", "noprop_dblock_rattle",
         "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
    run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
    _, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1",
                    "--crate-name", "noprop_dblock_rattle", "--library-crates", "core",
                    *logic_args, "--image", str(WORK / "v_base.so"), "--output", str(so),
                    str(CORE / "core.theorem"), str(thm)], "verdict_cdylib")
    run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_src), "-o", str(c_so)], "cc_c11")

    rlib, clib, u64 = ctypes.CDLL(str(so)), ctypes.CDLL(str(c_so)), ctypes.c_uint64
    tests = [
        ("npdb_codebook_orth_ok", 2, lambda d, m: int(0 < d <= 4096 and m >= 1500 * d),
         [(128, 256000), (128, 192000), (128, 191999), (128, 0), (0, 256000), (5000, 9000000)]),
        ("npdb_edm_schedule_safe_ok", 4, lambda w, wb, cs, eq: int(eq != 0 and cs == 0 and 0 < wb <= 1000 and wb <= w <= 1000),
         [(850, 100, 0, 1), (1000, 100, 0, 1), (250004, 100, 0, 1), (50, 100, 0, 1), (850, 100, 800, 1), (850, 100, 0, 0)]),
        ("npdb_simplex_euler_norm_milli", 4,
         lambda z, u, e, sc: 0 if (sc == 0 or e > 1000 or z > 11314 or u > 11314) else ((1000 - e) * z + e * u) // 1000,
         [(11314, 11314, 950, 1), (8000, 11314, 500, 1), (11314, 11314, 950, 0), (11315, 11314, 500, 1), (5000, 5000, 1001, 1)]),
        ("npdb_exp_heun_norm_milli", 4,
         lambda z, d1, d2, e: 0 if (e > 1000 or z > 11314 or d1 > 11314 or d2 > 11314) else (2 * (1000 - e) * z + e * d1 + e * d2) // 2000,
         [(11314, 11314, 11314, 750), (0, 11314, 11314, 1000), (10000, 8000, 9000, 400), (11315, 1000, 1000, 500), (5000, 5000, 5000, 1001)]),
        ("npdb_mem_o1_ok", 3, lambda k, w, c: int(c <= 2 and k > c and w <= c),
         [(125, 0, 2), (125, 1, 1), (125, 2, 2), (125, 8, 2), (2, 2, 2), (32, 3, 3)]),
        ("npdb_split_and_ood_ok", 8,
         lambda tr, va, te, ov, htr, hood, isup, cot: int(ov == 0 and isup == 0 and cot == 0 and tr < 80 and 80 <= va < 90 and 90 <= te < 100 and htr > 0 and hood > htr),
         [(42, 84, 95, 0, 8, 125, 0, 0), (42, 84, 95, 1, 8, 125, 0, 0), (80, 84, 95, 0, 8, 125, 0, 0),
          (42, 84, 95, 0, 8, 8, 0, 0), (42, 84, 95, 0, 8, 125, 1, 0), (42, 84, 95, 0, 8, 125, 0, 1)]),
        ("npdb_dot_fix_judge_ok", 6,
         lambda nb, ib, mg, o1, sc, oc: int(o1 != 0 and sc != 0 and oc != 0 and nb <= 10000 and ib <= 10000 and mg <= 10000 and ib >= nb + mg),
         [(3517, 9800, 4000, 1, 1, 1), (3517, 7000, 4000, 1, 1, 1), (3517, 9800, 4000, 0, 1, 1), (3517, 9800, 4000, 1, 0, 1)]),
        ("npdb_depth_wall_judge_ok", 6,
         lambda sb, rb, mm, sp, o1, oc: int(sp != 0 and o1 != 0 and oc != 0 and sb <= 10000 and rb <= 10000 and mm <= 10000 and rb >= sb + mm),
         [(680, 9950, 5000, 1, 1, 1), (680, 4000, 5000, 1, 1, 1), (680, 9950, 5000, 0, 1, 1), (680, 9950, 5000, 1, 1, 0)]),
    ]
    n_parity = 0
    for fn, arity, py_fn, cases in tests:
        rf = getattr(rlib, fn); rf.argtypes = [u64] * arity; rf.restype = u64
        cf = getattr(clib, fn); cf.argtypes = [u64] * arity; cf.restype = u64
        for args in cases:
            rv, cv, pv = rf(*args), cf(*args), py_fn(*args)
            assert rv == cv == pv, f"Parity mismatch on {fn}{args}: r={rv} c={cv} py={pv}"
            n_parity += 1
    print(f"[3-WAY PARITY] {n_parity}/{n_parity} PASS (Python == Rattle -O3 == C11 -Werror)", flush=True)

    # 10 adversarial soundness mutants (each MUST be rejected with rc=1 by `rattle theorem`)
    src_text = rt.read_text()
    mutants = [
        ("m1_allow_collapsed_codebook", "if min_pair_sq_milli < 1500 * d { return 0; }", "if min_pair_sq_milli < 100 * d { return 0; }"),
        ("m2_allow_raw_edm_explosion", "if w_ce_milli < w_base_milli || w_ce_milli > 1000 { return 0; }", "if w_ce_milli < w_base_milli { return 0; }"),
        ("m3_allow_cskip_shortcut", "if c_skip_milli != 0 { return 0; }", "if c_skip_milli > 900 { return 0; }"),
        ("m4_allow_uniform_schedule", "if equiprob_used == 0 { return 0; }", "if equiprob_used == 999 { return 0; }"),
        ("m5_allow_printed_sign_flip", "if sign_correct == 0 || eta_m > 1000", "if eta_m > 1000"),
        ("m6_allow_heun_ball_escape", "if eta_m > 1000 || z_norm_m > 11314 || d1_norm_m > 11314 || d2_norm_m > 11314 {", "if eta_m > 1000 || z_norm_m > 20000 || d1_norm_m > 11314 || d2_norm_m > 11314 {"),
        ("m7_allow_unbounded_bptt", "if bptt_window > cap { return 0; }", "if bptt_window > k_infer { return 0; }"),
        ("m8_allow_split_overlap", "if overlap != 0 || interm_sup != 0 || cot_used != 0 { return 0; }", "if interm_sup != 0 || cot_used != 0 { return 0; }"),
        ("m9_allow_cot_cheat", "if overlap != 0 || interm_sup != 0 || cot_used != 0 { return 0; }", "if overlap != 0 || interm_sup != 0 { return 0; }"),
        ("m10_judge_bypass_margin", "if rec_ood_bps < std_ood_bps + min_margin_bps { return 0; }", "if rec_ood_bps < std_ood_bps { return 0; }"),
    ]
    mut_results = {}
    for mname, old, new in mutants:
        assert old in src_text, f"Target missing for {mname}"
        m_rt = WORK / f"{mname}.rt"
        m_thm = WORK / f"{mname}.theorem"
        m_rt.write_text(src_text.replace(old, new, 1))
        m_lib = WORK / f"{mname}_Lib.antt"
        m_lib.write_text((WORK / "Lib.antt.tmpl").read_text().replace("__CRATE__", mname))
        m_pargs = ["--antt", f"Lib.antt={m_lib}", "--antt", f"NoPropDiffusionBlocks.antt={WORK}/NoPropDiffusionBlocks.antt"]
        p, dt = run([R, "theorem", "--threads", "1", "--crate-name", mname,
                     "--library-crates", "core", "--interface", str(CORE / "core.rti"),
                     "--contracts", str(CORE / "core.contracts"), *logic_args, *m_pargs,
                     "--output", str(m_thm), str(m_rt)], f"mutant:{mname}", allow_fail=True)
        mut_results[mname] = {"rc": p.returncode, "rejected": p.returncode != 0, "seconds": dt}
        assert p.returncode != 0, f"CRITICAL: mutant {mname} was NOT rejected!"

    axioms_path = WORK / "libnoprop_dblock_rattle.so.axioms"
    axioms_txt = axioms_path.read_text() if axioms_path.exists() else ""
    axioms_real = [l for l in axioms_txt.splitlines() if l.strip().startswith("axiom ")]
    receipt = {
        "schema": "rattle-noprop-dblock-proof.v1",
        "unproved_flag_used": False,
        "axioms_count": len(axioms_real),
        "verdict_elf_rc": 0,
        "parity_3way_cases": n_parity,
        "parity_3way_pass": True,
        "mutants_rejected": f"{sum(1 for v in mut_results.values() if v['rejected'])}/{len(mut_results)}",
        "mutants": mut_results,
        "timings_s": {"theorem": dt_thm, "typing": dt_typ, "verdict_elf": dt_elf, "run_elf": dt_run, "verdict_cdylib": dt_so},
        "artifacts": {
            k: {"bytes": (WORK / k).stat().st_size, "sha256": sha256_file(WORK / k)}
            for k in ["NoPropDiffusionBlocks.antt", "noprop_dblock_rattle.rt", "noprop_dblock_rattle.elf", "libnoprop_dblock_rattle.so", "libnoprop_dblock_c.so"]
        }
    }
    (WORK / "noprop_dblock_proof_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))

if __name__ == "__main__":
    main()
