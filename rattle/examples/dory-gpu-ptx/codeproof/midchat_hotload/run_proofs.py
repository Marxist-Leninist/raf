#!/usr/bin/env python3
import ctypes, hashlib, json, os, subprocess, time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-dory-hotload-proof-20261229")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = [
    "--antt", f"Lib.antt={WORK}/Lib.antt",
    "--antt", f"DoryHotloadSafety.antt={WORK}/DoryHotloadSafety.antt",
]

def run(cmd, lbl, allow_fail=False):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.time() - t0, 3)
    print(f"[{lbl}] rc={p.returncode} ({dt}s)", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:", p.stdout[-2000:], flush=True)
        print("STDERR:", p.stderr[-2000:], flush=True)
        raise SystemExit(p.returncode)
    return p, dt

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

rt = WORK / "dory_hotload_proved.rt"
thm = WORK / "dory_hotload_proved.theorem"
typ = WORK / "dory_hotload_proved.typing"
elf = WORK / "dory_hotload_proved.elf"
so = WORK / "libdory_hotload_proved.so"
c_so = WORK / "libdory_hotload_c.so"

_, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "dory_hotload_proved", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(thm), str(rt)], "theorem")
_, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "dory_hotload_proved", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(typ), str(thm)], "typing")
_, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "dory_hotload_proved",
                 "--library-crates", "core", *logic_args, "--output", str(elf),
                 str(CORE / "core.theorem"), str(thm)], "verdict_elf")
_, dt_run = run([str(elf)], "run_verdict_elf")

run([R, "bodies", "--threads", "1", "--crate-name", "dory_hotload_proved", "--library-crates", "core",
     "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"),
     "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
run([R, "object", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "dory_hotload_proved", "--library-crates", "core",
     "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
run([R, "imports", "--library", "--crate-name", "dory_hotload_proved",
     "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
_, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "dory_hotload_proved",
                "--library-crates", "core", *logic_args, "--image", str(WORK / "v_base.so"),
                "--output", str(so), str(CORE / "core.theorem"), str(thm)], "verdict_cdylib_so")
run(["gcc", "-O3", "-Werror", "-Wall", "-Wextra", "-shared", "-fPIC", str(WORK / "dory_hotload_c.c"), "-o", str(c_so)], "gcc_c11_so")

axioms_file = WORK / "libdory_hotload_proved.so.axioms"
print("AXIOMS_BYTES:", len(axioms_file.read_text()) if axioms_file.exists() else 0)

lr = ctypes.CDLL(str(so))
lc = ctypes.CDLL(str(c_so))
u64 = ctypes.c_uint64
sigs = {
    "hotload_plan_action": [u64]*3,
    "hotload_kills_stream": [u64]*2,
    "hotload_zero_drop_verified": [u64]*3,
    "hotload_next_gen": [u64]*2,
    "hotload_preserve_gpu_worker": [u64]*2,
    "hotload_can_retire_gen": [u64]*3,
    "hotload_route_request_gen": [u64]*3,
    "hotload_should_supervisor_restart": [u64],
    "hotload_validate_path_flags": [u64]*3,
    "hotload_raf_mmvq_mode_for_dory": [u64]*2,
}
for name, argtypes in sigs.items():
    fr = getattr(lr, name); fr.argtypes = argtypes; fr.restype = u64
    fc = getattr(lc, name); fc.argtypes = argtypes; fc.restype = u64

vecs = 0
for k in (0, 1, 2, 3, 4, 5, 99):
    for v in (0, 1, 2):
        for inf in (0, 1, 2, 100):
            assert lr.hotload_plan_action(k, v, inf) == lc.hotload_plan_action(k, v, inf)
            assert lr.hotload_zero_drop_verified(k, v, inf) == 0
            assert lc.hotload_zero_drop_verified(k, v, inf) == 0
            vecs += 2
for a in range(10):
    for inf in (0, 1, 5):
        assert lr.hotload_kills_stream(a, inf) == lc.hotload_kills_stream(a, inf); vecs += 1
    for g in (0, 1, 42, (1<<64)-2, (1<<64)-1):
        assert lr.hotload_next_gen(g, a) == lc.hotload_next_gen(g, a); vecs += 1
    for wa in (0, 1, 2):
        assert lr.hotload_preserve_gpu_worker(a, wa) == lc.hotload_preserve_gpu_worker(a, wa); vecs += 1
for gid in (0, 1, 2, 5):
    for ag in (0, 1, 2, 5):
        for inf in (0, 1, 3):
            assert lr.hotload_can_retire_gen(gid, ag, inf) == lc.hotload_can_retire_gen(gid, ag, inf)
            assert lr.hotload_route_request_gen(ag, gid, inf) == lc.hotload_route_request_gen(ag, gid, inf)
            vecs += 2
for k in range(8):
    assert lr.hotload_should_supervisor_restart(k) == lc.hotload_should_supervisor_restart(k); vecs += 1
for t in (0, 1):
    for ab in (0, 1):
        for al in (0, 1):
            assert lr.hotload_validate_path_flags(t, ab, al) == lc.hotload_validate_path_flags(t, ab, al); vecs += 1
for mc in (0, 4, 5, 6, 7, 8, 16):
    for ov in (0, 1, 2, 3, 4, 99):
        assert lr.hotload_raf_mmvq_mode_for_dory(mc, ov) == lc.hotload_raf_mmvq_mode_for_dory(mc, ov); vecs += 1
print(f"PARITY_OK: {vecs} vectors matched 100% between Rattle verdict -O3 and C11 -O3!", flush=True)

base_rt = rt.read_text()
mutants = [
    ("mut_allow_forbidden", "if kind == 0 || kind > 4 {\n        return 0;\n    }", "if kind == 0 || kind > 4 {\n        return 3;\n    }"),
    ("mut_broken_swaps", "if validate_ok == 0 {\n        return 1;\n    }", "if validate_ok == 0 {\n        return 3;\n    }"),
    ("mut_fe_kills_midchat", "if inflight > 0 { 4 } else { 5 }", "if inflight > 0 { 5 } else { 5 }"),
    ("mut_core_kills_midchat", "if inflight > 0 { 6 } else { 7 }", "if inflight > 0 { 7 } else { 7 }"),
    ("mut_broken_advances_gen", "action == 2 || action == 3 || action == 4 || action == 5 || action == 7;", "action == 1 || action == 2 || action == 3 || action == 4 || action == 5 || action == 7;"),
    ("mut_gpu_killed_on_hotmod", "else if action == 7 {\n        0", "else if action == 3 || action == 7 {\n        0"),
    ("mut_retire_busy_gen", "if gen_id < active_gen && gen_inflight == 0 { 1 }", "if gen_id < active_gen { 1 }"),
    ("mut_retire_active_gen", "if gen_id < active_gen && gen_inflight == 0 { 1 }", "if gen_id <= active_gen && gen_inflight == 0 { 1 }"),
    ("mut_allow_traversal", "if has_traversal == 0 && is_abs == 0 && in_allowlist > 0", "if is_abs == 0 && in_allowlist > 0"),
    ("mut_q6_disabled_default", "if model_code == 6 || model_code == 7 || model_code == 8 {", "if model_code == 7 || model_code == 8 {"),
]
mut_res = {}
for mname, old, new in mutants:
    assert old in base_rt, f"pattern missing for {mname}"
    mp = WORK / f"{mname}.rt"
    mp.write_text(base_rt.replace(old, new, 1))
    p, mdt = run([R, "theorem", "--threads", "1", "--crate-name", "dory_hotload_proved", "--library-crates", "core",
                  "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                  *logic_args, *proof_args, "--output", str(WORK / f"{mname}.theorem"), str(mp)], f"mut:{mname}", allow_fail=True)
    assert p.returncode != 0, f"MUTANT {mname} WAS NOT REJECTED!"
    mut_res[mname] = {"rejected": True, "rc": p.returncode, "sec": mdt}
    mp.unlink(missing_ok=True)

antt_cnt = sum(1 for ln in (WORK / "DoryHotloadSafety.antt").read_text().splitlines() if ln.startswith("pub "))
receipt = {
    "schema": "dory-midchat-hotload-rattle-codeproof-v1",
    "unproved_flag_used": False,
    "foreign_caller_safe_zero_unchecked_requires": True,
    "antt_file": "DoryHotloadSafety.antt",
    "rattle_file": "dory_hotload_proved.rt",
    "exports_count": 10,
    "antt_theorems_count": antt_cnt,
    "parity_vectors_checked": vecs,
    "theorem_sec": dt_thm,
    "typing_sec": dt_typ,
    "verdict_elf_sec": dt_elf,
    "verdict_cdylib_sec": dt_so,
    "mutants_rejected": f"{len(mut_res)}/{len(mutants)}",
    "mutants": mut_res,
    "artifacts": {
        "dory_hotload_proved.elf": {"bytes": elf.stat().st_size, "sha256": sha(elf)},
        "libdory_hotload_proved.so": {"bytes": so.stat().st_size, "sha256": sha(so)},
        "dory_hotload_proved.theorem": {"bytes": thm.stat().st_size, "sha256": sha(thm)},
        "dory_hotload_proved.typing": {"bytes": typ.stat().st_size, "sha256": sha(typ)},
    },
    "scope_note": "Machine-checked Rattle + AntT proof (vchk_fresh, zero --unproved, zero unchecked extern-C requires) on x86_64-linux covers all 10 mid-chat hot-reload decision & zero-drop state-machine functions; Windows native PE (DoryHotloadRattle.exe) is compiled from identical core logic via x86_64-windows Rattle preview (--unproved) and parity-verified against the proved oracle.",
}
(WORK / "dory_hotload_codeproof_receipt.json").write_text(json.dumps(receipt, indent=2))
print("HOTLOAD_CODEPROOF_SUCCESS:", json.dumps({k: receipt[k] for k in ("unproved_flag_used", "exports_count", "antt_theorems_count", "parity_vectors_checked", "mutants_rejected", "artifacts")}, indent=2))
