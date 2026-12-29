#!/usr/bin/env python3
"""End-to-end Rattle + AnTT formal codeproof runner for Pure-Rattle v5 (BF16, Q8_0, Q6_K).
Runs theorem -> typing -> verdict -O3 --no-fallback (ZERO --unproved), C11 -O3 -Werror parity,
and 10 negative contract mutants (each must fail theorem rc != 0).
"""
import ctypes, hashlib, json, subprocess, time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-dory-v5-proof-20261229")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]

proof_args = [
    "--antt", f"Lib.antt={WORK}/Lib.antt",
    "--antt", f"DoryRafMmvqV5Bounds.antt={WORK}/DoryRafMmvqV5Bounds.antt",
]

def run(cmd, lbl, allow_fail=False):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.time() - t0, 3)
    print(f"[{lbl}] rc={p.returncode} ({dt}s)", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:", p.stdout[-2500:], flush=True)
        print("STDERR:", p.stderr[-2500:], flush=True)
        raise SystemExit(p.returncode)
    return p, dt

rt = WORK / "dory_raf_mmvq_v5_proved.rt"
thm = WORK / "dory_raf_mmvq_v5_proved.theorem"
typ = WORK / "dory_raf_mmvq_v5_proved.typing"
elf = WORK / "dory_raf_mmvq_v5_proved.elf"
so = WORK / "libdory_raf_mmvq_v5_proved.so"
c_src = WORK / "dory_raf_mmvq_v5_c.c"
c_so = WORK / "libdory_raf_mmvq_v5_c.so"

c_src.write_text(r'''
#include <stdint.h>
uint64_t v5_bf16_w_lane_offset(uint64_t lane) { return lane >= 32 ? 0 : lane * 16; }
uint64_t v5_bf16_x_lane_offset(uint64_t lane) { return lane >= 32 ? 0 : lane * 32; }
uint64_t v5_q8_w_lane_offset(uint64_t lane) {
    if (lane >= 32) return 0;
    return (lane / 16) * 136 + (lane % 16) * 8;
}
uint64_t v5_q8_w_tail_offset(uint64_t lane) {
    if (lane >= 32) return 128;
    return (lane / 16) * 136 + 128;
}
uint64_t v5_q8_x_q_offset(uint64_t lane) {
    if (lane >= 32) return 4;
    uint64_t half = lane / 16, g = lane % 16, blk = g / 4, t = g % 4;
    return (half * 4 + blk) * 36 + 4 + t * 8;
}
uint64_t v5_q8_extracted_qs_byte(uint64_t g) {
    if (g >= 16) return 2;
    uint64_t blk = g / 4, t = g % 4;
    if (blk == 0) return t * 8 + 2;
    if (blk == 1) return (4 + t) * 8 + 4;
    if (blk == 2) return (8 + t) * 8 + 6;
    if (g == 15) return 128;
    return (13 + t) * 8;
}
uint64_t v5_q8_extracted_d_byte(uint64_t g) {
    if (g >= 16) return 0;
    uint64_t blk = g / 4;
    return blk * 32 + (blk / 2) * 4 + (blk % 2) * 2;
}
uint64_t v5_q6k_odd_ql_load_offset(uint64_t lane) { return lane >= 32 ? 208 : 208 + lane * 4; }
uint64_t v5_q6k_odd_ql_prmt_byte(uint64_t lane) { return lane >= 32 ? 210 : 210 + lane * 4; }
uint64_t v5_q6k_odd_qh_load_offset(uint64_t lane) {
    if (lane >= 32) return 336;
    return 336 + (lane / 16) * 32 + (lane % 8) * 4;
}
uint64_t v5_q6k_odd_qh_prmt_byte(uint64_t lane) {
    if (lane >= 32) return 338;
    return 338 + (lane / 16) * 32 + (lane % 8) * 4;
}
uint64_t v5_grid_x(uint64_t n_rows, uint64_t variant) {
    if (n_rows == 0 || n_rows > 1000000) return 0;
    if (variant == 1) return n_rows;
    if (variant == 44) return (n_rows + 3) / 4;
    if (variant == 2) return (n_rows + 7) / 8;
    if (variant == 4) return (n_rows + 15) / 16;
    return n_rows;
}
''')

_, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "dory_raf_mmvq_v5_proved", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(thm), str(rt)], "theorem")
_, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "dory_raf_mmvq_v5_proved", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(typ), str(thm)], "typing")
_, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "dory_raf_mmvq_v5_proved",
                 "--library-crates", "core", *logic_args, "--output", str(elf),
                 str(CORE / "core.theorem"), str(thm)], "verdict_elf")
_, dt_run = run([str(elf)], "run_verdict_elf")

run([R, "bodies", "--threads", "1", "--crate-name", "dory_raf_mmvq_v5_proved", "--library-crates", "core",
     "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"),
     "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
run([R, "object", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "dory_raf_mmvq_v5_proved", "--library-crates", "core",
     "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
run([R, "imports", "--library", "--crate-name", "dory_raf_mmvq_v5_proved",
     "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
_, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "dory_raf_mmvq_v5_proved",
                "--library-crates", "core", *logic_args, "--image", str(WORK / "v_base.so"),
                "--output", str(so), str(CORE / "core.theorem"), str(thm)], "verdict_cdylib_so")
run(["gcc", "-O3", "-Werror", "-Wall", "-Wextra", "-shared", "-fPIC", str(c_src), "-o", str(c_so)], "gcc_c11_so")

lr = ctypes.CDLL(str(so))
lc = ctypes.CDLL(str(c_so))
u64 = ctypes.c_uint64
fns1 = [
    "v5_bf16_w_lane_offset", "v5_bf16_x_lane_offset",
    "v5_q8_w_lane_offset", "v5_q8_w_tail_offset", "v5_q8_x_q_offset",
    "v5_q8_extracted_qs_byte", "v5_q8_extracted_d_byte",
    "v5_q6k_odd_ql_load_offset", "v5_q6k_odd_ql_prmt_byte",
    "v5_q6k_odd_qh_load_offset", "v5_q6k_odd_qh_prmt_byte",
]
for lib in (lr, lc):
    for fn in fns1:
        f = getattr(lib, fn); f.argtypes = [u64]; f.restype = u64
    f = getattr(lib, "v5_grid_x"); f.argtypes = [u64, u64]; f.restype = u64

checks = 0
for x in list(range(64)) + [100, 1024]:
    for fn in fns1:
        assert getattr(lr, fn)(x) == getattr(lc, fn)(x), f"mismatch {fn}({x})"
        checks += 1
for nr in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 96, 256, 288, 512, 3072, 5120, 12288, 14720, 131072, 1000000, 1000001]:
    for var in [0, 1, 2, 4, 44, 99]:
        assert lr.v5_grid_x(nr, var) == lc.v5_grid_x(nr, var)
        checks += 1
print(f"[c11_parity] {checks}/{checks} vectors matched", flush=True)

# 10 negative mutants: each MUST be rejected by `rattle-cdylib theorem`
base_txt = rt.read_text()
mutants = [
    ("mut_bf16_w_oob", "if lane >= 32 { 0 } else { lane * 16 }", "if lane >= 33 { 0 } else { lane * 16 }"),
    ("mut_bf16_x_misalign", "if lane >= 32 { 0 } else { lane * 32 }", "if lane >= 32 { 0 } else { lane * 32 + 4 }"),
    ("mut_q8_lane_oob", "half * 136 + g * 8", "half * 136 + g * 8 + 8"),
    ("mut_q8_tail_misalign", "half * 136 + 128", "half * 136 + 130"),
    ("mut_q8_qs_bijection_bug", "(8 + t) * 8 + 6", "(8 + t) * 8 + 4"),
    ("mut_q8_d_scale_bug", "let shift_bytes = (blk % 2) * 2;", "let shift_bytes = (blk % 2) * 4;"),
    ("mut_q6k_odd_ql_oob", "if lane >= 32 { 208 } else { 208 + lane * 4 }", "if lane >= 33 { 208 } else { 208 + lane * 4 }"),
    ("mut_q6k_odd_qh_misalign", "336 + h * 32 + w * 4", "338 + h * 32 + w * 4"),
    ("mut_grid_4r4w_undercover", "(n_rows + 3) / 4", "n_rows / 4"),
    ("mut_grid_4r_undercover", "(n_rows + 15) / 16", "(n_rows + 14) / 16"),
]
rejected = 0
mut_results = []
for mname, old, new in mutants:
    assert old in base_txt, f"mutant anchor missing: {mname}"
    mpath = WORK / f"{mname}.rt"
    mpath.write_text(base_txt.replace(old, new, 1))
    mthm = WORK / f"{mname}.theorem"
    p, dt = run([R, "theorem", "--threads", "1", "--crate-name", mname, "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(mthm), str(mpath)], mname, allow_fail=True)
    ok_rej = (p.returncode != 0)
    if ok_rej:
        rejected += 1
    mut_results.append({"name": mname, "rc": p.returncode, "rejected": ok_rej, "s": dt})
    assert ok_rej, f"MUTANT NOT REJECTED: {mname}"

receipt = {
    "unproved_flag_used": False,
    "antt_theorems": sum(1 for ln in (WORK / "DoryRafMmvqV5Bounds.antt").read_text().splitlines() if ln.startswith("pub ")),
    "rattle_exports": len(fns1) + 1,
    "c11_parity_vectors": checks,
    "mutants_rejected": rejected,
    "mutants_total": len(mutants),
    "mutants": mut_results,
    "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(),
    "so_sha256": hashlib.sha256(so.read_bytes()).hexdigest(),
    "timings_s": {"theorem": dt_thm, "typing": dt_typ, "verdict_elf": dt_elf, "verdict_so": dt_so},
}
(WORK / "dory_raf_v5_codeproof_receipt.json").write_text(json.dumps(receipt, indent=2))
print("V5_CODEPROOF_ALL_PASSED", json.dumps(receipt, indent=2), flush=True)
