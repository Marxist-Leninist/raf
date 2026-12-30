#!/usr/bin/env python3
import json, shutil, subprocess, tempfile, time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
PROOF_DIR = OUT_DIR / "ptx_model_v4"
ANTT_BIN = Path("/home/a/SSD/Builds/rattle-antt/release/antt")
V4_SRC = (PROOF_DIR / "src/V4Kernels.antt").read_text()

t0 = time.time()
p_clean = subprocess.run([str(ANTT_BIN), "check", "--no-cache", str(PROOF_DIR)], capture_output=True, text=True, timeout=120)
print(f"[ANTT PTXModelV4 CLEAN] rc={p_clean.returncode} ({time.time()-t0:.2f}s)")
if p_clean.stdout.strip(): print(p_clean.stdout.strip())
if p_clean.stderr.strip(): print(p_clean.stderr.strip())
assert p_clean.returncode == 0, "AnTT PTXModelV4 check failed!"

p_rep = subprocess.run([str(ANTT_BIN), "report", "--no-cache", str(PROOF_DIR)], capture_output=True, text=True, timeout=120)
print(f"[ANTT REPORT] rc={p_rep.returncode}\n{p_rep.stdout.strip()[:1400]}")
assert p_rep.returncode == 0

mutants = [
    ("m1_vpad_dirty_zero_tail",
     "vpadExpectedMem = [ 11, 22, 33, 44,  11, 22, 33, 44,  0, 0, 0, 0,  999 ]",
     "vpadExpectedMem = [ 11, 22, 33, 44,  11, 22, 33, 44,  77, 0, 0, 0,  999 ]"),
    ("m2_vpad_misaligned_some",
     "runThreads vpadCode (vpadRegs 4) [ 0 ] vpadInitMem 16 \u2261 none",
     "runThreads vpadCode (vpadRegs 4) [ 0 ] vpadInitMem 16 \u2261 some vpadExpectedMem"),
    ("m3_vpad_oob_sentinel",
     "vpadExpectedMem = [ 11, 22, 33, 44,  11, 22, 33, 44,  0, 0, 0, 0,  999 ]",
     "vpadExpectedMem = [ 11, 22, 33, 44,  11, 22, 33, 44,  0, 0, 0, 0,  0 ]"),
    ("m4_bias_relu_drop_bias",
     "addF32 acc aValue bValue, maxF32 acc acc s0,",
     "addF32 acc aValue s0, maxF32 acc acc s0,"),
    ("m5_w8a16_drop_scale",
     "ldGlobalF32 cValue cPtr, mulF32 acc acc cValue,",
     "ldGlobalF32 cValue cPtr, addF32 acc acc s0,"),
    ("m6_w8a16_drop_residual",
     "ldGlobalF32 eValue ePtr, addF32 acc acc eValue,",
     "ldGlobalF32 eValue ePtr, addF32 acc acc s0,"),
    ("m7_dec_attn_wrong_scale",
     "divF32 acc acc s0, stGlobalF32 outPtr acc,",
     "addF32 acc acc s0, stGlobalF32 outPtr acc,"),
    ("m8_hotload_accepts_k7",
     "hotloadV4Admit 7 0 1024 55 30 15 25 5 2 3 \u2261 false",
     "hotloadV4Admit 7 0 1024 55 30 15 25 5 2 3 \u2261 true"),
    ("m9_hotload_accepts_collapse_sigma220",
     "hotloadV4Admit 4 0 1024 65 25 10 220 5 2 3 \u2261 false",
     "hotloadV4Admit 4 0 1024 65 25 10 220 5 2 3 \u2261 true"),
    ("m10_hotload_accepts_zero_gamma_floor",
     "hotloadV4Admit 4 0 1024 55 30 15 25 0 2 3 \u2261 false",
     "hotloadV4Admit 4 0 1024 55 30 15 25 0 2 3 \u2261 true"),
]

rejected = 0
m_res = []
for name, old_s, new_s in mutants:
    assert old_s in V4_SRC, f"Missing anchor {name}"
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td) / "proj"
        shutil.copytree(PROOF_DIR, proj)
        (proj / "src/V4Kernels.antt").write_text(V4_SRC.replace(old_s, new_s, 1))
        pm = subprocess.run([str(ANTT_BIN), "check", "--no-cache", str(proj)], capture_output=True, text=True, timeout=120)
        ok_rej = pm.returncode != 0
        if ok_rej: rejected += 1
        m_res.append({"mutant": name, "rejected": ok_rej, "rc": pm.returncode})
        print(f"  [MUTANT {name}] rc={pm.returncode} rejected={ok_rej}")
assert rejected == len(mutants), f"Only {rejected}/{len(mutants)} rejected"
out = {
    "clean_rc": p_clean.returncode, "report_rc": p_rep.returncode,
    "report_stdout": p_rep.stdout.strip(),
    "mutants_rejected": f"{rejected}/{len(mutants)}", "mutants": m_res,
}
(OUT_DIR / "antt_v4_receipt.json").write_text(json.dumps(out, indent=2))
print(f"ANTT_V4_ALL_PASSED: {rejected}/{len(mutants)} mutants rejected!")
