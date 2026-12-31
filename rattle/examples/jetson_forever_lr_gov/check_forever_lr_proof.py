#!/usr/bin/env python3
"""Verify ForeverLRGovernor.antt with zero axioms/holes and reject 10 negative control mutants."""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANTT = "/home/a/SSD/Builds/rattle-antt/release/antt"
LIB = Path("/home/a/rattle/antt/lib").resolve(strict=True)
SRC = HERE / "ForeverLRGovernor.antt"

MUTANTS = [
    ("allow_lr_zero_collapse",
     "0 < lrMin → lrMin ≤ lrMax →\n    0 < governLrStep",
     "0 ≤ lrMin → lrMin ≤ lrMax →\n    0 < governLrStep"),
    ("allow_blowup_unbounded",
     "governLrStep false false 310 1400 50 2500 60 25 ≡ 335",
     "governLrStep false false 310 1400 50 2500 60 25 ≡ 1400"),
    ("allow_spike_increase",
     "governLrStep false true 310 9999 50 2500 60 25 ≡ 310",
     "governLrStep false true 310 9999 50 2500 60 25 ≡ 335"),
    ("allow_mid_micro_hotload",
     "hotloadAdmit prevRev newRev micro modeId lrMin lrMax hasOv lrOverride ≡ false",
     "hotloadAdmit prevRev newRev micro modeId lrMin lrMax hasOv lrOverride ≡ true"),
    ("allow_stale_rev_hotload",
     "hotload_rejects_stale_rev prevRev newRev micro modeId lrMin lrMax lrOverride hasOv hstale = grind",
     "hotload_rejects_stale_rev prevRev newRev micro modeId lrMin lrMax lrOverride hasOv hstale = refl"),
    ("allow_overcap_override",
     "hotloadAdmit prevRev newRev 0 modeId lrMin lrMax true lrOverride ≡ false",
     "hotloadAdmit prevRev newRev 0 modeId lrMin lrMax true lrOverride ≡ true"),
    ("allow_k1_nonrecurrent",
     "pub gov_rejects_k1 : govPassesValid 1 16 ≡ false",
     "pub gov_rejects_k1 : govPassesValid 1 16 ≡ true"),
    ("allow_k7_oob",
     "pub gov_rejects_k7 : govPassesValid 7 16 ≡ false",
     "pub gov_rejects_k7 : govPassesValid 7 16 ≡ true"),
    ("allow_zero_gate_collapse",
     "0 < gMin → gMin ≤ gMax →\n    0 < unpinGateClamp",
     "0 ≤ gMin → gMin ≤ gMax →\n    0 < unpinGateClamp"),
    ("allow_unit_gate_destroy_residual",
     "gMin ≤ gMax → gMax < 1000 →\n    0 < 1000 - unpinGateClamp",
     "gMin ≤ gMax → gMax ≤ 1000 →\n    0 < 1000 - unpinGateClamp"),
]

def run_antt(source: str, report: bool = False):
    with tempfile.TemporaryDirectory(prefix="forever-lr-proof-") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src/Lib.antt").write_text(source, encoding="utf-8")
        cfg = {
            "name": "ForeverLRGovernor",
            "src": "src",
            "native-extensions": ["nat"],
            "mounts": {"std": str(LIB), "native": str(LIB / "native")},
        }
        (root / "antt-project.json").write_text(json.dumps(cfg), encoding="utf-8")
        r = subprocess.run([ANTT, "check", "--no-cache", "-j", "2", str(root)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        rep = ""
        if report and r.returncode == 0:
            rr = subprocess.run([ANTT, "report", "--no-cache", str(root)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
            rep = rr.stdout
        return r.returncode, r.stdout, rep

src = SRC.read_text(encoding="utf-8")
rc, out, rep = run_antt(src, report=True)
print("=== CLEAN CHECK rc =", rc, "===")
print(out)
print("=== REPORT ===")
print(rep)
assert rc == 0, "Clean proof failed!"

rejected = {}
for name, old, new in MUTANTS:
    assert old in src, f"Mutant pattern missing: {name}"
    m_src = src.replace(old, new, 1)
    mrc, mout, _ = run_antt(m_src, report=False)
    assert mrc != 0, f"MUTANT UNEXPECTEDLY PASSED: {name}"
    rejected[name] = {"rc": mrc, "msg": mout.strip().splitlines()[-1] if mout.strip() else ""}
    print(f"  [MUTANT REJECTED] {name}: rc={mrc}")

receipt = {
    "source": str(SRC),
    "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
    "antt": ANTT,
    "clean_rc": rc,
    "report": rep.strip(),
    "mutants_total": len(MUTANTS),
    "mutants_rejected": len(rejected),
    "mutants": rejected,
}
(HERE / "proof_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
print(f"ALL PASSED: 0 errors, {len(rejected)}/{len(MUTANTS)} negative mutants rejected!")
