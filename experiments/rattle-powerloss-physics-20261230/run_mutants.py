#!/usr/bin/env python3
"""Negative proof-mutant suite for powerloss_physics: every deliberate bug MUST be rejected by `cargo-rattle prove`."""
import json, os, shutil, subprocess, time

ROOT = "/mnt/geth-vol1/agy-rattle-powerloss-physics-20261230"
SRC = os.path.join(ROOT, "powerloss_physics")
KIT = "/mnt/geth-vol1/agy-rattle-upgrade-20261229/toolchain/preview4-linux/rattle-x86_64-linux/cargo-rattle"
TMP = os.path.join(ROOT, "tmp")
MUT_BASE = os.path.join(ROOT, "mutants")
os.makedirs(TMP, exist_ok=True)
shutil.rmtree(MUT_BASE, ignore_errors=True)
os.makedirs(MUT_BASE, exist_ok=True)

MUTANTS = [
    (
        "m1_dropped_esr_drop",
        "src/physics.rt",
        "    let drop_mv = ((current_ma * esr_mohm) + 999) / 1000;\n    if v_mv <= drop_mv {\n        0\n    } else {\n        v_mv - drop_mv\n    }",
        "    let _drop_mv = ((current_ma * esr_mohm) + 999) / 1000;\n    v_mv",
    ),
    (
        "m2_wrong_jacobi_factor_2_vs_4",
        "src/physics.rt",
        "    (4 * esr_mohm * p_in_mw) <= (v_mv * v_mv)",
        "    (2 * esr_mohm * p_in_mw) <= (v_mv * v_mv)",
    ),
    (
        "m3_torn_sector_off_by_one",
        "src/physics.rt",
        "    } else if holdup_us < start_us + dur_us {\n        SECTOR_TORN_PARTIAL",
        "    } else if holdup_us <= start_us + dur_us {\n        SECTOR_TORN_PARTIAL",
    ),
    (
        "m4_broken_barrier_allows_phantom_ack",
        "src/physics.rt",
        "    data_durable && !data_torn && rename_durable && !meta_torn",
        "    data_durable || rename_durable",
    ),
    (
        "m5_isqrt_off_by_one_return",
        "src/physics.rt",
        "        } else {\n            hi = mid;\n        }\n    }\n    lo",
        "        } else {\n            hi = mid;\n        }\n    }\n    lo + 1",
    ),
]

env = os.environ.copy()
env["TMPDIR"] = TMP

results = []
for name, relpath, old, new in MUTANTS:
    mdir = os.path.join(MUT_BASE, name)
    shutil.copytree(SRC, mdir, ignore=shutil.ignore_patterns("target"))
    fpath = os.path.join(mdir, relpath)
    txt = open(fpath).read()
    assert old in txt, f"pattern missing for {name}"
    open(fpath, "w").write(txt.replace(old, new, 1))
    t0 = time.time()
    p = subprocess.run([KIT, "prove", "--offline", "-j", "2"], cwd=mdir, env=env, capture_output=True, text=True)
    dt = round(time.time() - t0, 2)
    rejected = p.returncode != 0
    err_lines = [l for l in (p.stdout + "\n" + p.stderr).splitlines() if "error:" in l or "does not follow" in l][:4]
    results.append({"mutant": name, "rejected": rejected, "rc": p.returncode, "sec": dt, "excerpt": err_lines})
    print(f"[MUTANT] {name}: rejected={rejected} rc={p.returncode} ({dt}s)", flush=True)
    shutil.rmtree(mdir, ignore_errors=True)

shutil.rmtree(MUT_BASE, ignore_errors=True)
summary = {
    "total": len(results),
    "rejected": sum(1 for r in results if r["rejected"]),
    "all_rejected": all(r["rejected"] for r in results),
    "results": results,
}
with open(os.path.join(ROOT, "receipts", "mutants.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("MUTANT_SUMMARY:", json.dumps({"total": summary["total"], "rejected": summary["rejected"], "all_rejected": summary["all_rejected"]}), flush=True)
