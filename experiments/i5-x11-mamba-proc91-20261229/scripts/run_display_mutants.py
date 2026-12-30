#!/usr/bin/env python3
"""
Negative Proof Mutant Harness for Pure-Rattle `i5_x11_mamba_display`.
Deliberately injects 5 safety/protocol defects into copies of the crate and verifies
that `cargo-rattle prove --offline --no-cache` STRICTLY REJECTS all 5.
"""
import json
import os
import shutil
import subprocess
import sys

CARGO_RATTLE = "/mnt/geth-vol1/agy-rattle-upgrade-20261229/toolchain/preview4-linux/rattle-x86_64-linux/cargo-rattle"
BASE_DIR = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/i5-x11-mamba-display"
TMP_ROOT = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/tmp/display_mutants"
OUT_RECEIPT = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/i5-x11-mamba-display/display_mutants_receipt.json"

MUTANTS = {
    "mutant1_allow_sleep_action_2": {
        "file": "src/model.rt",
        "find": "    } else if hybrid_logit_q8 > 0 {\n        ACTION_DPMS_OFF",
        "replace": "    } else if hybrid_logit_q8 > 0 {\n        2u8",
        "why": "Returning action=2 (sleep/suspend) violates display_only_bound (result <= 1)!",
    },
    "mutant2_drop_non_motion_override": {
        "file": "src/model.rt",
        "find": "    if has_non_motion || total_motion == 0 {",
        "replace": "    if total_motion == 0 {",
        "why": "Dropping keyboard/click/scroll override violates non_motion_forces_keep_on!",
    },
    "mutant3_wrong_dpms_level_suspend": {
        "file": "src/x11_proto.rt",
        "find": "    [ dpms_opcode, 6, 2, 0, 3, 0, 0, 0 ]",
        "replace": "    [ dpms_opcode, 6, 2, 0, 2, 0, 0, 0 ]",
        "why": "Changing DPMS level 3 (Off) to 2 (Suspend) violates exact_dpms_force_off_pkt!",
    },
    "mutant4_wrong_dpms_minor_opcode": {
        "file": "src/x11_proto.rt",
        "find": "    [ dpms_opcode, 6, 2, 0, 3, 0, 0, 0 ]",
        "replace": "    [ dpms_opcode, 5, 2, 0, 3, 0, 0, 0 ]",
        "why": "Changing minor opcode 6 (DPMSForceLevel) to 5 (DPMSDisable) violates exact_dpms_force_off_pkt!",
    },
    "mutant5_break_xi2_classifier_bound": {
        "file": "src/x11_proto.rt",
        "find": "    } else if evtype >= XI_RAW_KEY_PRESS && evtype <= XI_RAW_BUTTON_RELEASE {\n        2",
        "replace": "    } else if evtype >= XI_RAW_KEY_PRESS && evtype <= XI_RAW_BUTTON_RELEASE {\n        3",
        "why": "Returning 3 from classify_xi2_raw_header violates result <= 2!",
    },
}


def main():
    os.makedirs(TMP_ROOT, exist_ok=True)
    env = os.environ.copy()
    env["TMPDIR"] = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/tmp"
    results = {"mutants_tested": len(MUTANTS), "mutants_rejected": 0, "cases": {}}
    all_rejected = True
    for name, spec in MUTANTS.items():
        mdir = os.path.join(TMP_ROOT, name)
        if os.path.exists(mdir):
            shutil.rmtree(mdir)
        shutil.copytree(BASE_DIR, mdir, ignore=shutil.ignore_patterns("target", "ivybridge-build"))
        target = os.path.join(mdir, spec["file"])
        src = open(target).read()
        assert spec["find"] in src, f"Pattern missing for {name}"
        open(target, "w").write(src.replace(spec["find"], spec["replace"], 1))
        proc = subprocess.run(
            [CARGO_RATTLE, "prove", "--offline", "--no-cache", "-j", "4"],
            cwd=mdir,
            env=env,
            capture_output=True,
            text=True,
        )
        rejected = proc.returncode != 0
        if rejected:
            results["mutants_rejected"] += 1
        else:
            all_rejected = False
        diag = next(
            (ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if "error:" in ln or "open goal" in ln or "failed" in ln),
            "",
        )
        results["cases"][name] = {
            "rejected": rejected,
            "exit_code": proc.returncode,
            "why": spec["why"],
            "diagnostic": diag[:240],
        }
        print(f"[{'REJECTED-OK' if rejected else 'UNEXPECTED-PASS'}] {name}: rc={proc.returncode} | {diag[:120]}", flush=True)
        shutil.rmtree(mdir)

    with open(OUT_RECEIPT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"DISPLAY MUTANT SUMMARY: {results['mutants_rejected']}/{results['mutants_tested']} rejected -> {OUT_RECEIPT}")
    sys.exit(0 if all_rejected else 1)


if __name__ == "__main__":
    main()
