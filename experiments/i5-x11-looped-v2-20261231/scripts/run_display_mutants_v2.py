#!/usr/bin/env python3
"""
Negative Proof Mutant Harness for Pure-Rattle `i5_x11_mamba_display_v2`.
Deliberately injects 8 safety/protocol/state-machine defects into copies of the crate and verifies
that `cargo-rattle prove --offline --no-cache` STRICTLY REJECTS all 8!
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

CARGO_RATTLE = "/mnt/geth-vol1/agy-rattle-upgrade-20261229/toolchain/preview4-linux/rattle-x86_64-linux/cargo-rattle"

MUTANTS = {
    "mutant1_allow_sleep_action_2": {
        "file": "src/model.rt",
        "find": "    } else if hybrid_logit_q8 > 0 {\n        ACTION_DPMS_OFF",
        "replace": "    } else if hybrid_logit_q8 > 0 {\n        2u8",
        "why": "Returning action=2 (sleep/suspend) violates display_only_bound (result <= 1)!",
    },
    "mutant2_drop_prior_off_gate": {
        "file": "src/model.rt",
        "find": "    if !prior_off || has_non_motion || events_overflow || !cooldown_ok || total_motion == 0 {",
        "replace": "    if has_non_motion || events_overflow || !cooldown_ok || total_motion == 0 {",
        "why": "Dropping prior_off check allows blanking an already-on display (violates prior_off_required)!",
    },
    "mutant3_drop_non_motion_override": {
        "file": "src/model.rt",
        "find": "    if !prior_off || has_non_motion || events_overflow || !cooldown_ok || total_motion == 0 {",
        "replace": "    if !prior_off || events_overflow || !cooldown_ok || total_motion == 0 {",
        "why": "Dropping keyboard/click/scroll override violates non_motion_forces_keep_on!",
    },
    "mutant4_drop_overflow_failsafe": {
        "file": "src/model.rt",
        "find": "    if !prior_off || has_non_motion || events_overflow || !cooldown_ok || total_motion == 0 {",
        "replace": "    if !prior_off || has_non_motion || !cooldown_ok || total_motion == 0 {",
        "why": "Dropping >256 event overflow fail-safe violates overflow_forces_keep_on!",
    },
    "mutant5_drop_cooldown_gate": {
        "file": "src/model.rt",
        "find": "    if !prior_off || has_non_motion || events_overflow || !cooldown_ok || total_motion == 0 {",
        "replace": "    if !prior_off || has_non_motion || events_overflow || total_motion == 0 {",
        "why": "Dropping 1500ms reblank cooldown violates cooldown_required!",
    },
    "mutant6_start_window_when_already_on": {
        "file": "src/model.rt",
        "find": "    } else if was_off {\n        (false, true, false)\n    } else {\n        (false, false, false)",
        "replace": "    } else if was_off {\n        (false, true, false)\n    } else {\n        (false, true, false)",
        "why": "Opening wake window when was_off==false violates already_on_never_starts in step_dpms_monitor_state!",
    },
    "mutant7_wrong_dpms_level_suspend": {
        "file": "src/x11_proto.rt",
        "find": "    [ dpms_opcode, 6, 2, 0, 3, 0, 0, 0 ]",
        "replace": "    [ dpms_opcode, 6, 2, 0, 2, 0, 0, 0 ]",
        "why": "Changing DPMS level 3 (Off) to 2 (Suspend) violates exact_dpms_force_off_pkt!",
    },
    "mutant8_wrong_dpms_minor_opcode": {
        "file": "src/x11_proto.rt",
        "find": "    [ dpms_opcode, 6, 2, 0, 3, 0, 0, 0 ]",
        "replace": "    [ dpms_opcode, 5, 2, 0, 3, 0, 0, 0 ]",
        "why": "Changing minor opcode 6 (DPMSForceLevel) to 5 (DPMSDisable) violates exact_dpms_force_off_pkt!",
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--tmp-root", required=True)
    ap.add_argument("--out-receipt", required=True)
    args = ap.parse_args()

    os.makedirs(args.tmp_root, exist_ok=True)
    env = os.environ.copy()
    env["TMPDIR"] = args.tmp_root
    results = {"mutants_tested": len(MUTANTS), "mutants_rejected": 0, "cases": {}}
    all_rejected = True

    for name, spec in MUTANTS.items():
        mdir = os.path.join(args.tmp_root, name)
        if os.path.exists(mdir):
            shutil.rmtree(mdir)
        shutil.copytree(args.base_dir, mdir, ignore=shutil.ignore_patterns("target", "ivybridge-build"))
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

    with open(args.out_receipt, "w") as f:
        json.dump(results, f, indent=2)
    print(f"DISPLAY V2 MUTANT SUMMARY: {results['mutants_rejected']}/{results['mutants_tested']} rejected -> {args.out_receipt}")
    sys.exit(0 if all_rejected else 1)


if __name__ == "__main__":
    main()
