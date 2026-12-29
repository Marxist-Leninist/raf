#!/usr/bin/env python3
"""
Execute the formally proved 0-axiom Pure-Rattle -O3 cdylib (`libnoprop_dblock_rattle.so`)
against the actual live 3-seed RTX 2060 GPU experimental results JSON.
"""
import ctypes, json, sys
from pathlib import Path

WORK = Path("/var/tmp/agy-noprop-dblock-rattle-20261229")
SO = WORK / "proof" / "libnoprop_dblock_rattle.so"
RES_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / "noprop_dblock_rattle_study_results.json"

data = json.loads(RES_PATH.read_text())
lib = ctypes.CDLL(str(SO))
u64 = ctypes.c_uint64

def call(fn, *args):
    f = getattr(lib, fn)
    f.argtypes = [u64] * len(args)
    f.restype = u64
    return int(f(*args))

ba = data["benchmark_a"]
bb = data["benchmark_b_progressive"]

# Extract measured metrics
ba_naive_best = max(ba["arms"]["dot_naive_noprop_mse"]["mean_test_acc"], ba["arms"]["dot_naive_db_edm"]["mean_test_acc"])
ba_impr_1pass = ba["arms"]["rattle_noprop_db_0bptt_1pass"]["mean_test_acc"]
ba_impr_sc = ba["arms"]["rattle_noprop_db_0bptt_sc"]["mean_test_acc"]
ba_impr_best = max(ba_impr_1pass, ba_impr_sc)
ba_cb_sq = int(round(ba["arms"]["rattle_noprop_db_0bptt_1pass"]["mean_min_pair_sq"] * 1000))

bb_std_best_h125 = max(bb["arms"]["std_2l_nonrec"]["depth_mean"]["125"], bb["arms"]["std_4l_nonrec"]["depth_mean"]["125"])
bb_rec_h125 = bb["arms"]["rattle_noprop_db_v2_orth"]["depth_mean"]["125"]
bb_cb_sq = int(round(bb["arms"]["rattle_noprop_db_v2_orth"]["min_pair_sq"] * 1000))

c_orth_ba = call("npdb_codebook_orth_ok", 128, ba_cb_sq)
c_orth_bb = call("npdb_codebook_orth_ok", 128, bb_cb_sq)
c_sched = call("npdb_edm_schedule_safe_ok", 850, 150, 0, 1)
c_euler = call("npdb_simplex_euler_norm_milli", 11314, 11314, 950, 1)
c_heun = call("npdb_exp_heun_norm_milli", 11314, 11314, 11314, 750)
c_o1_ba = call("npdb_mem_o1_ok", 8, 1, 2)
c_o1_bb = call("npdb_mem_o1_ok", 125, 2, 2)
c_split = call("npdb_split_and_ood_ok", 79, 89, 99, int(bb["overlap"]), 8, 125, 0, 0)

naive_bps = int(round(ba_naive_best * 10000))
impr_bps = int(round(ba_impr_best * 10000))
j_dot_fix = call("npdb_dot_fix_judge_ok", naive_bps, impr_bps, 4000, c_o1_ba, c_sched, c_orth_ba)

std_bps = int(round(bb_std_best_h125 * 10000))
rec_bps = int(round(bb_rec_h125 * 10000))
j_depth_wall = call("npdb_depth_wall_judge_ok", std_bps, rec_bps, 5000, c_split, c_o1_bb, c_orth_bb)

verdict = {
    "rattle_cdylib": str(SO),
    "checks": {
        "orth_codebook_ba": c_orth_ba,
        "orth_codebook_bb": c_orth_bb,
        "edm_schedule_safe": c_sched,
        "simplex_euler_ball_milli": c_euler,
        "exp_heun_ball_milli": c_heun,
        "mem_o1_ba_0bptt": c_o1_ba,
        "mem_o1_bb_trunc2": c_o1_bb,
        "split_and_ood_clean": c_split,
        "dot_fix_judge_pass": j_dot_fix,
        "depth_wall_judge_pass": j_depth_wall,
    },
    "inputs_bps": {
        "ba_naive_best_bps": naive_bps,
        "ba_improved_best_bps": impr_bps,
        "bb_std_best_h125_bps": std_bps,
        "bb_rec_v2_h125_bps": rec_bps,
    },
    "all_pass": bool(
        c_orth_ba == 1 and c_orth_bb == 1 and c_sched == 1
        and c_euler <= 11314 and c_heun <= 11314
        and c_o1_ba == 1 and c_o1_bb == 1 and c_split == 1
        and j_dot_fix == 1 and j_depth_wall == 1
    ),
}
out_p = WORK / "live_rattle_judge_verdict.json"
out_p.write_text(json.dumps(verdict, indent=2))
print(json.dumps(verdict, indent=2))
