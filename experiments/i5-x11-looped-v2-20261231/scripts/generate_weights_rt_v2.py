#!/usr/bin/env python3
"""Generate Pure-Rattle src/weights.rt deterministically from selected_weights_v2_q8.json + parity_vectors_v2.json."""
import argparse
import json
import os


def fmt_1d(arr):
    return "[" + ", ".join(str(int(x)) for x in arr) + "]"


def fmt_2d(mat):
    return "[\n" + ",\n".join("    " + fmt_1d(row) for row in mat) + "\n]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-rt", required=True)
    args = ap.parse_args()

    q = json.load(open(os.path.join(args.model_dir, "selected_weights_v2_q8.json")))
    vecs = json.load(open(os.path.join(args.model_dir, "parity_vectors_v2.json")))
    k_loops = int(q["k_loops"])

    lines = [
        "//! Quantized Q8 fixed-point weights for the winning ELR Shared-Weight Recurrent Looped",
        "//! Transformer-Mamba Hybrid v2 wake classifier (generated from selected_weights_v2_q8.json).",
        "",
        f"pub const K_LOOPS: usize = {k_loops};",
        f"pub const DEFAULT_SENSITIVITY_Q8: i64 = {int(q['default_sensitivity_q8'])};",
        f"pub const W_IN_W: [[i32; 8]; 12] = {fmt_2d(q['w_in_w'])};",
        f"pub const W_IN_B: [i32; 12] = {fmt_1d(q['w_in_b'])};",
        f"pub const W_DT_W: [[i32; 12]; 12] = {fmt_2d(q['w_dt_w'])};",
        f"pub const W_DT_B: [i32; 12] = {fmt_1d(q['w_dt_b'])};",
        f"pub const W_B_W: [[i32; 12]; 12] = {fmt_2d(q['w_b_w'])};",
        f"pub const W_B_B: [i32; 12] = {fmt_1d(q['w_b_b'])};",
        f"pub const W_C_W: [[i32; 12]; 12] = {fmt_2d(q['w_c_w'])};",
        f"pub const W_C_B: [i32; 12] = {fmt_1d(q['w_c_b'])};",
        f"pub const W_Q_W: [[i32; 12]; 12] = {fmt_2d(q['w_q_w'])};",
        f"pub const W_K_W: [[i32; 12]; 12] = {fmt_2d(q['w_k_w'])};",
        f"pub const W_V_W: [[i32; 12]; 12] = {fmt_2d(q['w_v_w'])};",
        f"pub const W_O_W: [[i32; 12]; 12] = {fmt_2d(q['w_o_w'])};",
        f"pub const FF1_W: [[i32; 12]; 16] = {fmt_2d(q['ff1_w'])};",
        f"pub const FF1_B: [i32; 16] = {fmt_1d(q['ff1_b'])};",
        f"pub const FF2_W: [[i32; 16]; 12] = {fmt_2d(q['ff2_w'])};",
        f"pub const FF2_B: [i32; 12] = {fmt_1d(q['ff2_b'])};",
        f"pub const REINJ_GATE: [[i32; 12]; {k_loops}] = {fmt_2d(q['reinj_gate'])};",
        f"pub const STEP_BIAS: [[i32; 12]; {k_loops}] = {fmt_2d(q['step_bias'])};",
        f"pub const LOOP_ALPHA: [[i32; 12]; {k_loops}] = {fmt_2d(q['loop_alpha'])};",
        f"pub const DEPTH_WEIGHT_Q8: [i32; {k_loops}] = {fmt_1d(q['depth_weight_q8'])};",
        f"pub const HEAD_W: [i32; 36] = {fmt_1d(q['head_w'])};",
        f"pub const HEAD_B: i32 = {int(q['head_b'])};",
        "",
        "/// Embedded deterministic bit-exact Q8 parity vectors across all ID + OOD wake regimes.",
        f"pub const N_PARITY: usize = {len(vecs)};",
        f"pub const PARITY_WINDOWS: [[[i32; 8]; 8]; {len(vecs)}] = [",
    ]
    for v in vecs:
        lines.append("    " + fmt_2d(v["bins"]).replace("\n", "\n    ") + ",")
    lines.append("];")
    lines.append(f"pub const PARITY_EXPECTED_ACTION: [u8; {len(vecs)}] = " + fmt_1d([v["expected_action"] for v in vecs]) + ";")
    lines.append(f"pub const PARITY_EXPECTED_LOGIT: [i32; {len(vecs)}] = " + fmt_1d([v["expected_logit_q8"] for v in vecs]) + ";")
    os.makedirs(os.path.dirname(args.out_rt), exist_ok=True)
    open(args.out_rt, "w").write("\n".join(lines) + "\n")
    print(f"Generated {args.out_rt}: K={k_loops}, default_sens_q8={q['default_sensitivity_q8']}, parity_vectors={len(vecs)}")


if __name__ == "__main__":
    main()
