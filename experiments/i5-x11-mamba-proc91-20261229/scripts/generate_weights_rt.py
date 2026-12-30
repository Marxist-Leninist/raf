#!/usr/bin/env python3
"""Generate Pure-Rattle src/weights.rt deterministically from selected_weights_q8.json + parity_vectors.json."""
import json
import os

MODEL_DIR = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/model_training"
OUT_RT = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/i5-x11-mamba-display/src/weights.rt"


def fmt_1d(arr):
    return "[" + ", ".join(str(int(x)) for x in arr) + "]"


def fmt_2d(mat):
    return "[\n" + ",\n".join("    " + fmt_1d(row) for row in mat) + "\n]"


def main():
    q = json.load(open(os.path.join(MODEL_DIR, "selected_weights_q8.json")))
    vecs = json.load(open(os.path.join(MODEL_DIR, "parity_vectors.json")))

    lines = [
        "//! Quantized Q8 fixed-point weights for the winning Shared-Weight Recurrent Looped",
        "//! Transformer-Mamba Hybrid wake classifier (generated from selected_weights_q8.json).",
        "",
        f"pub const K_LOOPS: usize = {int(q['k_loops'])};",
        f"pub const W_IN_W: [[i32; 6]; 8] = {fmt_2d(q['w_in_w'])};",
        f"pub const W_IN_B: [i32; 8] = {fmt_1d(q['w_in_b'])};",
        f"pub const W_DT_W: [[i32; 8]; 8] = {fmt_2d(q['w_dt_w'])};",
        f"pub const W_DT_B: [i32; 8] = {fmt_1d(q['w_dt_b'])};",
        f"pub const W_B_W: [[i32; 8]; 8] = {fmt_2d(q['w_b_w'])};",
        f"pub const W_B_B: [i32; 8] = {fmt_1d(q['w_b_b'])};",
        f"pub const W_C_W: [[i32; 8]; 8] = {fmt_2d(q['w_c_w'])};",
        f"pub const W_C_B: [i32; 8] = {fmt_1d(q['w_c_b'])};",
        f"pub const W_Q_W: [[i32; 8]; 8] = {fmt_2d(q['w_q_w'])};",
        f"pub const W_K_W: [[i32; 8]; 8] = {fmt_2d(q['w_k_w'])};",
        f"pub const W_V_W: [[i32; 8]; 8] = {fmt_2d(q['w_v_w'])};",
        f"pub const W_O_W: [[i32; 8]; 8] = {fmt_2d(q['w_o_w'])};",
        f"pub const FF1_W: [[i32; 8]; 8] = {fmt_2d(q['ff1_w'])};",
        f"pub const FF1_B: [i32; 8] = {fmt_1d(q['ff1_b'])};",
        f"pub const FF2_W: [[i32; 8]; 8] = {fmt_2d(q['ff2_w'])};",
        f"pub const FF2_B: [i32; 8] = {fmt_1d(q['ff2_b'])};",
        f"pub const HEAD_W: [i32; 16] = {fmt_1d(q['head_w'])};",
        f"pub const HEAD_B: i32 = {int(q['head_b'])};",
        "",
        "/// Embedded deterministic bit-exact Q8 parity vectors across all wake regimes (ID + OOD).",
        f"pub const N_PARITY: usize = {len(vecs)};",
        f"pub const PARITY_WINDOWS: [[[i32; 6]; 8]; {len(vecs)}] = [",
    ]
    for v in vecs:
        lines.append("    " + fmt_2d(v["features"]).replace("\n", "\n    ") + ",")
    lines.append("];")
    lines.append(f"pub const PARITY_EXPECTED_ACTION: [u8; {len(vecs)}] = " + fmt_1d([v["expected_action"] for v in vecs]) + ";")
    lines.append(f"pub const PARITY_EXPECTED_LOGIT: [i32; {len(vecs)}] = " + fmt_1d([v["expected_logit_q8"] for v in vecs]) + ";")
    open(OUT_RT, "w").write("\n".join(lines) + "\n")
    print(f"Generated {OUT_RT}: K={q['k_loops']}, parity_vectors={len(vecs)}")


if __name__ == "__main__":
    main()
