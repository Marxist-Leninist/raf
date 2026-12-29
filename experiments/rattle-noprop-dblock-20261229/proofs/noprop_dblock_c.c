#include <stdint.h>

uint64_t npdb_codebook_orth_ok(uint64_t d, uint64_t min_pair_sq_milli) {
    if (d == 0 || d > 4096) return 0;
    if (min_pair_sq_milli < 1500ULL * d) return 0;
    return 1;
}

uint64_t npdb_edm_schedule_safe_ok(uint64_t w_ce_milli, uint64_t w_base_milli, uint64_t c_skip_milli, uint64_t equiprob_used) {
    if (equiprob_used == 0 || c_skip_milli != 0) return 0;
    if (w_base_milli == 0 || w_base_milli > 1000) return 0;
    if (w_ce_milli < w_base_milli || w_ce_milli > 1000) return 0;
    return 1;
}

uint64_t npdb_simplex_euler_norm_milli(uint64_t z_norm_m, uint64_t u_norm_m, uint64_t eta_m, uint64_t sign_correct) {
    if (sign_correct == 0 || eta_m > 1000 || z_norm_m > 11314 || u_norm_m > 11314) return 0;
    uint64_t keep = 1000ULL - eta_m;
    return (keep * z_norm_m + eta_m * u_norm_m) / 1000ULL;
}

uint64_t npdb_exp_heun_norm_milli(uint64_t z_norm_m, uint64_t d1_norm_m, uint64_t d2_norm_m, uint64_t eta_m) {
    if (eta_m > 1000 || z_norm_m > 11314 || d1_norm_m > 11314 || d2_norm_m > 11314) return 0;
    uint64_t keep = 1000ULL - eta_m;
    return (2ULL * keep * z_norm_m + eta_m * d1_norm_m + eta_m * d2_norm_m) / 2000ULL;
}

uint64_t npdb_mem_o1_ok(uint64_t k_infer, uint64_t bptt_window, uint64_t cap) {
    if (cap > 2 || k_infer <= cap || bptt_window > cap) return 0;
    return 1;
}

uint64_t npdb_split_and_ood_ok(uint64_t b_tr, uint64_t b_va, uint64_t b_te, uint64_t overlap,
                               uint64_t h_tr_max, uint64_t h_ood, uint64_t interm_sup, uint64_t cot_used) {
    if (overlap != 0 || interm_sup != 0 || cot_used != 0) return 0;
    if (b_tr >= 80 || b_va < 80 || b_va >= 90 || b_te < 90 || b_te >= 100) return 0;
    if (h_tr_max == 0 || h_ood <= h_tr_max) return 0;
    return 1;
}

uint64_t npdb_dot_fix_judge_ok(uint64_t naive_bps, uint64_t improved_bps, uint64_t min_gain_bps,
                               uint64_t o1_ok, uint64_t sched_ok, uint64_t orth_ok) {
    if (o1_ok == 0 || sched_ok == 0 || orth_ok == 0) return 0;
    if (naive_bps > 10000 || improved_bps > 10000 || min_gain_bps > 10000) return 0;
    if (improved_bps < naive_bps + min_gain_bps) return 0;
    return 1;
}

uint64_t npdb_depth_wall_judge_ok(uint64_t std_ood_bps, uint64_t rec_ood_bps, uint64_t min_margin_bps,
                                  uint64_t split_ood_ok, uint64_t o1_ok, uint64_t orth_ok) {
    if (split_ood_ok == 0 || o1_ok == 0 || orth_ok == 0) return 0;
    if (std_ood_bps > 10000 || rec_ood_bps > 10000 || min_margin_bps > 10000) return 0;
    if (rec_ood_bps < std_ood_bps + min_margin_bps) return 0;
    return 1;
}
