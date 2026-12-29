#include <stdint.h>
uint64_t dory_q6k_ql_offset(uint64_t lane) { return lane >= 32 ? 0 : lane * 4; }
uint64_t dory_q6k_qh_offset(uint64_t lane) { return lane >= 32 ? 128 : 128 + (lane / 16) * 32 + (lane % 8) * 4; }
uint64_t dory_q6k_scale_lo_offset(uint64_t lane) { return lane >= 32 ? 192 : 192 + (lane / 16) * 8 + ((lane / 8) % 2) * 2 + ((lane % 8) / 4); }
uint64_t dory_q6k_x_hi_offset(uint64_t lane) { return lane >= 32 ? 0 : ((lane / 16) * 4 + 2 + ((lane / 8) % 2)) * 36 + 4 + (lane % 8) * 4; }
uint64_t dory_q6k_unpack_u6(uint64_t ql_nib, uint64_t qh_2b) { return (ql_nib >= 16 || qh_2b >= 4) ? 0 : ql_nib + 16 * qh_2b; }
uint64_t dory_v3_dp4a_bias_bound(uint64_t sum_abs_x) { return sum_abs_x > 512 ? 0 : sum_abs_x * 32; }
uint64_t dory_q8_0_block_offset(uint64_t blk, uint64_t q_word) { return (blk > 4096 || q_word >= 8) ? 0 : blk * 34 + 2 + q_word * 4; }
uint64_t dory_mmvq_select_variant(uint64_t nrows, uint64_t mode) {
    if (mode == 1) return 1;
    if (mode == 2) return 2;
    if (mode == 4) return 4;
    if (nrows < 512) return 1;
    if (nrows < 12288) return 2;
    return 4;
}
uint64_t dory_mmvq_grid_x(uint64_t nrows, uint64_t variant) {
    if (nrows == 0 || nrows > 262144) return 0;
    if (variant == 1) return nrows;
    if (variant == 2) return (nrows + 7) / 8;
    if (variant == 4) return (nrows + 15) / 16;
    return 0;
}
uint64_t dory_kv_kib_per_tok(uint64_t kv_mode, uint64_t loops) {
    if (kv_mode > 2 || loops == 0 || loops > 4) return 0;
    static const uint64_t t[3][4] = {{7,10,14,17},{13,19,26,32},{24,36,48,60}};
    return t[kv_mode][loops - 1];
}
