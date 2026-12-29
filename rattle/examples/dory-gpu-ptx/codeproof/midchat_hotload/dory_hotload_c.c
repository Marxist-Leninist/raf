#include <stdint.h>

uint64_t hotload_plan_action(uint64_t kind, uint64_t validate_ok, uint64_t inflight) {
    if (kind == 0 || kind > 4) return 0;
    if (validate_ok == 0) return 1;
    if (kind == 1) return 2;
    if (kind == 2) return 3;
    if (kind == 3) return inflight > 0 ? 4 : 5;
    return inflight > 0 ? 6 : 7;
}
uint64_t hotload_kills_stream(uint64_t action, uint64_t inflight) {
    return (inflight > 0 && (action == 5 || action == 7)) ? 1 : 0;
}
uint64_t hotload_zero_drop_verified(uint64_t kind, uint64_t validate_ok, uint64_t inflight) {
    return hotload_kills_stream(hotload_plan_action(kind, validate_ok, inflight), inflight);
}
uint64_t hotload_next_gen(uint64_t cur_gen, uint64_t action) {
    int adv = (action == 2 || action == 3 || action == 4 || action == 5 || action == 7);
    return (adv && cur_gen < UINT64_MAX) ? (cur_gen + 1) : cur_gen;
}
uint64_t hotload_preserve_gpu_worker(uint64_t action, uint64_t worker_alive) {
    if (worker_alive == 0) return 0;
    return action == 7 ? 0 : 1;
}
uint64_t hotload_can_retire_gen(uint64_t gen_id, uint64_t active_gen, uint64_t gen_inflight) {
    return (gen_id < active_gen && gen_inflight == 0) ? 1 : 0;
}
uint64_t hotload_route_request_gen(uint64_t active_gen, uint64_t pinned_gen, uint64_t is_continuation) {
    return (is_continuation > 0 && pinned_gen <= active_gen) ? pinned_gen : active_gen;
}
uint64_t hotload_should_supervisor_restart(uint64_t kind) {
    return kind == 4 ? 1 : 0;
}
uint64_t hotload_validate_path_flags(uint64_t has_traversal, uint64_t is_abs, uint64_t in_allowlist) {
    return (has_traversal == 0 && is_abs == 0 && in_allowlist > 0) ? 1 : 0;
}
uint64_t hotload_raf_mmvq_mode_for_dory(uint64_t model_code, uint64_t env_override) {
    if (env_override == 99) return 0;
    if (env_override == 1 || env_override == 2 || env_override == 4) return env_override;
    return (model_code == 6 || model_code == 7 || model_code == 8) ? 2 : 0;
}
