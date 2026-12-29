#include "raf-mmvq.cuh"
#include "raf-mmvq-ptx.cuh"

#include <atomic>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

using pfn_cuCtxGetCurrent     = CUresult (CUDAAPI *)(CUcontext *);
using pfn_cuModuleLoadDataEx  = CUresult (CUDAAPI *)(CUmodule *, const void *, unsigned int, CUjit_option *, void **);
using pfn_cuModuleGetFunction = CUresult (CUDAAPI *)(CUfunction *, CUmodule, const char *);
using pfn_cuLaunchKernel      = CUresult (CUDAAPI *)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                     unsigned int, unsigned int, unsigned int,
                                                     unsigned int, CUstream, void **, void **);

struct raf_cuda_driver {
    bool loaded = false;
    bool ok = false;
    pfn_cuCtxGetCurrent     ctx_get = nullptr;
    pfn_cuModuleLoadDataEx  mod_load = nullptr;
    pfn_cuModuleGetFunction mod_fn = nullptr;
    pfn_cuLaunchKernel      launch = nullptr;

    bool init() {
        if (loaded) return ok;
        loaded = true;
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("nvcuda.dll");
        if (!h) return false;
        ctx_get  = reinterpret_cast<pfn_cuCtxGetCurrent>(GetProcAddress(h, "cuCtxGetCurrent"));
        mod_load = reinterpret_cast<pfn_cuModuleLoadDataEx>(GetProcAddress(h, "cuModuleLoadDataEx"));
        mod_fn   = reinterpret_cast<pfn_cuModuleGetFunction>(GetProcAddress(h, "cuModuleGetFunction"));
        launch   = reinterpret_cast<pfn_cuLaunchKernel>(GetProcAddress(h, "cuLaunchKernel"));
#else
        void * h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return false;
        ctx_get  = reinterpret_cast<pfn_cuCtxGetCurrent>(dlsym(h, "cuCtxGetCurrent"));
        mod_load = reinterpret_cast<pfn_cuModuleLoadDataEx>(dlsym(h, "cuModuleLoadDataEx"));
        mod_fn   = reinterpret_cast<pfn_cuModuleGetFunction>(dlsym(h, "cuModuleGetFunction"));
        launch   = reinterpret_cast<pfn_cuLaunchKernel>(dlsym(h, "cuLaunchKernel"));
#endif
        ok = ctx_get && mod_load && mod_fn && launch;
        return ok;
    }
};

struct raf_mmvq_slot {
    // Publish this key last; an acquire reader then sees complete immutable handles.
    std::atomic<CUcontext> ctx{nullptr};
    CUmodule mod = nullptr;
    CUfunction fn_q6k_1row = nullptr;
    CUfunction fn_q6k_2row = nullptr;
    CUfunction fn_q6k_4row = nullptr;
    CUfunction fn_q8_0_1row = nullptr;
    CUfunction fn_q8_0_2row = nullptr;
    CUfunction fn_q8_0_4row = nullptr;
    bool failed = false;
};

struct raf_mmvq_registry {
    std::mutex mu;
    raf_cuda_driver drv;
    std::once_flag driver_once;
    std::atomic<bool> driver_ready{false};
    std::array<raf_mmvq_slot, 16> slots{};
    std::atomic<uint64_t> q6k_calls{0};
    std::atomic<uint64_t> q8_0_calls{0};
};

raf_mmvq_registry & registry() {
    static auto * reg = new raf_mmvq_registry();
    return *reg;
}

bool env_is_zero(const char * name) {
    const char * v = std::getenv(name);
    return v && std::strcmp(v, "0") == 0;
}

bool env_is_one(const char * name) {
    const char * v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}

int env_mode() {
    static const int mode = []() -> int {
        const char * v = std::getenv("GGML_CUDA_RAF_MMVQ_MODE");
        if (!v) return 0; // auto (proved dory_mmvq_select_variant)
        if (std::strcmp(v, "1row") == 0) return 1;
        if (std::strcmp(v, "2row") == 0) return 2;
        if (std::strcmp(v, "4row") == 0) return 4;
        return 0;
    }();
    return mode;
}

int64_t env_4row_min() {
    static const int64_t val = []() -> int64_t {
        const char * v = std::getenv("GGML_CUDA_RAF_MMVQ_4ROW_MIN");
        if (!v || !*v) return 12288; // proved default: 12288 (ffn_up + lm_head)
        long long n = std::strtoll(v, nullptr, 10);
        return n > 0 ? static_cast<int64_t>(n) : 12288;
    }();
    return val;
}

// Matches proved `dory_mmvq_select_variant` from `dory_raf_mmvq_proved.rt`
inline int select_variant(int64_t nrows_x, int mode, int64_t four_row_min, bool even_aligned) {
    if (!even_aligned) return 1;
    if (mode == 1) return 1;
    if (mode == 2) return (nrows_x < 512) ? 1 : 2;
    if (mode == 4) return (nrows_x < 512) ? 1 : 4;
    if (nrows_x < 512) return 1;
    if (nrows_x < four_row_min) return 2;
    return 4;
}

raf_mmvq_slot * get_slot_for_current_ctx() {
    auto & reg = registry();
    std::call_once(reg.driver_once, [&reg] {
        const bool ok = reg.drv.init();
        reg.driver_ready.store(ok, std::memory_order_release);
    });
    if (!reg.driver_ready.load(std::memory_order_acquire)) return nullptr;
    CUcontext cur = nullptr;
    if (reg.drv.ctx_get(&cur) != CUDA_SUCCESS || cur == nullptr) return nullptr;

    for (auto & s : reg.slots) {
        if (s.ctx.load(std::memory_order_acquire) == cur) return s.failed ? nullptr : &s;
    }

    std::lock_guard<std::mutex> lock(reg.mu);
    for (auto & s : reg.slots) {
        if (s.ctx.load(std::memory_order_acquire) == cur) return s.failed ? nullptr : &s;
    }
    for (auto & s : reg.slots) {
        if (s.ctx.load(std::memory_order_relaxed) == nullptr) {
            unsigned int opt_level = 3;
            CUjit_option opts[1] = { CU_JIT_OPTIMIZATION_LEVEL };
            void * vals[1] = { reinterpret_cast<void *>(static_cast<uintptr_t>(opt_level)) };
            CUresult r = reg.drv.mod_load(&s.mod, ggml_cuda_raf_mmvq_ptx(), 1, opts, vals);
            if (r != CUDA_SUCCESS) {
                s.failed = true;
                s.ctx.store(cur, std::memory_order_release);
                std::fprintf(stderr, "RAF_MMVQ: cuModuleLoadDataEx failed (%d)\n", int(r));
                std::fflush(stderr);
                return nullptr;
            }
            if (reg.drv.mod_fn(&s.fn_q6k_1row, s.mod, "raf_ggml_q6k_dp4a_1row_4w") != CUDA_SUCCESS ||
                reg.drv.mod_fn(&s.fn_q6k_2row, s.mod, "raf_ggml_q6k_dp4a_2row") != CUDA_SUCCESS ||
                reg.drv.mod_fn(&s.fn_q6k_4row, s.mod, "raf_ggml_q6k_dp4a_4row") != CUDA_SUCCESS ||
                reg.drv.mod_fn(&s.fn_q8_0_1row, s.mod, "raf_ggml_q8_0_dp4a_1row_4w") != CUDA_SUCCESS ||
                reg.drv.mod_fn(&s.fn_q8_0_2row, s.mod, "raf_ggml_q8_0_dp4a_2row") != CUDA_SUCCESS ||
                reg.drv.mod_fn(&s.fn_q8_0_4row, s.mod, "raf_ggml_q8_0_dp4a_4row") != CUDA_SUCCESS) {
                s.failed = true;
                s.ctx.store(cur, std::memory_order_release);
                std::fprintf(stderr, "RAF_MMVQ: cuModuleGetFunction failed\n");
                std::fflush(stderr);
                return nullptr;
            }
            std::fprintf(stderr, "RAF_MMVQ: loaded pure-Rattle v3 SM75+ Q6_K/Q8_0 PTX (sha256=%s, mode=%d, 4row_min=%lld)\n",
                         ggml_cuda_raf_mmvq_ptx_sha256, env_mode(), (long long)env_4row_min());
            std::fflush(stderr);
            s.ctx.store(cur, std::memory_order_release);
            return &s;
        }
    }
    return nullptr;
}

} // namespace

bool ggml_cuda_raf_mmvq_enabled() {
    static const bool enabled = !env_is_zero("GGML_CUDA_RAF_MMVQ");
    return enabled;
}

void ggml_cuda_raf_mmvq_prepare() {
    if (ggml_cuda_raf_mmvq_enabled()) {
        (void) get_slot_for_current_ctx();
    }
}

bool ggml_cuda_raf_mmvq_try_launch(
    ggml_backend_cuda_context & ctx,
    const void * vx,
    ggml_type type_x,
    const void * vy_q8_1,
    float * dst,
    int64_t ncols_x,
    int64_t nrows_x,
    int64_t ncols_dst,
    int64_t stride_row_x,
    int64_t ne02,
    int64_t nchannels_y,
    int64_t nchannels_dst,
    int64_t ne03,
    int64_t ne3,
    const int32_t * ids,
    const ggml_cuda_mm_fusion_args_device & fusion,
    cudaStream_t stream) {

    GGML_UNUSED(ctx);
    if (!ggml_cuda_raf_mmvq_enabled()) return false;
    if (ncols_dst != 1 || ids != nullptr) return false;
    if (ne02 != 1 || nchannels_y != 1 || nchannels_dst != 1 || ne03 != 1 || ne3 != 1) return false;
    if (fusion.x_bias || fusion.gate || fusion.gate_bias || fusion.x_scale || fusion.gate_scale) return false;
    if (nrows_x <= 0 || ncols_x <= 0) return false;

    const bool is_q6k  = (type_x == GGML_TYPE_Q6_K) && (ncols_x % QK_K == 0) && (stride_row_x == ncols_x / QK_K);
    const bool is_q8_0 = (type_x == GGML_TYPE_Q8_0) && (ncols_x % QK8_0 == 0) && (stride_row_x == ncols_x / QK8_0);
    if (!is_q6k && !is_q8_0) return false;

    static const bool q6k_only  = env_is_one("GGML_CUDA_RAF_MMVQ_Q6K_ONLY");
    static const bool q8_0_only = env_is_one("GGML_CUDA_RAF_MMVQ_Q8_0_ONLY");
    if (q6k_only && !is_q6k) return false;
    if (q8_0_only && !is_q8_0) return false;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);

    auto & reg = registry();
    raf_mmvq_slot * slot = nullptr;
    if (capturing) {
        // Capture must never wait for initialization or load a module.
        if (!reg.driver_ready.load(std::memory_order_acquire)) return false;
        CUcontext cur = nullptr;
        if (reg.drv.ctx_get(&cur) != CUDA_SUCCESS || !cur) return false;
        for (auto & s : reg.slots) {
            if (s.ctx.load(std::memory_order_acquire) == cur) { slot = s.failed ? nullptr : &s; break; }
        }
        if (!slot) return false;
    } else {
        slot = get_slot_for_current_ctx();
        if (!slot) return false;
    }

    uint32_t n_rows = static_cast<uint32_t>(nrows_x);
    uint32_t nb     = static_cast<uint32_t>(is_q6k ? (ncols_x / QK_K) : (ncols_x / QK8_0));
    const void * p_w = vx;
    const void * p_x = vy_q8_1;
    void * p_y = dst;
    void * params[5] = { &p_w, &p_x, &p_y, &n_rows, &nb };

    const bool even_aligned = ((nb & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(vx) & 3u) == 0u);
    const int variant = select_variant(nrows_x, env_mode(), env_4row_min(), even_aligned);

    unsigned int grid_x = (variant == 1) ? n_rows : (variant == 2 ? ((n_rows + 7u) / 8u) : ((n_rows + 15u) / 16u));
    unsigned int smem   = (variant == 1) ? 16u : 0u;
    CUfunction fn = is_q6k
        ? (variant == 1 ? slot->fn_q6k_1row : (variant == 2 ? slot->fn_q6k_2row : slot->fn_q6k_4row))
        : (variant == 1 ? slot->fn_q8_0_1row : (variant == 2 ? slot->fn_q8_0_2row : slot->fn_q8_0_4row));

    CUresult r = reg.drv.launch(fn, grid_x, 1, 1, 128, 1, 1, smem, reinterpret_cast<CUstream>(stream), params, nullptr);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "RAF_MMVQ: cuLaunchKernel failed (%d)\n", int(r));
        std::fflush(stderr);
        return false;
    }

    static const bool log_counts = env_is_one("GGML_CUDA_RAF_MMVQ_LOG");
    if (log_counts) {
        uint64_t c = is_q6k ? ++reg.q6k_calls : ++reg.q8_0_calls;
        if (c == 1 || c == 50 || c == 100 || (c % 5000) == 0) {
            std::fprintf(stderr, "RAF_MMVQ: %s_%dr launches=%llu (nrows=%u nb=%u cap=%d)\n",
                is_q6k ? "Q6_K" : "Q8_0", variant,
                (unsigned long long)c, n_rows, nb, int(capturing));
            std::fflush(stderr);
        }
    }
    return true;
}

#else

bool ggml_cuda_raf_mmvq_enabled() { return false; }
void ggml_cuda_raf_mmvq_prepare() {}
bool ggml_cuda_raf_mmvq_try_launch(
    ggml_backend_cuda_context &, const void *, ggml_type, const void *, float *,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    const int32_t *, const ggml_cuda_mm_fusion_args_device &, cudaStream_t) {
    return false;
}

#endif
