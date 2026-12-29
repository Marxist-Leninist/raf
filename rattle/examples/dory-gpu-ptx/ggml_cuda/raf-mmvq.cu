#include "raf-mmvq.cuh"
#include "raf-mmvq-ptx.cuh"

#include <array>
#include <atomic>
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
    // Publish ctx LAST with memory_order_release so acquire readers see complete immutable handles.
    std::atomic<CUcontext> ctx{nullptr};
    CUmodule mod = nullptr;
    CUfunction fn_q4k_1row  = nullptr;
    CUfunction fn_q4k_2row  = nullptr;
    CUfunction fn_q4k_4row  = nullptr;
    CUfunction fn_q5k_1row  = nullptr;
    CUfunction fn_q5k_2row  = nullptr;
    CUfunction fn_q5k_4row  = nullptr;
    CUfunction fn_q6k_1row  = nullptr;
    CUfunction fn_q6k_2row  = nullptr;
    CUfunction fn_q6k_4row  = nullptr;
    CUfunction fn_q8_0_1row = nullptr;
    CUfunction fn_q8_0_2row = nullptr;
    CUfunction fn_q8_0_4row = nullptr;
    CUfunction fn_bf16_1row = nullptr;
    CUfunction fn_bf16_2row = nullptr;
    CUfunction fn_bf16_4row = nullptr;
    bool failed = false;
};

struct raf_mmvq_registry {
    std::mutex mu;
    raf_cuda_driver drv;
    std::once_flag driver_once;
    std::atomic<bool> driver_ready{false};
    std::array<raf_mmvq_slot, 16> slots{};
    std::atomic<uint64_t> q4k_calls{0};
    std::atomic<uint64_t> q5k_calls{0};
    std::atomic<uint64_t> q6k_calls{0};
    std::atomic<uint64_t> q8_0_calls{0};
    std::atomic<uint64_t> bf16_calls{0};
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

int detect_cuda_cc() {
#if defined(WARP_SIZE)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return 0;
    return major * 10 + minor;
#else
    return 0;
#endif
}

// Bitmask: bit0=Q4_K, bit1=Q5_K, bit2=Q6_K, bit3=Q8_0, bit4=BF16.
// Runtime SM-aware auto-default based on physical GPU qualification:
//  - SM 87 (Jetson AGX Orin): BF16 enabled by default (+10.6% measured over stock mmvf.cu, bit-exact parity);
//    quantized formats stay on stock Ampere mmvq/mmq_few unless opted in via GGML_CUDA_RAF_MMVQ_FMTS.
//  - SM 75 (Turing RTX 2060 / GTX 1660S) & others: Q6_K + Q8_0 (+11.8% Q6_K / +9.2% Q7_K_M measured) + BF16.
uint32_t env_fmt_mask() {
    static const uint32_t mask = []() -> uint32_t {
        if (const char * f = std::getenv("GGML_CUDA_RAF_MMVQ_FMTS")) {
            uint32_t m = 0;
            if (std::strstr(f, "all"))  return 0x1Fu;
            if (std::strstr(f, "q4k") || std::strstr(f, "q4_k")) m |= 1u << 0;
            if (std::strstr(f, "q5k") || std::strstr(f, "q5_k")) m |= 1u << 1;
            if (std::strstr(f, "q6k") || std::strstr(f, "q6_k")) m |= 1u << 2;
            if (std::strstr(f, "q8_0") || std::strstr(f, "q80")) m |= 1u << 3;
            if (std::strstr(f, "bf16")) m |= 1u << 4;
            return m;
        }
        if (const char * v = std::getenv("GGML_CUDA_RAF_MMVQ_MASK")) {
            return static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
        }
        const int cc = detect_cuda_cc();
        if (cc == 87) {
            return (1u << 4); // BF16 default on Jetson AGX Orin SM 87
        }
        return (1u << 2) | (1u << 3) | (1u << 4); // Q6_K + Q8_0 + BF16 default on Turing SM 75 & others
    }();
    return mask;
}

int env_mode() {
    static const int mode = []() -> int {
        const char * v = std::getenv("GGML_CUDA_RAF_MMVQ_MODE");
        if (!v) return 0; // auto
        if (std::strcmp(v, "1row") == 0) return 1;
        if (std::strcmp(v, "2row") == 0) return 2;
        if (std::strcmp(v, "4row") == 0) return 4;
        return 0;
    }();
    return mode;
}

int64_t env_4row_min() {
    static const int64_t v = []() -> int64_t {
        const char * s = std::getenv("GGML_CUDA_RAF_MMVQ_4ROW_MIN");
        if (!s || !*s) return 12288;
        int64_t n = std::strtoll(s, nullptr, 10);
        return n > 0 ? n : 12288;
    }();
    return v;
}

int64_t env_bf16_4row_min() {
    static const int64_t v = []() -> int64_t {
        const char * s = std::getenv("GGML_CUDA_RAF_BF16_4ROW_MIN");
        if (!s || !*s) return 4096;
        int64_t n = std::strtoll(s, nullptr, 10);
        return n > 0 ? n : 4096;
    }();
    return v;
}

int select_variant_q6_q8(int64_t nrows_x, int mode, int64_t min_4row, bool even_aligned) {
    if (!even_aligned) return 1;
    if (mode == 1 || mode == 2 || mode == 4) return mode;
    if (nrows_x < 512) return 1;
    if (nrows_x >= min_4row) return 4;
    return 2;
}

int select_variant_q4_q5(int64_t nrows_x, int mode, int64_t min_4row) {
    if (mode == 1 || mode == 2 || mode == 4) return mode;
    if (nrows_x < 512) return 1;
    if (nrows_x >= min_4row) return 4;
    return 2;
}

int select_variant_bf16(int64_t nrows_x, int mode, int64_t min_4row) {
    if (mode == 1 || mode == 2 || mode == 4) return mode;
    if (nrows_x < 512) return 1;
    if (nrows_x >= min_4row) return 4;
    return 2;
}

raf_mmvq_slot * get_slot_for_current_ctx() {
    auto & reg = registry();
    std::call_once(reg.driver_once, [&reg] {
        const bool ok = reg.drv.init();
        reg.driver_ready.store(ok, std::memory_order_release);
    });
    if (!reg.driver_ready.load(std::memory_order_acquire)) return nullptr;

    CUcontext cur = nullptr;
    if (reg.drv.ctx_get(&cur) != CUDA_SUCCESS || !cur) return nullptr;

    for (auto & s : reg.slots) {
        if (s.ctx.load(std::memory_order_acquire) == cur) {
            return s.failed ? nullptr : &s;
        }
    }

    std::lock_guard<std::mutex> lock(reg.mu);
    for (auto & s : reg.slots) {
        if (s.ctx.load(std::memory_order_acquire) == cur) {
            return s.failed ? nullptr : &s;
        }
    }
    for (auto & s : reg.slots) {
        if (s.ctx.load(std::memory_order_relaxed) == nullptr) {
            CUjit_option opts[1] = { CU_JIT_OPTIMIZATION_LEVEL };
            void * vals[1] = { reinterpret_cast<void *>(static_cast<uintptr_t>(4)) };
            CUresult r = reg.drv.mod_load(&s.mod, ggml_cuda_raf_mmvq_ptx_bytes, 1, opts, vals);
            if (r != CUDA_SUCCESS) {
                std::fprintf(stderr, "RAF_MMVQ: cuModuleLoadDataEx failed (%d)\n", int(r));
                std::fflush(stderr);
                s.failed = true;
                s.ctx.store(cur, std::memory_order_release);
                return nullptr;
            }
            bool ok = true;
            ok = ok && (reg.drv.mod_fn(&s.fn_q4k_1row,  s.mod, "raf_ggml_q4k_dp4a_1row_4w") == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q4k_2row,  s.mod, "raf_ggml_q4k_dp4a_2row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q4k_4row,  s.mod, "raf_ggml_q4k_dp4a_4row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q5k_1row,  s.mod, "raf_ggml_q5k_dp4a_1row_4w") == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q5k_2row,  s.mod, "raf_ggml_q5k_dp4a_2row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q5k_4row,  s.mod, "raf_ggml_q5k_dp4a_4row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_1row,  s.mod, "raf_ggml_q6k_dp4a_1row_4w") == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_2row,  s.mod, "raf_ggml_q6k_dp4a_2row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_4row,  s.mod, "raf_ggml_q6k_dp4a_4row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q8_0_1row, s.mod, "raf_ggml_q8_0_dp4a_1row_4w") == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q8_0_2row, s.mod, "raf_ggml_q8_0_dp4a_2row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q8_0_4row, s.mod, "raf_ggml_q8_0_dp4a_4row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_bf16_1row, s.mod, "raf_ggml_bf16_vec_1row_4w") == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_bf16_2row, s.mod, "raf_ggml_bf16_vec_2row")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_bf16_4row, s.mod, "raf_ggml_bf16_vec_4row")    == CUDA_SUCCESS);
            if (!ok) {
                std::fprintf(stderr, "RAF_MMVQ: cuModuleGetFunction failed\n");
                std::fflush(stderr);
                s.failed = true;
                s.ctx.store(cur, std::memory_order_release);
                return nullptr;
            }
            if (env_is_one("GGML_CUDA_RAF_MMVQ_LOG")) {
                std::fprintf(stderr, "RAF_MMVQ: loaded v4 unified 17-kernel PTX sha256=%s cc=%d mask=0x%x mode=%d\n",
                             ggml_cuda_raf_mmvq_ptx_sha256, detect_cuda_cc(), env_fmt_mask(), env_mode());
                std::fflush(stderr);
            }
            s.ctx.store(cur, std::memory_order_release);
            return &s;
        }
    }
    return nullptr;
}

raf_mmvq_slot * get_slot_fast(cudaStream_t stream, bool & capturing_out) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
    capturing_out = capturing;
    auto & reg = registry();
    if (capturing) {
        if (!reg.driver_ready.load(std::memory_order_acquire)) return nullptr;
        CUcontext cur = nullptr;
        if (reg.drv.ctx_get(&cur) != CUDA_SUCCESS || !cur) return nullptr;
        for (auto & s : reg.slots) {
            if (s.ctx.load(std::memory_order_acquire) == cur) return s.failed ? nullptr : &s;
        }
        return nullptr;
    }
    return get_slot_for_current_ctx();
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

bool ggml_cuda_raf_should_bypass_mmq_few(ggml_type type_x, int64_t ncols_x, int64_t nrows_x, int64_t ne11) {
    if (ne11 != 1 || nrows_x <= 0 || ncols_x <= 0) return false;
    if (!ggml_cuda_raf_mmvq_enabled()) return false;
    static const bool bypass = env_is_one("GGML_CUDA_RAF_BYPASS_MMQ_FEW");
    if (!bypass) return false;
    const uint32_t mask = env_fmt_mask();
#if defined(WARP_SIZE)
    if ((mask & (1u << 0)) && type_x == GGML_TYPE_Q4_K && (ncols_x % QK_K == 0)) return true;
    if ((mask & (1u << 1)) && type_x == GGML_TYPE_Q5_K && (ncols_x % QK_K == 0)) return true;
#endif
    if ((mask & (1u << 2)) && type_x == GGML_TYPE_Q6_K && (ncols_x % QK_K == 0)) return true;
    if ((mask & (1u << 3)) && type_x == GGML_TYPE_Q8_0 && (ncols_x % QK8_0 == 0)) return true;
    return false;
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

    const uint32_t mask = env_fmt_mask();
#if defined(WARP_SIZE)
    const bool is_q4k  = (mask & (1u << 0)) && (type_x == GGML_TYPE_Q4_K) && (ncols_x % QK_K == 0) && (stride_row_x == ncols_x / QK_K);
    const bool is_q5k  = (mask & (1u << 1)) && (type_x == GGML_TYPE_Q5_K) && (ncols_x % QK_K == 0) && (stride_row_x == ncols_x / QK_K);
#else
    const bool is_q4k  = false;
    const bool is_q5k  = false;
#endif
    const bool is_q6k  = (mask & (1u << 2)) && (type_x == GGML_TYPE_Q6_K) && (ncols_x % QK_K == 0) && (stride_row_x == ncols_x / QK_K);
    const bool is_q8_0 = (mask & (1u << 3)) && (type_x == GGML_TYPE_Q8_0) && (ncols_x % QK8_0 == 0) && (stride_row_x == ncols_x / QK8_0);
    if (!is_q4k && !is_q5k && !is_q6k && !is_q8_0) return false;

    static const bool q6k_only  = env_is_one("GGML_CUDA_RAF_MMVQ_Q6K_ONLY");
    static const bool q8_0_only = env_is_one("GGML_CUDA_RAF_MMVQ_Q8_0_ONLY");
    if (q6k_only && !is_q6k) return false;
    if (q8_0_only && !is_q8_0) return false;

    bool capturing = false;
    raf_mmvq_slot * slot = get_slot_fast(stream, capturing);
    if (!slot) return false;

    uint32_t n_rows = static_cast<uint32_t>(nrows_x);
    uint32_t nb     = static_cast<uint32_t>(is_q8_0 ? (ncols_x / QK8_0) : (ncols_x / QK_K));
    const void * p_w = vx;
    const void * p_x = vy_q8_1;
    void * p_y = dst;
    void * params[5] = { &p_w, &p_x, &p_y, &n_rows, &nb };

    const bool even_aligned = ((nb & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(vx) & 3u) == 0u);
    const int variant = (is_q6k || is_q8_0)
        ? select_variant_q6_q8(nrows_x, env_mode(), env_4row_min(), even_aligned)
        : select_variant_q4_q5(nrows_x, env_mode(), env_4row_min());

    unsigned int grid_x = (variant == 1) ? n_rows : (variant == 2 ? ((n_rows + 7u) / 8u) : ((n_rows + 15u) / 16u));
    unsigned int smem   = (variant == 1) ? 16u : 0u;
    CUfunction fn = nullptr;
    if (is_q4k)      fn = (variant == 1) ? slot->fn_q4k_1row  : (variant == 2 ? slot->fn_q4k_2row  : slot->fn_q4k_4row);
    else if (is_q5k) fn = (variant == 1) ? slot->fn_q5k_1row  : (variant == 2 ? slot->fn_q5k_2row  : slot->fn_q5k_4row);
    else if (is_q6k) fn = (variant == 1) ? slot->fn_q6k_1row  : (variant == 2 ? slot->fn_q6k_2row  : slot->fn_q6k_4row);
    else             fn = (variant == 1) ? slot->fn_q8_0_1row : (variant == 2 ? slot->fn_q8_0_2row : slot->fn_q8_0_4row);

    CUresult r = registry().drv.launch(fn, grid_x, 1, 1, 128, 1, 1, smem, reinterpret_cast<CUstream>(stream), params, nullptr);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "RAF_MMVQ: cuLaunchKernel failed (%d)\n", int(r));
        std::fflush(stderr);
        return false;
    }

    static const bool log_counts = env_is_one("GGML_CUDA_RAF_MMVQ_LOG");
    if (log_counts) {
        uint64_t c = is_q4k ? ++registry().q4k_calls : is_q5k ? ++registry().q5k_calls : is_q6k ? ++registry().q6k_calls : ++registry().q8_0_calls;
        if (c == 1 || c == 50 || c == 100 || (c % 5000) == 0) {
            const char * tn = is_q4k ? "Q4_K" : is_q5k ? "Q5_K" : is_q6k ? "Q6_K" : "Q8_0";
            std::fprintf(stderr, "RAF_MMVQ: %s_%dr launches=%llu (nrows=%u nb=%u cap=%d)\n",
                tn, variant, (unsigned long long)c, n_rows, nb, int(capturing));
            std::fflush(stderr);
        }
    }
    return true;
}

bool ggml_cuda_raf_bf16_try_launch(
    ggml_backend_cuda_context & ctx,
    const void * vx_bf16,
    const float * vy_f32,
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
    cudaStream_t stream) {

    GGML_UNUSED(ctx);
    if (!ggml_cuda_raf_mmvq_enabled()) return false;
    if (!(env_fmt_mask() & (1u << 4))) return false;
    if (ncols_dst != 1 || ids != nullptr) return false;
    if (ne02 != 1 || nchannels_y != 1 || nchannels_dst != 1 || ne03 != 1 || ne3 != 1) return false;
    if (nrows_x <= 0 || ncols_x <= 0 || (ncols_x % 128) != 0 || stride_row_x != ncols_x) return false;

    bool capturing = false;
    raf_mmvq_slot * slot = get_slot_fast(stream, capturing);
    if (!slot) return false;

    uint32_t n_rows = static_cast<uint32_t>(nrows_x);
    uint32_t n_cols = static_cast<uint32_t>(ncols_x);
    const void * p_w = vx_bf16;
    const void * p_x = vy_f32;
    void * p_y = dst;
    void * params[5] = { &p_w, &p_x, &p_y, &n_rows, &n_cols };

    const int variant = select_variant_bf16(nrows_x, env_mode(), env_bf16_4row_min());
    unsigned int grid_x = (variant == 1) ? n_rows : (variant == 2 ? ((n_rows + 7u) / 8u) : ((n_rows + 15u) / 16u));
    unsigned int smem   = (variant == 1) ? 16u : 0u;
    CUfunction fn = (variant == 1) ? slot->fn_bf16_1row : (variant == 2 ? slot->fn_bf16_2row : slot->fn_bf16_4row);

    CUresult r = registry().drv.launch(fn, grid_x, 1, 1, 128, 1, 1, smem, reinterpret_cast<CUstream>(stream), params, nullptr);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "RAF_BF16: cuLaunchKernel failed (%d)\n", int(r));
        std::fflush(stderr);
        return false;
    }
    static const bool log_counts = env_is_one("GGML_CUDA_RAF_MMVQ_LOG");
    if (log_counts) {
        uint64_t c = ++registry().bf16_calls;
        if (c == 1 || c == 50 || c == 100 || (c % 5000) == 0) {
            std::fprintf(stderr, "RAF_BF16: %dr launches=%llu (nrows=%u ncols=%u cap=%d)\n",
                variant, (unsigned long long)c, n_rows, n_cols, int(capturing));
            std::fflush(stderr);
        }
    }
    return true;
}

#else

bool ggml_cuda_raf_mmvq_enabled() { return false; }
void ggml_cuda_raf_mmvq_prepare() {}
bool ggml_cuda_raf_should_bypass_mmq_few(ggml_type, int64_t, int64_t, int64_t) { return false; }
bool ggml_cuda_raf_mmvq_try_launch(
    ggml_backend_cuda_context &, const void *, ggml_type, const void *, float *,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    const int32_t *, const ggml_cuda_mm_fusion_args_device &, cudaStream_t) { return false; }
bool ggml_cuda_raf_bf16_try_launch(
    ggml_backend_cuda_context &, const void *, const float *, float *,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    const int32_t *, cudaStream_t) { return false; }

#endif
