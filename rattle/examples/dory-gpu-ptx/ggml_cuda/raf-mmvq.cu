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
    CUfunction fn_q4k_1row     = nullptr;
    CUfunction fn_q4k_2row     = nullptr;
    CUfunction fn_q4k_4row     = nullptr;
    CUfunction fn_q5k_1row     = nullptr;
    CUfunction fn_q5k_2row     = nullptr;
    CUfunction fn_q5k_4row     = nullptr;
    CUfunction fn_q6k_1row     = nullptr;
    CUfunction fn_q6k_1blk2r   = nullptr;
    CUfunction fn_q6k_2row     = nullptr;
    CUfunction fn_q6k_4row     = nullptr;
    CUfunction fn_q6k_2row4w   = nullptr;
    CUfunction fn_q6k_4row4w   = nullptr;
    CUfunction fn_q8_0_1row    = nullptr;
    CUfunction fn_q8_0_sm4row  = nullptr;
    CUfunction fn_q8_0_2row    = nullptr;
    CUfunction fn_q8_0_4row    = nullptr;
    CUfunction fn_q8_0_4row4w  = nullptr;
    CUfunction fn_bf16_1row    = nullptr;
    CUfunction fn_bf16_2row    = nullptr;
    CUfunction fn_bf16_4row    = nullptr;
    CUfunction fn_bf16_4row4w  = nullptr;
    bool failed = false;
};

struct raf_mmvq_registry {
    std::once_flag driver_once;
    std::atomic<bool> driver_ready{false};
    raf_cuda_driver drv;
    std::mutex mu;
    std::array<raf_mmvq_slot, 16> slots{};
    std::atomic<uint64_t> q4k_calls{0};
    std::atomic<uint64_t> q5k_calls{0};
    std::atomic<uint64_t> q6k_calls{0};
    std::atomic<uint64_t> q8_0_calls{0};
    std::atomic<uint64_t> bf16_calls{0};
};

raf_mmvq_registry & registry() {
    static raf_mmvq_registry reg;
    return reg;
}

bool env_is_zero(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0;
}

bool env_is_one(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0;
}

int detect_cuda_cc() {
    static const int cc = []() -> int {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
        return prop.major * 10 + prop.minor;
    }();
    return cc;
}

// Format bitmask: bit0=Q4_K, bit1=Q5_K, bit2=Q6_K, bit3=Q8_0, bit4=BF16.
// Runtime SM-aware auto-default based on physical GPU qualification (Pure-Rattle v5.3):
//  - SM 75 (Turing RTX 2060 / GTX 1660S) & others: Q6_K + Q8_0 + BF16 (0 spills, 91-94% peak GDDR6).
//  - SM 87 (Jetson AGX Orin): BF16 + Q8_0 + Q6_K overridable via GGML_CUDA_RAF_MMVQ_FMTS (BF16 default).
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
            return (1u << 2) | (1u << 4); // Q6_K (+0.49% vs stock, +5.8% vs v4) + BF16 (+14.58% vs stock, +3.8% vs v4) on Orin SM 87
        }
        return (1u << 2) | (1u << 3) | (1u << 4); // Q6_K + Q8_0 + BF16 default on Turing SM 75 & others
    }();
    return mask;
}

// Mode codes: 0=auto (v5.3 optimal), 1=1row_4w, 2=2row, 4=4row, 24=2row_4w, 44=4row_4w
int env_mode() {
    static const int mode = []() -> int {
        const char * v = std::getenv("GGML_CUDA_RAF_MMVQ_MODE");
        if (!v) return 0; // auto
        if (std::strcmp(v, "1row") == 0) return 1;
        if (std::strcmp(v, "2row") == 0) return 2;
        if (std::strcmp(v, "4row") == 0) return 4;
        if (std::strcmp(v, "2row_4w") == 0 || std::strcmp(v, "2r4w") == 0) return 24;
        if (std::strcmp(v, "4row_4w") == 0 || std::strcmp(v, "4r4w") == 0) return 44;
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

int select_variant_q4_q5(int64_t nrows_x, int mode, int64_t min_4row) {
    if (mode == 1 || mode == 2 || mode == 4) return mode;
    if (nrows_x < 512) return 1;
    if (nrows_x >= min_4row) return 4;
    return 2;
}

// Q6_K v5.3 variant codes: 1=1row_4w, 12=1blk_2row, 2=2row, 4=4row, 24=2row_4w, 44=4row_4w
int select_variant_q6k(int64_t nrows_x, uint32_t nb, int mode, bool ptr_4b, bool even_aligned) {
    if (nb == 1u) {
        if (ptr_4b && nrows_x >= 16 && mode != 1) return 12; // 1blk_2row: 2.97x faster on adapter_up!
        return 1;
    }
    if (!even_aligned) return 1;
    if (mode == 1 || mode == 2 || mode == 4 || mode == 24 || mode == 44) return mode;
    if (nrows_x < 512) return 1;
    return 24; // 2row_4w: beats v4/v3 & all other variants across every Dory 2.0 shape (275-306.4 GB/s)!
}

// Q8_0 v5.3 variant codes: 1=1row_4w, 14=small_4row, 2=2row, 4=4row, 44=4row_4w
int select_variant_q8_0(int64_t nrows_x, uint32_t nb, int mode, bool even_aligned) {
    if (nb <= 16u && nrows_x >= 16 && mode == 0) return 14; // small_4row: 196.5 GB/s (+71% vs stock)
    if (!even_aligned) return 1;
    if (mode == 1 || mode == 2 || mode == 4 || mode == 44) return mode;
    if (nrows_x < 512) return 1;
    if (nb >= 256u) return 2; // ffn_down (12288x3072): 292.7 GB/s (+27.6% vs v4, beats stock!)
    return 44; // 4row_4w: 275-309.5 GB/s (beats stock on ffn_up, gdp_fused, lm_head!)
}

// BF16 v5.3 variant codes: 1=1row_4w, 2=2row, 4=4row, 44=4row_4w
int select_variant_bf16(int64_t nrows_x, int64_t ncols_x, int mode) {
    if (mode == 1 || mode == 2 || mode == 4 || mode == 44) return mode;
    if (nrows_x < 512) return 1;
    if (ncols_x <= 512) return 4; // adapter_up (256x3072): 273.0 GB/s (4.87x vs stock!)
    if (ncols_x >= 8192 || nrows_x <= 3072 || nrows_x >= 65536) return 44; // attn_out/ffn_down/lm_head: 303.5-316.5 GB/s!
    return 2; // attn_qkv/ffn_up/gdp_fused: 309.7-314.5 GB/s!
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
            ok = ok && (reg.drv.mod_fn(&s.fn_q4k_1row,    s.mod, "raf_ggml_q4k_dp4a_1row_4w")     == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q4k_2row,    s.mod, "raf_ggml_q4k_dp4a_2row")        == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q4k_4row,    s.mod, "raf_ggml_q4k_dp4a_4row")        == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q5k_1row,    s.mod, "raf_ggml_q5k_dp4a_1row_4w")     == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q5k_2row,    s.mod, "raf_ggml_q5k_dp4a_2row")        == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q5k_4row,    s.mod, "raf_ggml_q5k_dp4a_4row")        == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_1row,    s.mod, "raf_ggml_q6k_dp4a_1row_4w")     == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_1blk2r,  s.mod, "raf_ggml_q6k_dp4a_1blk_2row")   == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_2row,    s.mod, "raf_ggml_q6k_dp4a_2row")        == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_4row,    s.mod, "raf_ggml_q6k_dp4a_4row")        == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_2row4w,  s.mod, "raf_ggml_q6k_dp4a_2row_4w")     == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q6k_4row4w,  s.mod, "raf_ggml_q6k_dp4a_4row_4w")     == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q8_0_1row,   s.mod, "raf_ggml_q8_0_dp4a_1row_4w")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q8_0_sm4row, s.mod, "raf_ggml_q8_0_dp4a_small_4row") == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q8_0_2row,   s.mod, "raf_ggml_q8_0_dp4a_2row")       == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q8_0_4row,   s.mod, "raf_ggml_q8_0_dp4a_4row")       == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_q8_0_4row4w, s.mod, "raf_ggml_q8_0_dp4a_4row_4w")    == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_bf16_1row,   s.mod, "raf_ggml_bf16_vec_1row_4w")     == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_bf16_2row,   s.mod, "raf_ggml_bf16_vec_2row")        == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_bf16_4row,   s.mod, "raf_ggml_bf16_vec_4row")        == CUDA_SUCCESS);
            ok = ok && (reg.drv.mod_fn(&s.fn_bf16_4row4w, s.mod, "raf_ggml_bf16_vec_4row_4w")     == CUDA_SUCCESS);
            if (!ok) {
                std::fprintf(stderr, "RAF_MMVQ: cuModuleGetFunction failed\n");
                std::fflush(stderr);
                s.failed = true;
                s.ctx.store(cur, std::memory_order_release);
                return nullptr;
            }
            s.ctx.store(cur, std::memory_order_release);
            if (env_is_one("GGML_CUDA_RAF_MMVQ_LOG")) {
                std::fprintf(stderr, "RAF_MMVQ: loaded Pure-Rattle v5.3 PTX (23 kernels, cc=%d, fmts=0x%x, mode=%d)\n",
                    detect_cuda_cc(), env_fmt_mask(), env_mode());
                std::fflush(stderr);
            }
            return &s;
        }
    }
    return nullptr;
}

raf_mmvq_slot * get_slot_fast(cudaStream_t stream, bool & capturing) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) && (cap_status != cudaStreamCaptureStatusNone);

    auto & reg = registry();
    if (capturing) {
        if (!reg.driver_ready.load(std::memory_order_acquire)) return nullptr;
        CUcontext cur = nullptr;
        if (reg.drv.ctx_get(&cur) != CUDA_SUCCESS || !cur) return nullptr;
        for (auto & s : reg.slots) {
            if (s.ctx.load(std::memory_order_acquire) == cur) {
                return s.failed ? nullptr : &s;
            }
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
    if (!ggml_cuda_raf_mmvq_enabled()) return;
    (void) get_slot_for_current_ctx();
}

bool ggml_cuda_raf_should_bypass_mmq_few(ggml_type type_x, int64_t ncols_x, int64_t nrows_x, int64_t ne11) {
    if (!ggml_cuda_raf_mmvq_enabled()) return false;
    if (ne11 != 1 || nrows_x <= 0 || ncols_x <= 0) return false;
    const uint32_t mask = env_fmt_mask();
    if (type_x == GGML_TYPE_Q4_K && (mask & (1u << 0)) && (ncols_x % QK_K == 0)) return true;
    if (type_x == GGML_TYPE_Q5_K && (mask & (1u << 1)) && (ncols_x % QK_K == 0)) return true;
    if (type_x == GGML_TYPE_Q6_K && (mask & (1u << 2)) && (ncols_x % QK_K == 0)) return true;
    if (type_x == GGML_TYPE_Q8_0 && (mask & (1u << 3)) && (ncols_x % QK8_0 == 0)) return true;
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
    if (fusion.x_bias != nullptr || fusion.gate != nullptr || fusion.gate_bias != nullptr || fusion.glu_op != GGML_GLU_OP_SWIGLU) {
        if (fusion.x_bias != nullptr || fusion.gate != nullptr || fusion.gate_bias != nullptr) return false;
    }
    if (nrows_x <= 0 || ncols_x <= 0) return false;

    const uint32_t mask = env_fmt_mask();
    const bool is_q4k  = (mask & (1u << 0)) && (type_x == GGML_TYPE_Q4_K) && (ncols_x % QK_K == 0) && (stride_row_x == ncols_x / QK_K);
    const bool is_q5k  = (mask & (1u << 1)) && (type_x == GGML_TYPE_Q5_K) && (ncols_x % QK_K == 0) && (stride_row_x == ncols_x / QK_K);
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

    const bool ptr_4b = ((reinterpret_cast<uintptr_t>(vx) & 3u) == 0u);
    const bool even_aligned = ((nb & 1u) == 0u) && ptr_4b;
    const int mode = env_mode();

    int variant = 1;
    unsigned int grid_x = n_rows;
    unsigned int smem = 16u;
    CUfunction fn = nullptr;

    if (is_q6k) {
        variant = select_variant_q6k(nrows_x, nb, mode, ptr_4b, even_aligned);
        if (variant == 12)      { fn = slot->fn_q6k_1blk2r; grid_x = (n_rows + 7u) / 8u;  smem = 0u;  }
        else if (variant == 24) { fn = slot->fn_q6k_2row4w; grid_x = (n_rows + 1u) / 2u;  smem = 32u; }
        else if (variant == 44) { fn = slot->fn_q6k_4row4w; grid_x = (n_rows + 3u) / 4u;  smem = 64u; }
        else if (variant == 2)  { fn = slot->fn_q6k_2row;   grid_x = (n_rows + 7u) / 8u;  smem = 0u;  }
        else if (variant == 4)  { fn = slot->fn_q6k_4row;   grid_x = (n_rows + 15u) / 16u; smem = 0u; }
        else                    { fn = slot->fn_q6k_1row;   grid_x = n_rows;              smem = 16u; }
    } else if (is_q8_0) {
        variant = select_variant_q8_0(nrows_x, nb, mode, even_aligned);
        if (variant == 14)      { fn = slot->fn_q8_0_sm4row; grid_x = (n_rows + 15u) / 16u; smem = 0u;  }
        else if (variant == 44) { fn = slot->fn_q8_0_4row4w; grid_x = (n_rows + 3u) / 4u;   smem = 64u; }
        else if (variant == 2)  { fn = slot->fn_q8_0_2row;   grid_x = (n_rows + 7u) / 8u;   smem = 0u;  }
        else if (variant == 4)  { fn = slot->fn_q8_0_4row;   grid_x = (n_rows + 15u) / 16u; smem = 0u;  }
        else                    { fn = slot->fn_q8_0_1row;   grid_x = n_rows;               smem = 16u; }
    } else if (is_q4k) {
        variant = select_variant_q4_q5(nrows_x, mode, env_4row_min());
        fn = (variant == 1) ? slot->fn_q4k_1row : (variant == 2 ? slot->fn_q4k_2row : slot->fn_q4k_4row);
        grid_x = (variant == 1) ? n_rows : (variant == 2 ? ((n_rows + 7u) / 8u) : ((n_rows + 15u) / 16u));
        smem   = (variant == 1) ? 16u : 0u;
    } else {
        variant = select_variant_q4_q5(nrows_x, mode, env_4row_min());
        fn = (variant == 1) ? slot->fn_q5k_1row : (variant == 2 ? slot->fn_q5k_2row : slot->fn_q5k_4row);
        grid_x = (variant == 1) ? n_rows : (variant == 2 ? ((n_rows + 7u) / 8u) : ((n_rows + 15u) / 16u));
        smem   = (variant == 1) ? 16u : 0u;
    }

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
            std::fprintf(stderr, "RAF_MMVQ: %s_v%d launches=%llu (nrows=%u nb=%u cap=%d)\n",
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
    // v5 BF16 kernels use 128-bit ld.global.nc.v4.u32 / v4.f32 requiring 16-byte alignment.
    if (((reinterpret_cast<uintptr_t>(vx_bf16) & 15u) != 0u) || ((reinterpret_cast<uintptr_t>(vy_f32) & 15u) != 0u)) return false;

    bool capturing = false;
    raf_mmvq_slot * slot = get_slot_fast(stream, capturing);
    if (!slot) return false;

    uint32_t n_rows = static_cast<uint32_t>(nrows_x);
    uint32_t n_cols = static_cast<uint32_t>(ncols_x);
    const void * p_w = vx_bf16;
    const void * p_x = vy_f32;
    void * p_y = dst;
    void * params[5] = { &p_w, &p_x, &p_y, &n_rows, &n_cols };

    const int variant = select_variant_bf16(nrows_x, ncols_x, env_mode());
    unsigned int grid_x = n_rows;
    unsigned int smem = 16u;
    CUfunction fn = slot->fn_bf16_1row;
    if (variant == 44)     { fn = slot->fn_bf16_4row4w; grid_x = (n_rows + 3u) / 4u;   smem = 64u; }
    else if (variant == 2) { fn = slot->fn_bf16_2row;   grid_x = (n_rows + 7u) / 8u;   smem = 0u;  }
    else if (variant == 4) { fn = slot->fn_bf16_4row;   grid_x = (n_rows + 15u) / 16u; smem = 0u;  }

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
            std::fprintf(stderr, "RAF_BF16: v%d launches=%llu (nrows=%u ncols=%u cap=%d)\n",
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
