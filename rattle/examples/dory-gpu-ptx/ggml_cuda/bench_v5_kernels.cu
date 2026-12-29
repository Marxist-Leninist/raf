// Physical GPU parity & bandwidth head-to-head benchmark for Pure-Rattle v5 vs v4 vs Stock-CUDA
// Covers ALL Dory 2.0 4B shapes on both SM 75 (Turing) and SM 87 (Jetson AGX Orin):
//   BF16, Q8_0, Q6_K across 256x3072, 3072x256, 3072x3072, 3072x5120, 3072x12288, 3072x14720, 12288x3072, 3072x131072
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

#define CHECK_CU(call) do { CUresult _r = (call); if (_r != CUDA_SUCCESS) { \
    const char * s = nullptr; cuGetErrorString(_r, &s); \
    fprintf(stderr, "CU error %d (%s) at %s:%d\n", (int)_r, s ? s : "?", __FILE__, __LINE__); exit(1); } } while (0)
#define CHECK_CUDA(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static uint32_t xorshift32(uint32_t & s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}
static float randf(uint32_t & s) {
    return ((float)(xorshift32(s) & 0xFFFF) / 32768.0f) - 1.0f;
}
static uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t b; memcpy(&b, &h, 2); return b;
}
static float f16_to_f32(uint16_t b) {
    __half h; memcpy(&h, &b, 2); return __half2float(h);
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f; memcpy(&f, &u, 4); return f;
}

#pragma pack(push, 1)
struct block_q8_1_t { uint16_t d; uint16_t s; int8_t qs[32]; };
struct block_q8_0_t { uint16_t d; int8_t qs[32]; };
struct block_q6_K_t { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
#pragma pack(pop)
static_assert(sizeof(block_q8_1_t) == 36, "q8_1");
static_assert(sizeof(block_q8_0_t) == 34, "q8_0");
static_assert(sizeof(block_q6_K_t) == 210, "q6_K");

// ---- CPU reference evaluators ----
static void ref_bf16(const uint16_t * w, const float * x, float * y, int nrows, int ncols) {
    for (int r = 0; r < nrows; ++r) {
        double acc = 0.0;
        const uint16_t * wr = w + (size_t)r * ncols;
        for (int c = 0; c < ncols; ++c) acc += (double)bf16_to_f32(wr[c]) * (double)x[c];
        y[r] = (float)acc;
    }
}

static void ref_q8_0(const block_q8_0_t * w, const block_q8_1_t * x, float * y, int nrows, int nb) {
    for (int r = 0; r < nrows; ++r) {
        double acc = 0.0;
        const block_q8_0_t * wr = w + (size_t)r * nb;
        for (int b = 0; b < nb; ++b) {
            int sumi = 0;
            for (int i = 0; i < 32; ++i) sumi += (int)wr[b].qs[i] * (int)x[b].qs[i];
            acc += (double)sumi * (double)f16_to_f32(wr[b].d) * (double)f16_to_f32(x[b].d);
        }
        y[r] = (float)acc;
    }
}

static void ref_q6_K(const block_q6_K_t * w, const block_q8_1_t * x, float * y, int nrows, int nb) {
    for (int r = 0; r < nrows; ++r) {
        double acc = 0.0;
        const block_q6_K_t * wr = w + (size_t)r * nb;
        for (int b = 0; b < nb; ++b) {
            const block_q6_K_t & blk = wr[b];
            double d = f16_to_f32(blk.d);
            double bsum = 0.0;
            for (int n = 0; n < 2; ++n) {
                const uint8_t * ql = blk.ql + n * 64;
                const uint8_t * qh = blk.qh + n * 32;
                const int8_t * sc = blk.scales + n * 8;
                const block_q8_1_t * xb = x + b * 8 + n * 4;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    bsum += (double)(sc[is + 0] * q1 * xb[0].qs[l]) * f16_to_f32(xb[0].d);
                    bsum += (double)(sc[is + 2] * q2 * xb[1].qs[l]) * f16_to_f32(xb[1].d);
                    bsum += (double)(sc[is + 4] * q3 * xb[2].qs[l]) * f16_to_f32(xb[2].d);
                    bsum += (double)(sc[is + 6] * q4 * xb[3].qs[l]) * f16_to_f32(xb[3].d);
                }
            }
            acc += d * bsum;
        }
        y[r] = (float)acc;
    }
}

struct Parity { double cos_sim; double max_abs; double rel_l2; };
static Parity check_parity(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0, na = 0, nb = 0, diff2 = 0, max_abs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double da = a[i], db = b[i];
        dot += da * db; na += da * da; nb += db * db;
        double d = fabs(da - db);
        if (d > max_abs) max_abs = d;
        diff2 += d * d;
    }
    return { dot / (sqrt(na * nb) + 1e-30), max_abs, sqrt(diff2) / (sqrt(nb) + 1e-30) };
}

static std::string read_file(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    std::ostringstream ss; ss << f.rdbuf(); return ss.str();
}

static double bench_cu(CUfunction fn, unsigned gx, unsigned bx, unsigned smem, void ** params, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i)
        CHECK_CU(cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, smem, nullptr, params, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    CHECK_CUDA(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i)
        CHECK_CU(cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, smem, nullptr, params, nullptr));
    CHECK_CUDA(cudaEventRecord(t1));
    CHECK_CUDA(cudaEventSynchronize(t1));
    float ms = 0;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    return (double)ms / (double)iters;
}

// Stock-style CUDA BF16 reference kernel (1 row/CTA, 256 threads, nv_bfloat162 like llama.cpp mmvf.cu)
__global__ void stock_bf16_mmvf(const nv_bfloat162 * __restrict__ x2, const float2 * __restrict__ y2, float * __restrict__ dst, int ncols2) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const nv_bfloat162 * xr = x2 + (size_t)row * ncols2;
    float sum = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += blockDim.x) {
        nv_bfloat162 vx = xr[col2];
        float2 vy = y2[col2];
        float2 fx = __bfloat1622float2(vx);
        sum = fmaf(fx.x, vy.x, sum);
        sum = fmaf(fx.y, vy.y, sum);
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sm[w];
        dst[row] = tot;
    }
}

// Stock-style CUDA Q8_0 reference (nwarps=4, rows=4, vdr=2, get_int_b2 like MMVQ_PARAMETERS_ORIN)
static __device__ __forceinline__ int get_int_b2_ref(const void * x, int i32) {
    const uint16_t * x16 = (const uint16_t *)x;
    int x32 = x16[2*i32 + 0] | ((int)x16[2*i32 + 1] << 16);
    return x32;
}
__global__ void stock_q8_0_mmvq_4row(const block_q8_0_t * __restrict__ vx, const block_q8_1_t * __restrict__ vy, float * __restrict__ dst, int nrows, int nb) {
    int tid = threadIdx.x;
    int row0 = blockIdx.x * 4;
    if (row0 >= nrows) return;
    int blk0 = tid >> 2;
    int t = (tid & 3) * 2;
    float acc[4] = {0, 0, 0, 0};
    for (int b = blk0; b < nb; b += 32) {
        int u0 = ((const int *)vy[b].qs)[t];
        int u1 = ((const int *)vy[b].qs)[t + 1];
        __half dh; memcpy(&dh, &vy[b].d, 2);
        float dx = __half2float(dh);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = (row0 + r < nrows) ? (row0 + r) : row0;
            const block_q8_0_t * bw = vx + (size_t)rr * nb + b;
            int v0 = get_int_b2_ref(bw->qs, t);
            int v1 = get_int_b2_ref(bw->qs, t + 1);
            int sumi = __dp4a(v0, u0, 0);
            sumi = __dp4a(v1, u1, sumi);
            __half wh; memcpy(&wh, &bw->d, 2);
            acc[r] = fmaf((float)sumi, __half2float(wh) * dx, acc[r]);
        }
    }
    int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        for (int d = 16; d > 0; d >>= 1) acc[r] += __shfl_down_sync(0xffffffff, acc[r], d);
    }
    __shared__ float sm[4][4];
    if (lane == 0) { for (int r = 0; r < 4; ++r) sm[r][warp] = acc[r]; }
    __syncthreads();
    if (tid < 4 && row0 + tid < nrows) {
        dst[row0 + tid] = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <v5.ptx> [v4.ptx]\n", argv[0]); return 1; }
    CHECK_CU(cuInit(0));
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop; CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    auto load_mod = [](const char * path) -> CUmodule {
        std::string s = read_file(path);
        CUmodule m;
        CUjit_option opts[1] = { CU_JIT_OPTIMIZATION_LEVEL };
        void * vals[1] = { (void*)(uintptr_t)4 };
        CHECK_CU(cuModuleLoadDataEx(&m, s.c_str(), 1, opts, vals));
        return m;
    };
    CUmodule mod5 = load_mod(argv[1]);
    CUmodule mod4 = (argc >= 3) ? load_mod(argv[2]) : nullptr;

    auto get_fn = [](CUmodule m, const char * name) -> CUfunction {
        CUfunction f = nullptr;
        if (m && cuModuleGetFunction(&f, m, name) == CUDA_SUCCESS) return f;
        return nullptr;
    };

    // ==================== 1. PARITY TESTS ====================
    printf("\n=== PARITY VERIFICATION (odd nrows, multi-block, Dory shapes) ===\n");
    uint32_t rng = 0x12345678u;
    {
        // BF16 parity: nrows=259, ncols=3072
        int nr = 259, nc = 3072;
        std::vector<uint16_t> hw((size_t)nr * nc);
        std::vector<float> hx(nc), hy_ref(nr), hy(nr);
        for (auto & v : hw) v = f32_to_bf16(randf(rng));
        for (auto & v : hx) v = randf(rng);
        ref_bf16(hw.data(), hx.data(), hy_ref.data(), nr, nc);
        void * dw, * dx, * dy;
        CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 4));
        CHECK_CUDA(cudaMalloc(&dy, nr * 4));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        uint32_t ur = nr, uc = nc;
        void * params[5] = { &dw, &dx, &dy, &ur, &uc };
        struct { const char * name; unsigned gx; unsigned sm; } ks[] = {
            {"raf_ggml_bf16_vec_1row_4w", (unsigned)nr, 16},
            {"raf_ggml_bf16_vec_2row", (unsigned)(nr+7)/8, 0},
            {"raf_ggml_bf16_vec_4row", (unsigned)(nr+15)/16, 0},
            {"raf_ggml_bf16_vec_4row_4w", (unsigned)(nr+3)/4, 64},
        };
        for (auto & k : ks) {
            CUfunction fn = get_fn(mod5, k.name);
            CHECK_CUDA(cudaMemset(dy, 0, nr * 4));
            CHECK_CU(cuLaunchKernel(fn, k.gx, 1, 1, 128, 1, 1, k.sm, nullptr, params, nullptr));
            CHECK_CUDA(cudaMemcpy(hy.data(), dy, nr * 4, cudaMemcpyDeviceToHost));
            Parity p = check_parity(hy, hy_ref);
            printf("  BF16 %-28s cos=%.8f max_abs=%.2e rel=%.2e %s\n", k.name, p.cos_sim, p.max_abs, p.rel_l2, p.max_abs < 1e-3 ? "PASS" : "FAIL!");
            if (p.max_abs >= 1e-3) exit(2);
        }
        CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy));
    }
    {
        // Q8_0 parity: nrows=259, nb=96 (ncols=3072) AND nrows=259, nb=8 (ncols=256)
        for (int nb : {8, 96}) {
            int nr = 259;
            std::vector<block_q8_0_t> hw((size_t)nr * nb);
            std::vector<block_q8_1_t> hx(nb);
            std::vector<float> hy_ref(nr), hy(nr);
            for (auto & b : hw) { b.d = f32_to_f16(randf(rng) * 0.1f); for (int i=0;i<32;++i) b.qs[i] = (int8_t)((xorshift32(rng) % 255) - 127); }
            for (auto & b : hx) { b.d = f32_to_f16(randf(rng) * 0.1f); b.s = 0; for (int i=0;i<32;++i) b.qs[i] = (int8_t)((xorshift32(rng) % 255) - 127); }
            ref_q8_0(hw.data(), hx.data(), hy_ref.data(), nr, nb);
            void * dw, * dx, * dy;
            CHECK_CUDA(cudaMalloc(&dw, hw.size() * sizeof(block_q8_0_t)));
            CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(block_q8_1_t)));
            CHECK_CUDA(cudaMalloc(&dy, nr * 4));
            CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(block_q8_0_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(block_q8_1_t), cudaMemcpyHostToDevice));
            uint32_t ur = nr, unb = nb;
            void * params[5] = { &dw, &dx, &dy, &ur, &unb };
            struct { const char * name; unsigned gx; unsigned sm; } ks[] = {
                {"raf_ggml_q8_0_dp4a_1row_4w", (unsigned)nr, 16},
                {"raf_ggml_q8_0_dp4a_2row", (unsigned)(nr+7)/8, 0},
                {"raf_ggml_q8_0_dp4a_4row", (unsigned)(nr+15)/16, 0},
                {"raf_ggml_q8_0_dp4a_4row_4w", (unsigned)(nr+3)/4, 64},
                {"raf_ggml_q8_0_dp4a_small_4row", (unsigned)(nr+15)/16, 0},
            };
            for (auto & k : ks) {
                CUfunction fn = get_fn(mod5, k.name);
                CHECK_CUDA(cudaMemset(dy, 0, nr * 4));
                CHECK_CU(cuLaunchKernel(fn, k.gx, 1, 1, 128, 1, 1, k.sm, nullptr, params, nullptr));
                CHECK_CUDA(cudaMemcpy(hy.data(), dy, nr * 4, cudaMemcpyDeviceToHost));
                Parity p = check_parity(hy, hy_ref);
                printf("  Q8_0(nb=%2d) %-28s cos=%.8f max_abs=%.2e rel=%.2e %s\n", nb, k.name, p.cos_sim, p.max_abs, p.rel_l2, p.rel_l2 < 1e-4 ? "PASS" : "FAIL!");
                if (p.rel_l2 >= 1e-4) {
                    for (int i=0;i<8;++i) printf("    row %d: got=%g ref=%g\n", i, hy[i], hy_ref[i]);
                    exit(2);
                }
            }
            CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy));
        }
    }
    {
        // Q6_K parity: nb=1 (adapter_up!) and nb=12 (ncols=3072)
        for (int nb : {1, 12}) {
            int nr = 259;
            std::vector<block_q6_K_t> hw((size_t)nr * nb);
            std::vector<block_q8_1_t> hx(nb * 8);
            std::vector<float> hy_ref(nr), hy(nr);
            for (auto & b : hw) {
                b.d = f32_to_f16(randf(rng) * 0.05f);
                for (int i=0;i<128;++i) b.ql[i] = (uint8_t)(xorshift32(rng) & 0xFF);
                for (int i=0;i<64;++i)  b.qh[i] = (uint8_t)(xorshift32(rng) & 0xFF);
                for (int i=0;i<16;++i)  b.scales[i] = (int8_t)((xorshift32(rng) % 63) - 31);
            }
            for (auto & b : hx) { b.d = f32_to_f16(randf(rng) * 0.1f); b.s = 0; for (int i=0;i<32;++i) b.qs[i] = (int8_t)((xorshift32(rng) % 255) - 127); }
            ref_q6_K(hw.data(), hx.data(), hy_ref.data(), nr, nb);
            void * dw, * dx, * dy;
            CHECK_CUDA(cudaMalloc(&dw, hw.size() * sizeof(block_q6_K_t)));
            CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(block_q8_1_t)));
            CHECK_CUDA(cudaMalloc(&dy, nr * 4));
            CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(block_q6_K_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(block_q8_1_t), cudaMemcpyHostToDevice));
            uint32_t ur = nr, unb = nb;
            void * params[5] = { &dw, &dx, &dy, &ur, &unb };
            if (nb == 1) {
                CUfunction fn = get_fn(mod5, "raf_ggml_q6k_dp4a_1blk_2row");
                CHECK_CUDA(cudaMemset(dy, 0, nr * 4));
                CHECK_CU(cuLaunchKernel(fn, (nr+7)/8, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr));
                CHECK_CUDA(cudaMemcpy(hy.data(), dy, nr * 4, cudaMemcpyDeviceToHost));
                Parity p = check_parity(hy, hy_ref);
                printf("  Q6_K(nb=%2d) %-28s cos=%.8f max_abs=%.2e rel=%.2e %s\n", nb, "raf_ggml_q6k_dp4a_1blk_2row", p.cos_sim, p.max_abs, p.rel_l2, p.rel_l2 < 1e-4 ? "PASS" : "FAIL!");
                if (p.rel_l2 >= 1e-4) { for (int i=0;i<8;++i) printf("    row %d: got=%g ref=%g\n", i, hy[i], hy_ref[i]); exit(2); }
            } else {
                struct { const char * name; unsigned gx; unsigned sm; } ks[] = {
                    {"raf_ggml_q6k_dp4a_1row_4w", (unsigned)nr, 16},
                    {"raf_ggml_q6k_dp4a_2row", (unsigned)(nr+7)/8, 0},
                    {"raf_ggml_q6k_dp4a_4row", (unsigned)(nr+15)/16, 0},
                    {"raf_ggml_q6k_dp4a_2row_4w", (unsigned)(nr+1)/2, 32},
                    {"raf_ggml_q6k_dp4a_4row_4w", (unsigned)(nr+3)/4, 64},
                };
                for (auto & k : ks) {
                    CUfunction fn = get_fn(mod5, k.name);
                    CHECK_CUDA(cudaMemset(dy, 0, nr * 4));
                    CHECK_CU(cuLaunchKernel(fn, k.gx, 1, 1, 128, 1, 1, k.sm, nullptr, params, nullptr));
                    CHECK_CUDA(cudaMemcpy(hy.data(), dy, nr * 4, cudaMemcpyDeviceToHost));
                    Parity p = check_parity(hy, hy_ref);
                    printf("  Q6_K(nb=%2d) %-28s cos=%.8f max_abs=%.2e rel=%.2e %s\n", nb, k.name, p.cos_sim, p.max_abs, p.rel_l2, p.rel_l2 < 1e-4 ? "PASS" : "FAIL!");
                    if (p.rel_l2 >= 1e-4) { for (int i=0;i<8;++i) printf("    row %d: got=%g ref=%g\n", i, hy[i], hy_ref[i]); exit(2); }
                }
            }
            CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy));
        }
    }

    // ==================== 2. BANDWIDTH BENCHMARKS (ALL DORY 2.0 SHAPES) ====================
    struct Shape { const char * tag; int ncols; int nrows; };
    Shape shapes[] = {
        {"adapter_up  ",   256,   3072},
        {"attn_out    ",  3072,   3072},
        {"attn_qkv    ",  3072,   5120},
        {"ffn_up      ",  3072,  12288},
        {"gdp_fused   ",  3072,  14720},
        {"ffn_down    ", 12288,   3072},
        {"lm_head     ",  3072, 131072},
    };

    // Allocate reusable device buffers up to max size (BF16 lm_head = 805 MiB)
    void * dw = nullptr, * dx = nullptr, * dy = nullptr;
    size_t max_w = (size_t)131072 * 3072 * 2;
    CHECK_CUDA(cudaMalloc(&dw, max_w));
    CHECK_CUDA(cudaMalloc(&dx, 12288 * 4 * 2));
    CHECK_CUDA(cudaMalloc(&dy, 131072 * 4));
    CHECK_CUDA(cudaMemset(dw, 0x3c, max_w));
    CHECK_CUDA(cudaMemset(dx, 0x3c, 12288 * 4 * 2));

    printf("\n=== BF16 BANDWIDTH (GB/s) — Stock mmvf vs v4 vs v5.2 ===\n");
    for (auto & s : shapes) {
        double bytes = (double)s.nrows * s.ncols * 2.0 + (double)s.ncols * 4.0 + (double)s.nrows * 4.0;
        int iters = (bytes > 2e8) ? 20 : 100;
        uint32_t ur = s.nrows, uc = s.ncols;
        void * params[5] = { &dw, &dx, &dy, &ur, &uc };
        // Stock mmvf
        cudaEvent_t t0, t1; CHECK_CUDA(cudaEventCreate(&t0)); CHECK_CUDA(cudaEventCreate(&t1));
        for (int i=0;i<10;++i) stock_bf16_mmvf<<<s.nrows, 256>>>((const nv_bfloat162*)dw, (const float2*)dx, (float*)dy, s.ncols/2);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(t0));
        for (int i=0;i<iters;++i) stock_bf16_mmvf<<<s.nrows, 256>>>((const nv_bfloat162*)dw, (const float2*)dx, (float*)dy, s.ncols/2);
        CHECK_CUDA(cudaEventRecord(t1)); CHECK_CUDA(cudaEventSynchronize(t1));
        float ms_stk = 0; CHECK_CUDA(cudaEventElapsedTime(&ms_stk, t0, t1)); ms_stk /= iters;
        CHECK_CUDA(cudaEventDestroy(t0)); CHECK_CUDA(cudaEventDestroy(t1));

        double gb_stk = bytes / (ms_stk * 1e6);
        double gb_v4_2 = mod4 ? bytes / (bench_cu(get_fn(mod4, "raf_ggml_bf16_vec_2row"), (ur+7)/8, 128, 0, params, 10, iters) * 1e6) : 0;
        double gb_v5_2 = bytes / (bench_cu(get_fn(mod5, "raf_ggml_bf16_vec_2row"), (ur+7)/8, 128, 0, params, 10, iters) * 1e6);
        double gb_v5_4 = bytes / (bench_cu(get_fn(mod5, "raf_ggml_bf16_vec_4row"), (ur+15)/16, 128, 0, params, 10, iters) * 1e6);
        double gb_v5_4w = bytes / (bench_cu(get_fn(mod5, "raf_ggml_bf16_vec_4row_4w"), (ur+3)/4, 128, 64, params, 10, iters) * 1e6);
        printf("  BF16 %s (%5dx%-6d): stk=%6.1f  v4_2r=%6.1f  v5_2r=%6.1f  v5_4r=%6.1f  v5_4r4w=%6.1f GB/s\n",
               s.tag, s.ncols, s.nrows, gb_stk, gb_v4_2, gb_v5_2, gb_v5_4, gb_v5_4w);
    }

    printf("\n=== Q8_0 BANDWIDTH (GB/s) — Stock 4row-orin vs v4 vs v5.2 ===\n");
    for (auto & s : shapes) {
        int nb = s.ncols / 32;
        double bytes = (double)s.nrows * nb * 34.0 + (double)nb * 36.0 + (double)s.nrows * 4.0;
        int iters = (bytes > 2e8) ? 25 : 100;
        uint32_t ur = s.nrows, unb = nb;
        void * params[5] = { &dw, &dx, &dy, &ur, &unb };
        // Stock Orin 4row
        cudaEvent_t t0, t1; CHECK_CUDA(cudaEventCreate(&t0)); CHECK_CUDA(cudaEventCreate(&t1));
        for (int i=0;i<10;++i) stock_q8_0_mmvq_4row<<<(s.nrows+3)/4, 128>>>((const block_q8_0_t*)dw, (const block_q8_1_t*)dx, (float*)dy, s.nrows, nb);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(t0));
        for (int i=0;i<iters;++i) stock_q8_0_mmvq_4row<<<(s.nrows+3)/4, 128>>>((const block_q8_0_t*)dw, (const block_q8_1_t*)dx, (float*)dy, s.nrows, nb);
        CHECK_CUDA(cudaEventRecord(t1)); CHECK_CUDA(cudaEventSynchronize(t1));
        float ms_stk = 0; CHECK_CUDA(cudaEventElapsedTime(&ms_stk, t0, t1)); ms_stk /= iters;
        CHECK_CUDA(cudaEventDestroy(t0)); CHECK_CUDA(cudaEventDestroy(t1));

        double gb_stk = bytes / (ms_stk * 1e6);
        double gb_v4_2 = mod4 ? bytes / (bench_cu(get_fn(mod4, "raf_ggml_q8_0_dp4a_2row"), (ur+7)/8, 128, 0, params, 10, iters) * 1e6) : 0;
        double gb_v5_2 = bytes / (bench_cu(get_fn(mod5, "raf_ggml_q8_0_dp4a_2row"), (ur+7)/8, 128, 0, params, 10, iters) * 1e6);
        double gb_v5_4 = bytes / (bench_cu(get_fn(mod5, "raf_ggml_q8_0_dp4a_4row"), (ur+15)/16, 128, 0, params, 10, iters) * 1e6);
        double gb_v5_4w = bytes / (bench_cu(get_fn(mod5, "raf_ggml_q8_0_dp4a_4row_4w"), (ur+3)/4, 128, 64, params, 10, iters) * 1e6);
        double gb_v5_sm = (nb <= 16) ? bytes / (bench_cu(get_fn(mod5, "raf_ggml_q8_0_dp4a_small_4row"), (ur+15)/16, 128, 0, params, 10, iters) * 1e6) : 0;
        printf("  Q8_0 %s (%5dx%-6d): stk4r=%6.1f  v4_2r=%6.1f  v5_2r=%6.1f  v5_4r=%6.1f  v5_4r4w=%6.1f  v5_sm4r=%6.1f GB/s\n",
               s.tag, s.ncols, s.nrows, gb_stk, gb_v4_2, gb_v5_2, gb_v5_4, gb_v5_4w, gb_v5_sm);
    }

    printf("\n=== Q6_K BANDWIDTH (GB/s) — v4 (v3) vs v5.2 ===\n");
    for (auto & s : shapes) {
        int nb = s.ncols / 256;
        double bytes = (double)s.nrows * nb * 210.0 + (double)nb * 8.0 * 36.0 + (double)s.nrows * 4.0;
        int iters = (bytes > 2e8) ? 25 : 100;
        uint32_t ur = s.nrows, unb = nb;
        void * params[5] = { &dw, &dx, &dy, &ur, &unb };
        if (nb == 1) {
            double gb_v4_1 = mod4 ? bytes / (bench_cu(get_fn(mod4, "raf_ggml_q6k_dp4a_1row_4w"), ur, 128, 16, params, 10, iters) * 1e6) : 0;
            double gb_v5_1b = bytes / (bench_cu(get_fn(mod5, "raf_ggml_q6k_dp4a_1blk_2row"), (ur+7)/8, 128, 0, params, 10, iters) * 1e6);
            printf("  Q6_K %s (%5dx%-6d): v4_1r4w=%6.1f  v5_1blk2r=%6.1f GB/s\n", s.tag, s.ncols, s.nrows, gb_v4_1, gb_v5_1b);
        } else {
            double gb_v4_2 = mod4 ? bytes / (bench_cu(get_fn(mod4, "raf_ggml_q6k_dp4a_2row"), (ur+7)/8, 128, 0, params, 10, iters) * 1e6) : 0;
            double gb_v5_2 = bytes / (bench_cu(get_fn(mod5, "raf_ggml_q6k_dp4a_2row"), (ur+7)/8, 128, 0, params, 10, iters) * 1e6);
            double gb_v5_2w = bytes / (bench_cu(get_fn(mod5, "raf_ggml_q6k_dp4a_2row_4w"), (ur+1)/2, 128, 32, params, 10, iters) * 1e6);
            double gb_v5_4w = bytes / (bench_cu(get_fn(mod5, "raf_ggml_q6k_dp4a_4row_4w"), (ur+3)/4, 128, 64, params, 10, iters) * 1e6);
            printf("  Q6_K %s (%5dx%-6d): v4_2r=%6.1f  v5_2r=%6.1f  v5_2r4w=%6.1f  v5_4r4w=%6.1f GB/s\n",
                   s.tag, s.ncols, s.nrows, gb_v4_2, gb_v5_2, gb_v5_2w, gb_v5_4w);
        }
    }

    CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy));
    return 0;
}
