// SPDX-License-Identifier: Apache-2.0
// Zero-spin POSIX pthreads + L1-cache-fused F16C tile dispatcher invoking formally verified
// zero-axiom Pure-Rattle x86-64-v3 FMA kernels from `librattle_vast_gpu_proved.so` +
// parallel RFC-1950 zlib compression. Zero libgomp, zero OpenMP collision, zero idle spin.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

// Formally verified zero-axiom Pure-Rattle exports from librattle_vast_gpu_proved.so
extern uint64_t rattle_vg_select_quota_threads(uint64_t quota_us, uint64_t period_us, uint64_t hw_cpus, uint64_t max_cap);
extern int64_t rattle_vg_verify_microbatch_plan(uint64_t bs, uint64_t accum, uint64_t sum_sc_weights, uint64_t n_flow_draws);
extern int64_t rattle_vg_check_attn_uut_dims(uint64_t n, uint64_t t, uint64_t heads, uint64_t hd, uint64_t u_dim);
extern uint64_t rattle_vg_check_vram_admit(uint64_t free_mib, uint64_t min_free_mib, uint64_t infer_busy, uint64_t infer_loading);
extern int64_t rattle_vg_inv_edm_weight_f32(float t, float c_sq, float *out_w);
extern int64_t rattle_vg_grad_sqnorm_chunk_f32(const float *g, uint64_t n, float inv_scale_sq, float *out_sq);
extern int64_t rattle_vg_factored_v_row_f32(const float *g_row, float *v1_acc, uint64_t cols, float clip_inv_sq, float b2, float one_m_b2, float inv_cols, float col_scale, float *v0_inout);
extern int64_t rattle_vg_factored_adamw_row_f32(float *w_row, float *m_row, const float *g_row, const float *s1, uint64_t cols, float s0_r, float clip_inv_scale, float b1, float one_m_b1, float wd_mult, float neg_step, float eps);
extern int64_t rattle_vg_dense_adamw_chunk_f32(float *w, float *m, const float *g, const float *v_sqrt, uint64_t n, float clip_inv_scale, float b1, float one_m_b1, float wd_mult, float neg_step, float eps);
extern int64_t rattle_vg_delta_maxabs_chunk_f32(const float *w, const float *anc, uint64_t n, float *out_max);
extern int64_t rattle_vg_pack_int4_chunk_f32(const float *w, const float *anc, uint8_t *out_q, uint64_t n, float inv_scale);
extern int64_t rattle_vg_xor_restore_chunk_u64(uint64_t *dst, const uint64_t *prev, uint64_t n);

static uint64_t g_rattle_calls = 0;

uint64_t rattle_vg_get_call_count(void) {
    return __atomic_load_n(&g_rattle_calls, __ATOMIC_RELAXED);
}

static inline void bump_calls(uint64_t k) {
    __atomic_fetch_add(&g_rattle_calls, k, __ATOMIC_RELAXED);
}

// Hardware AVX2 + F16C conversion (Ryzen 5 5600 znver3 native)
static inline void f16_to_f32_vec(const uint16_t *src, float *dst, uint64_t n) {
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(src + i));
        __m256 f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, f);
    }
    for (; i < n; ++i) {
        dst[i] = _cvtsh_ss(src[i]);
    }
}

static inline void f32_to_f16_vec(const float *src, uint16_t *dst, uint64_t n) {
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 f = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(dst + i), h);
    }
    for (; i < n; ++i) {
        dst[i] = _cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
}

// -----------------------------------------------------------------------------
// Zero-spin persistent POSIX pthreads pool (max 16 threads)
// -----------------------------------------------------------------------------
#define MAX_POOL 16

typedef void (*task_fn_t)(int tid, int nt, void *ctx);

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    pthread_t threads[MAX_POOL];
    int n_spawned;
    uint64_t gen;
    int active_nt;
    int remaining;
    task_fn_t fn;
    void *ctx;
} pool_t;

static pool_t g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_start = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .n_spawned = 0,
    .gen = 0,
    .active_nt = 0,
    .remaining = 0,
    .fn = NULL,
    .ctx = NULL,
};

static void *pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (g_pool.gen == my_gen) {
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
        }
        my_gen = g_pool.gen;
        int nt = g_pool.active_nt;
        task_fn_t fn = g_pool.fn;
        void *ctx = g_pool.ctx;
        pthread_mutex_unlock(&g_pool.mu);

        if (tid < nt && fn) {
            fn(tid, nt, ctx);
        }

        pthread_mutex_lock(&g_pool.mu);
        if (tid < nt) {
            g_pool.remaining -= 1;
            if (g_pool.remaining == 0) {
                pthread_cond_signal(&g_pool.cv_done);
            }
        }
        pthread_mutex_unlock(&g_pool.mu);
    }
    return NULL;
}

static void pool_run(int nt, task_fn_t fn, void *ctx) {
    if (nt <= 1) {
        fn(0, 1, ctx);
        return;
    }
    if (nt > MAX_POOL) nt = MAX_POOL;

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.n_spawned < nt - 1) {
        int tid = g_pool.n_spawned + 1;
        pthread_t th;
        if (pthread_create(&th, NULL, pool_worker, (void *)(intptr_t)tid) == 0) {
            pthread_detach(th);
            g_pool.threads[g_pool.n_spawned] = th;
            g_pool.n_spawned += 1;
        } else {
            nt = g_pool.n_spawned + 1;
            break;
        }
    }
    g_pool.active_nt = nt;
    g_pool.remaining = nt - 1;
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.gen += 1;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);

    fn(0, nt, ctx);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.remaining > 0) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
}

// -----------------------------------------------------------------------------
// 1. Multi-tensor gradient L2 squared norm (FP32 or FP16 pinned -> Pure-Rattle)
// -----------------------------------------------------------------------------
typedef struct {
    const void *const *ptrs;
    const uint64_t *lens;
    const int *is_f16;
    int n_tensors;
    float inv_scale_sq;
    double partial_sq[MAX_POOL];
    uint64_t partial_calls[MAX_POOL];
    int err[MAX_POOL];
} sqnorm_ctx_t;

static void sqnorm_task(int tid, int nt, void *vctx) {
    sqnorm_ctx_t *c = (sqnorm_ctx_t *)vctx;
    double acc = 0.0;
    uint64_t calls = 0;
    int err = 0;
    float fbuf[4096];
    for (int ti = 0; ti < c->n_tensors && !err; ++ti) {
        uint64_t n = c->lens[ti];
        int f16 = c->is_f16[ti];
        uint64_t chunk_sz = f16 ? 4096ULL : 16384ULL;
        uint64_t n_chunks = (n + chunk_sz - 1ULL) / chunk_sz;
        for (uint64_t ch = (uint64_t)tid; ch < n_chunks; ch += (uint64_t)nt) {
            uint64_t off = ch * chunk_sz;
            uint64_t cn = n - off;
            if (cn > chunk_sz) cn = chunk_sz;
            const float *gptr;
            if (f16) {
                f16_to_f32_vec(((const uint16_t *)c->ptrs[ti]) + off, fbuf, cn);
                gptr = fbuf;
            } else {
                gptr = ((const float *)c->ptrs[ti]) + off;
            }
            float lsq = 0.0f;
            int64_t rc = rattle_vg_grad_sqnorm_chunk_f32(gptr, cn, c->inv_scale_sq, &lsq);
            calls += 1;
            if (rc != 0 || !isfinite(lsq)) { err = 1; break; }
            acc += (double)lsq;
        }
    }
    c->partial_sq[tid] = acc;
    c->partial_calls[tid] = calls;
    c->err[tid] = err;
}

int64_t rattle_vg_mt_grad_sqnorm_mixed(
    const void *const *ptrs,
    const uint64_t *lens,
    const int *is_f16,
    int n_tensors,
    float inv_scale_sq,
    int nt,
    double *out_sq
) {
    if (n_tensors <= 0 || !ptrs || !lens || !is_f16 || !out_sq) return -1;
    if (nt < 1) nt = 1;
    if (nt > MAX_POOL) nt = MAX_POOL;
    sqnorm_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.ptrs = ptrs; ctx.lens = lens; ctx.is_f16 = is_f16;
    ctx.n_tensors = n_tensors; ctx.inv_scale_sq = inv_scale_sq;
    pool_run(nt, sqnorm_task, &ctx);

    double total = 0.0;
    uint64_t calls = 0;
    int err = 0;
    for (int t = 0; t < nt; ++t) {
        total += ctx.partial_sq[t];
        calls += ctx.partial_calls[t];
        err |= ctx.err[t];
    }
    bump_calls(calls);
    if (err || !isfinite(total)) return -4;
    *out_sq = total;
    return 0;
}

// -----------------------------------------------------------------------------
// 2. L1-Fused F16-IO Factored AdamW (pinned FP16 g -> Pure-Rattle -> pinned FP16 w_out!)
// -----------------------------------------------------------------------------
typedef struct {
    float *w, *m, *v0, *s0, *tls_v1;
    const void *g;
    uint16_t *w_f16_out;
    const float *s1;
    uint64_t rows, cols;
    int g_is_f16;
    float clip_inv, clip_inv_sq, b1, one_m_b1, b2, one_m_b2, inv_cols, col_scale, wd_mult, neg_step, eps;
    uint64_t calls[MAX_POOL];
    int err[MAX_POOL];
} fadamw_ctx_t;

static void fadamw_pass1_task(int tid, int nt, void *vctx) {
    fadamw_ctx_t *c = (fadamw_ctx_t *)vctx;
    uint64_t r0 = (c->rows * (uint64_t)tid) / (uint64_t)nt;
    uint64_t r1 = (c->rows * (uint64_t)(tid + 1)) / (uint64_t)nt;
    float *my_v1 = c->tls_v1 + (size_t)tid * (size_t)c->cols;
    uint64_t calls = 0;
    int err = 0;
    float g_row_buf[4096];
    for (uint64_t r = r0; r < r1; ++r) {
        const float *gptr;
        if (c->g_is_f16) {
            f16_to_f32_vec(((const uint16_t *)c->g) + r * c->cols, g_row_buf, c->cols);
            gptr = g_row_buf;
        } else {
            gptr = ((const float *)c->g) + r * c->cols;
        }
        float v0_cell = c->v0[r];
        int64_t rc = rattle_vg_factored_v_row_f32(
            gptr, my_v1, c->cols,
            c->clip_inv_sq, c->b2, c->one_m_b2, c->inv_cols, c->col_scale, &v0_cell
        );
        calls += 1;
        if (rc != 0) { err = 1; break; }
        c->v0[r] = v0_cell;
    }
    c->calls[tid] = calls;
    c->err[tid] = err;
}

static void fadamw_pass2_task(int tid, int nt, void *vctx) {
    fadamw_ctx_t *c = (fadamw_ctx_t *)vctx;
    uint64_t r0 = (c->rows * (uint64_t)tid) / (uint64_t)nt;
    uint64_t r1 = (c->rows * (uint64_t)(tid + 1)) / (uint64_t)nt;
    uint64_t calls = 0;
    int err = 0;
    float g_row_buf[4096];
    for (uint64_t r = r0; r < r1; ++r) {
        const float *gptr;
        if (c->g_is_f16) {
            f16_to_f32_vec(((const uint16_t *)c->g) + r * c->cols, g_row_buf, c->cols);
            gptr = g_row_buf;
        } else {
            gptr = ((const float *)c->g) + r * c->cols;
        }
        float *w_row = c->w + r * c->cols;
        int64_t rc = rattle_vg_factored_adamw_row_f32(
            w_row, c->m + r * c->cols, gptr, c->s1,
            c->cols, c->s0[r], c->clip_inv, c->b1, c->one_m_b1, c->wd_mult, c->neg_step, c->eps
        );
        calls += 1;
        if (rc != 0) { err = 1; break; }
        // Immediately convert updated w_row to pinned FP16 while still hot in L1d cache!
        if (c->w_f16_out != NULL) {
            f32_to_f16_vec(w_row, c->w_f16_out + r * c->cols, c->cols);
        }
    }
    c->calls[tid] = calls;
    c->err[tid] = err;
}

int64_t rattle_vg_mt_factored_adamw(
    float *w, float *m, const void *g, float *v0, float *v1,
    uint16_t *w_f16_out, int g_is_f16,
    uint64_t rows, uint64_t cols,
    float clip_inv, float b1, float b2, float bc1, float bc2, float lr, float wd, float eps,
    int nt
) {
    if (!w || !m || !g || !v0 || !v1 || rows == 0 || cols == 0 || cols > 4096) return -1;
    if (nt < 1) nt = 1;
    if (nt > MAX_POOL) nt = MAX_POOL;
    if ((uint64_t)nt > rows) nt = (int)rows;

    float *tls_v1 = (float *)calloc((size_t)nt * (size_t)cols, sizeof(float));
    float *s0 = (float *)malloc((size_t)rows * sizeof(float));
    float *s1 = (float *)malloc((size_t)cols * sizeof(float));
    if (!tls_v1 || !s0 || !s1) { free(tls_v1); free(s0); free(s1); return -2; }

    fadamw_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.w = w; ctx.m = m; ctx.g = g; ctx.v0 = v0; ctx.s0 = s0; ctx.s1 = s1; ctx.tls_v1 = tls_v1;
    ctx.w_f16_out = w_f16_out; ctx.g_is_f16 = g_is_f16;
    ctx.rows = rows; ctx.cols = cols;
    ctx.clip_inv = clip_inv;
    ctx.clip_inv_sq = clip_inv * clip_inv;
    ctx.b1 = b1; ctx.one_m_b1 = 1.0f - b1;
    ctx.b2 = b2; ctx.one_m_b2 = 1.0f - b2;
    ctx.inv_cols = 1.0f / (float)cols;
    ctx.col_scale = (1.0f - b2) * (clip_inv * clip_inv) / (float)rows;
    ctx.wd_mult = (wd > 0.0f) ? (1.0f - lr * wd) : 1.0f;
    ctx.neg_step = -lr / bc1;
    ctx.eps = eps;

    pool_run(nt, fadamw_pass1_task, &ctx);
    uint64_t calls = 0; int err = 0;
    for (int t = 0; t < nt; ++t) { calls += ctx.calls[t]; err |= ctx.err[t]; }
    if (err) { bump_calls(calls); free(tls_v1); free(s0); free(s1); return -4; }

    double v1_sum = 0.0;
    for (uint64_t c = 0; c < cols; ++c) {
        double col_acc = 0.0;
        for (int t = 0; t < nt; ++t) col_acc += (double)tls_v1[(size_t)t * (size_t)cols + c];
        float v1_new = b2 * v1[c] + (float)col_acc;
        v1[c] = v1_new;
        v1_sum += (double)v1_new;
        s1[c] = sqrtf(v1_new > 0.0f ? v1_new : 0.0f);
    }
    double v1_mean = v1_sum / (double)cols;
    if (v1_mean < 1e-30) v1_mean = 1e-30;
    float inv_denom_scale = (float)(1.0 / (v1_mean * (double)bc2));
    for (uint64_t r = 0; r < rows; ++r) {
        float x = v0[r] * inv_denom_scale;
        s0[r] = sqrtf(x > 0.0f ? x : 0.0f);
    }

    memset(ctx.calls, 0, sizeof(ctx.calls));
    memset(ctx.err, 0, sizeof(ctx.err));
    pool_run(nt, fadamw_pass2_task, &ctx);
    for (int t = 0; t < nt; ++t) { calls += ctx.calls[t]; err |= ctx.err[t]; }
    bump_calls(calls);

    free(tls_v1); free(s0); free(s1);
    return err ? -4 : 0;
}

// -----------------------------------------------------------------------------
// 3. Dense (1D/small) AdamW (FP16 or FP32 IO -> Pure-Rattle)
// -----------------------------------------------------------------------------
int64_t rattle_vg_mt_dense_adamw(
    float *w, float *m, const void *g, float *v,
    uint16_t *w_f16_out, int g_is_f16,
    uint64_t n,
    float clip_inv, float b1, float b2, float bc1, float bc2, float lr, float wd, float eps
) {
    if (!w || !m || !g || !v || n == 0) return -1;
    float one_m_b1 = 1.0f - b1;
    float one_m_b2 = 1.0f - b2;
    float inv_bc2 = 1.0f / bc2;
    float wd_mult = (wd > 0.0f) ? (1.0f - lr * wd) : 1.0f;
    float neg_step = -lr / bc1;
    float g_buf[4096];
    float v_sqrt_buf[4096];
    uint64_t calls = 0;

    for (uint64_t off = 0; off < n; off += 4096ULL) {
        uint64_t cn = n - off;
        if (cn > 4096ULL) cn = 4096ULL;
        const float *gptr;
        if (g_is_f16) {
            f16_to_f32_vec(((const uint16_t *)g) + off, g_buf, cn);
            gptr = g_buf;
        } else {
            gptr = ((const float *)g) + off;
        }
        for (uint64_t i = 0; i < cn; ++i) {
            float gs = gptr[i] * clip_inv;
            float vn = b2 * v[off + i] + one_m_b2 * gs * gs;
            v[off + i] = vn;
            v_sqrt_buf[i] = sqrtf((vn > 0.0f ? vn : 0.0f) * inv_bc2);
        }
        int64_t rc = rattle_vg_dense_adamw_chunk_f32(
            w + off, m + off, gptr, v_sqrt_buf, cn,
            clip_inv, b1, one_m_b1, wd_mult, neg_step, eps
        );
        calls += 1;
        if (rc != 0) { bump_calls(calls); return rc; }
        if (w_f16_out != NULL) {
            f32_to_f16_vec(w + off, w_f16_out + off, cn);
        }
    }
    bump_calls(calls);
    return 0;
}

// -----------------------------------------------------------------------------
// 4. Multi-threaded Direct-CPU Bit-Exact INT4 Delta Packer (0 PCIe traffic!)
// -----------------------------------------------------------------------------
typedef struct {
    const float *w, *anc;
    uint8_t *out_q;
    uint64_t n, n_chunks;
    float inv_scale;
    float partial_max[MAX_POOL];
    uint64_t calls[MAX_POOL];
    int err[MAX_POOL];
} int4_ctx_t;

static void int4_max_task(int tid, int nt, void *vctx) {
    int4_ctx_t *c = (int4_ctx_t *)vctx;
    float best = 0.0f;
    uint64_t calls = 0;
    int err = 0;
    for (uint64_t ch = (uint64_t)tid; ch < c->n_chunks; ch += (uint64_t)nt) {
        uint64_t off = ch * 16384ULL;
        uint64_t cn = c->n - off;
        if (cn > 16384ULL) cn = 16384ULL;
        int64_t rc = rattle_vg_delta_maxabs_chunk_f32(c->w + off, c->anc + off, cn, &best);
        calls += 1;
        if (rc != 0) { err = 1; break; }
    }
    c->partial_max[tid] = best;
    c->calls[tid] = calls;
    c->err[tid] = err;
}

static void int4_pack_task(int tid, int nt, void *vctx) {
    int4_ctx_t *c = (int4_ctx_t *)vctx;
    uint64_t calls = 0;
    int err = 0;
    for (uint64_t ch = (uint64_t)tid; ch < c->n_chunks; ch += (uint64_t)nt) {
        uint64_t off = ch * 16384ULL;
        uint64_t cn = c->n - off;
        if (cn > 16384ULL) cn = 16384ULL;
        int64_t rc = rattle_vg_pack_int4_chunk_f32(c->w + off, c->anc + off, c->out_q + (off / 2ULL), cn, c->inv_scale);
        calls += 1;
        if (rc != 0) { err = 1; break; }
    }
    c->calls[tid] = calls;
    c->err[tid] = err;
}

int64_t rattle_vg_mt_pack_int4_tensor(
    const float *w, const float *anc, uint8_t *out_q, uint64_t n, int nt, float *out_scale
) {
    if (!w || !anc || !out_q || !out_scale || n == 0 || (n % 2) != 0) return -1;
    uint64_t n_chunks = (n + 16383ULL) / 16384ULL;
    if (nt < 1) nt = 1;
    if (nt > MAX_POOL) nt = MAX_POOL;
    if ((uint64_t)nt > n_chunks) nt = (int)n_chunks;

    int4_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.w = w; ctx.anc = anc; ctx.out_q = out_q; ctx.n = n; ctx.n_chunks = n_chunks;
    pool_run(nt, int4_max_task, &ctx);
    float mmax = 0.0f;
    uint64_t calls = 0; int err = 0;
    for (int t = 0; t < nt; ++t) {
        if (ctx.partial_max[t] > mmax) mmax = ctx.partial_max[t];
        calls += ctx.calls[t];
        err |= ctx.err[t];
    }
    if (err || !isfinite(mmax)) { bump_calls(calls); return -4; }

    float scale = mmax / 7.0f;
    if (scale < 1e-12f) scale = 1e-12f;
    *out_scale = scale;
    ctx.inv_scale = 1.0f / scale;
    memset(ctx.calls, 0, sizeof(ctx.calls));
    memset(ctx.err, 0, sizeof(ctx.err));

    pool_run(nt, int4_pack_task, &ctx);
    for (int t = 0; t < nt; ++t) { calls += ctx.calls[t]; err |= ctx.err[t]; }
    bump_calls(calls);
    return err ? -4 : 0;
}

// -----------------------------------------------------------------------------
// 5. Multi-threaded 64-bit XOR Restore (Pure-Rattle OOB-free)
// -----------------------------------------------------------------------------
typedef struct {
    uint64_t *dst;
    const uint64_t *prev;
    uint64_t n_words, n_chunks;
    uint64_t calls[MAX_POOL];
    int err[MAX_POOL];
} xor_ctx_t;

static void xor_task(int tid, int nt, void *vctx) {
    xor_ctx_t *c = (xor_ctx_t *)vctx;
    uint64_t calls = 0;
    int err = 0;
    for (uint64_t ch = (uint64_t)tid; ch < c->n_chunks; ch += (uint64_t)nt) {
        uint64_t off = ch * 16384ULL;
        uint64_t cn = c->n_words - off;
        if (cn > 16384ULL) cn = 16384ULL;
        int64_t rc = rattle_vg_xor_restore_chunk_u64(c->dst + off, c->prev + off, cn);
        calls += 1;
        if (rc != 0) { err = 1; break; }
    }
    c->calls[tid] = calls;
    c->err[tid] = err;
}

int64_t rattle_vg_mt_xor_restore(uint8_t *dst, const uint8_t *prev, uint64_t n_bytes, int nt) {
    if (!dst || !prev) return -1;
    uint64_t n_words = n_bytes / 8ULL;
    if (n_words > 0) {
        uint64_t n_chunks = (n_words + 16383ULL) / 16384ULL;
        if (nt < 1) nt = 1;
        if (nt > MAX_POOL) nt = MAX_POOL;
        if ((uint64_t)nt > n_chunks) nt = (int)n_chunks;
        xor_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.dst = (uint64_t *)dst; ctx.prev = (const uint64_t *)prev;
        ctx.n_words = n_words; ctx.n_chunks = n_chunks;
        pool_run(nt, xor_task, &ctx);
        uint64_t calls = 0; int err = 0;
        for (int t = 0; t < nt; ++t) { calls += ctx.calls[t]; err |= ctx.err[t]; }
        bump_calls(calls);
        if (err) return -4;
    }
    for (uint64_t i = n_words * 8ULL; i < n_bytes; ++i) {
        dst[i] ^= prev[i];
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 6. Parallel RFC-1950 Standard Zlib Compression (zero libgomp!)
// -----------------------------------------------------------------------------
typedef struct {
    const uint8_t *src;
    uint64_t src_len, chunk_sz;
    int level;
    uint8_t *bufs[MAX_POOL];
    uint64_t lens[MAX_POOL];
    uint64_t slens[MAX_POOL];
    uLong adlers[MAX_POOL];
    int err[MAX_POOL];
} zlib_ctx_t;

static void zlib_task(int tid, int nt, void *vctx) {
    (void)nt;
    zlib_ctx_t *z = (zlib_ctx_t *)vctx;
    uint64_t start = (uint64_t)tid * z->chunk_sz;
    if (start >= z->src_len) {
        z->slens[tid] = 0; z->lens[tid] = 0; z->adlers[tid] = 1L;
        return;
    }
    uint64_t len = z->src_len - start;
    if (len > z->chunk_sz) len = z->chunk_sz;
    z->slens[tid] = len;

    uLong bound = deflateBound(NULL, (uLong)len) + 64;
    uint8_t *out_b = (uint8_t *)malloc((size_t)bound);
    if (!out_b) { z->err[tid] = 1; return; }
    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    // Raw deflate (windowBits = -15) so blocks can be concatenated with Z_SYNC_FLUSH + final Z_FINISH!
    if (deflateInit2(&zs, z->level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        free(out_b); z->err[tid] = 1; return;
    }
    zs.next_in = (Bytef *)(z->src + start);
    zs.avail_in = (uInt)len;
    zs.next_out = out_b;
    zs.avail_out = (uInt)bound;
    int is_last = (start + len >= z->src_len);
    int rc = deflate(&zs, is_last ? Z_FINISH : Z_SYNC_FLUSH);
    if ((is_last && rc != Z_STREAM_END) || (!is_last && rc != Z_OK)) {
        deflateEnd(&zs); free(out_b); z->err[tid] = 1; return;
    }
    z->bufs[tid] = out_b;
    z->lens[tid] = zs.total_out;
    z->adlers[tid] = adler32(1L, z->src + start, (uInt)len);
    deflateEnd(&zs);
}

int64_t rattle_vg_mt_compress_zlib(
    const uint8_t *src, uint64_t src_len,
    uint8_t *dst, uint64_t dst_cap,
    int level, int nt, uint64_t *out_len
) {
    if (!src || !dst || !out_len || src_len == 0) return -1;
    if (nt < 1) nt = 1;
    if (nt > MAX_POOL) nt = MAX_POOL;
    if (src_len < 262144ULL) nt = 1;

    zlib_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src = src; ctx.src_len = src_len;
    ctx.chunk_sz = (src_len + (uint64_t)nt - 1ULL) / (uint64_t)nt;
    ctx.level = level;

    pool_run(nt, zlib_task, &ctx);

    int err = 0;
    uint64_t total_raw = 0;
    for (int t = 0; t < nt; ++t) { err |= ctx.err[t]; total_raw += ctx.lens[t]; }
    if (err || total_raw + 6ULL > dst_cap) {
        for (int t = 0; t < nt; ++t) free(ctx.bufs[t]);
        return -2;
    }

    // Standard RFC-1950 zlib header: CMF=0x78, FLG=0x01 (level 1 fast)
    dst[0] = 0x78;
    dst[1] = 0x01;
    uint64_t pos = 2;
    uLong combined = 1L;
    for (int t = 0; t < nt; ++t) {
        if (ctx.slens[t] > 0) {
            memcpy(dst + pos, ctx.bufs[t], (size_t)ctx.lens[t]);
            pos += ctx.lens[t];
            combined = adler32_combine(combined, ctx.adlers[t], (off_t)ctx.slens[t]);
        }
        free(ctx.bufs[t]);
    }
    dst[pos++] = (uint8_t)((combined >> 24) & 0xFF);
    dst[pos++] = (uint8_t)((combined >> 16) & 0xFF);
    dst[pos++] = (uint8_t)((combined >> 8) & 0xFF);
    dst[pos++] = (uint8_t)(combined & 0xFF);
    *out_len = pos;
    return 0;
}
