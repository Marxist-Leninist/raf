/* Copyright 2026 Open Rattle / ScAGI contributors — SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include "rattle_ai_interop.h"

#include <ctype.h>
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Minimal RFC 6234 SHA-256 (zero external OpenSSL/libcrypto dependency)
 * ============================================================================ */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_transform(Sha256Ctx* ctx, const uint8_t block[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)block[i*4] << 24) | ((uint32_t)block[i*4+1] << 16) |
               ((uint32_t)block[i*4+2] << 8) | ((uint32_t)block[i*4+3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i-15], 7) ^ rotr32(m[i-15], 18) ^ (m[i-15] >> 3);
        uint32_t s1 = rotr32(m[i-2], 17) ^ rotr32(m[i-2], 19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }
    uint32_t a=ctx->state[0], b=ctx->state[1], c=ctx->state[2], d=ctx->state[3];
    uint32_t e=ctx->state[4], f=ctx->state[5], g=ctx->state[6], h=ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0]+=a; ctx->state[1]+=b; ctx->state[2]+=c; ctx->state[3]+=d;
    ctx->state[4]+=e; ctx->state[5]+=f; ctx->state[6]+=g; ctx->state[7]+=h;
}

static void sha256_init(Sha256Ctx* ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0]=0x6a09e667u; ctx->state[1]=0xbb67ae85u; ctx->state[2]=0x3c6ef372u; ctx->state[3]=0xa54ff53au;
    ctx->state[4]=0x510e527fu; ctx->state[5]=0x9b05688cu; ctx->state[6]=0x1f83d9abu; ctx->state[7]=0x5be0cd19u;
}

static void sha256_update(Sha256Ctx* ctx, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512u;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final_hex(Sha256Ctx* ctx, char out_hex[65]) {
    size_t i = ctx->datalen;
    ctx->data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0;
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    for (int j = 0; j < 8; ++j) {
        ctx->data[63 - j] = (uint8_t)(ctx->bitlen >> (j * 8));
    }
    sha256_transform(ctx, ctx->data);
    static const char HEX[] = "0123456789abcdef";
    for (int w = 0; w < 8; ++w) {
        for (int b = 0; b < 4; ++b) {
            uint8_t v = (uint8_t)(ctx->state[w] >> (24 - b * 8));
            out_hex[(w * 4 + b) * 2] = HEX[v >> 4];
            out_hex[(w * 4 + b) * 2 + 1] = HEX[v & 0xfu];
        }
    }
    out_hex[64] = '\0';
}

int32_t raf_sha256_file_hex(const char* path, char out_hex[65]) {
    if (!path || !out_hex) return RAF_ERR_NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return RAF_ERR_IO;
    Sha256Ctx ctx;
    sha256_init(&ctx);
    uint8_t buf[16384];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        sha256_update(&ctx, buf, n);
    }
    int ferr = ferror(f);
    fclose(f);
    if (ferr) return RAF_ERR_IO;
    sha256_final_hex(&ctx, out_hex);
    return RAF_OK;
}

/* ============================================================================
 * Status strings & overflow-safe checked arithmetic
 * ============================================================================ */
const char* raf_status_str(int32_t status) {
    switch (status) {
        case RAF_OK: return "RAF_OK";
        case RAF_ERR_NULL: return "RAF_ERR_NULL";
        case RAF_ERR_NDIM: return "RAF_ERR_NDIM";
        case RAF_ERR_OVERFLOW: return "RAF_ERR_OVERFLOW";
        case RAF_ERR_NON_CONTIGUOUS: return "RAF_ERR_NON_CONTIGUOUS";
        case RAF_ERR_DTYPE: return "RAF_ERR_DTYPE";
        case RAF_ERR_DEVICE: return "RAF_ERR_DEVICE";
        case RAF_ERR_MISALIGNED_16B: return "RAF_ERR_MISALIGNED_16B";
        case RAF_ERR_UNALIGNED_LEN: return "RAF_ERR_UNALIGNED_LEN";
        case RAF_ERR_SHAPE_MISMATCH: return "RAF_ERR_SHAPE_MISMATCH";
        case RAF_ERR_ALIAS_OVERLAP: return "RAF_ERR_ALIAS_OVERLAP";
        case RAF_ERR_CUDA_DRIVER: return "RAF_ERR_CUDA_DRIVER";
        case RAF_ERR_CUBIN_HASH: return "RAF_ERR_CUBIN_HASH";
        case RAF_ERR_IO: return "RAF_ERR_IO";
        case RAF_ERR_BROADCAST_DIM: return "RAF_ERR_BROADCAST_DIM";
        default: return "RAF_ERR_UNKNOWN";
    }
}

static int mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int add_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
    if (b > UINT64_MAX - a) return 0;
    *out = a + b;
    return 1;
}

/* ============================================================================
 * Fail-Closed DLPack v1.0 Validator (matches TensorInteropABI.antt)
 * ============================================================================ */
int32_t raf_dl_validate_tensor(const DLTensor* t, RafTensorInfo* out_info) {
    if (!t || !out_info) return RAF_ERR_NULL;
    if (!t->data || !t->shape) return RAF_ERR_NULL;
    if (t->ndim < 1 || t->ndim > 8) return RAF_ERR_NDIM;
    if (t->dtype.lanes != 1) return RAF_ERR_DTYPE;

    uint32_t elem_bytes = 0;
    if (t->dtype.bits == 8 && (t->dtype.code == kDLInt || t->dtype.code == kDLUInt)) {
        elem_bytes = 1;
    } else if (t->dtype.bits == 16 && (t->dtype.code == kDLFloat || t->dtype.code == kDLBfloat)) {
        elem_bytes = 2;
    } else if (t->dtype.bits == 32 && (t->dtype.code == kDLFloat || t->dtype.code == kDLInt || t->dtype.code == kDLUInt)) {
        elem_bytes = 4;
    } else if (t->dtype.bits == 64 && (t->dtype.code == kDLFloat || t->dtype.code == kDLInt || t->dtype.code == kDLUInt)) {
        elem_bytes = 8;
    } else {
        return RAF_ERR_DTYPE;
    }

    uint64_t numel = 1;
    for (int32_t d = 0; d < t->ndim; ++d) {
        if (t->shape[d] <= 0) return RAF_ERR_SHAPE_MISMATCH;
        if (!mul_u64_checked(numel, (uint64_t)t->shape[d], &numel)) return RAF_ERR_OVERFLOW;
    }

    uint8_t contiguous = 1;
    if (t->strides != NULL) {
        int64_t expected_stride = 1;
        for (int32_t d = t->ndim - 1; d >= 0; --d) {
            if (t->shape[d] > 1) {
                if (t->strides[d] != expected_stride) {
                    contiguous = 0;
                    break;
                }
            }
            if (t->shape[d] > 0 && expected_stride > INT64_MAX / t->shape[d]) {
                return RAF_ERR_OVERFLOW;
            }
            expected_stride *= t->shape[d];
        }
    }

    uint64_t byte_span = 0;
    if (!mul_u64_checked(numel, (uint64_t)elem_bytes, &byte_span)) return RAF_ERR_OVERFLOW;

    uint64_t base_addr = 0;
    if (!add_u64_checked((uint64_t)(uintptr_t)t->data, t->byte_offset, &base_addr)) {
        return RAF_ERR_OVERFLOW;
    }
    uint64_t end_check = 0;
    if (!add_u64_checked(base_addr, byte_span, &end_check)) return RAF_ERR_OVERFLOW;

    out_info->base_addr = base_addr;
    out_info->numel = numel;
    out_info->byte_span = byte_span;
    out_info->elem_bytes = elem_bytes;
    out_info->device_type = t->device.device_type;
    out_info->device_id = t->device.device_id;
    out_info->dtype_code = t->dtype.code;
    out_info->dtype_bits = t->dtype.bits;
    out_info->aligned_16b = ((base_addr & 15u) == 0u) ? 1u : 0u;
    out_info->contiguous = contiguous;
    return RAF_OK;
}

int32_t raf_dl_check_disjoint(const RafTensorInfo* a, const RafTensorInfo* b) {
    if (!a || !b) return RAF_ERR_NULL;
    if (a->device_type != b->device_type || a->device_id != b->device_id) {
        return RAF_OK; /* different address spaces */
    }
    uint64_t a_end = a->base_addr + a->byte_span;
    uint64_t b_end = b->base_addr + b->byte_span;
    if (a_end <= b->base_addr || b_end <= a->base_addr) {
        return RAF_OK;
    }
    return RAF_ERR_ALIAS_OVERLAP;
}

static int32_t check_cuda_vec_tensor(
    const DLTensor* t,
    uint8_t expect_code,
    uint8_t expect_bits,
    uint32_t expect_vec_lanes,
    int32_t expect_dev_id,
    RafTensorInfo* out_info
) {
    int32_t rc = raf_dl_validate_tensor(t, out_info);
    if (rc != RAF_OK) return rc;
    if (out_info->device_type != kDLCUDA) return RAF_ERR_DEVICE;
    if (expect_dev_id >= 0 && out_info->device_id != expect_dev_id) return RAF_ERR_DEVICE;
    if (!out_info->contiguous) return RAF_ERR_NON_CONTIGUOUS;
    if (out_info->dtype_code != expect_code || out_info->dtype_bits != expect_bits) return RAF_ERR_DTYPE;
    if (!out_info->aligned_16b) return RAF_ERR_MISALIGNED_16B;
    if (out_info->numel == 0 || (out_info->numel % expect_vec_lanes) != 0) return RAF_ERR_UNALIGNED_LEN;
    if (out_info->numel > UINT32_MAX) return RAF_ERR_OVERFLOW;
    return RAF_OK;
}

int32_t raf_dl_check_dblock_contract(
    const DLTensor* h_pre,
    const DLTensor* h_rec,
    const DLTensor* eps,
    const DLTensor* cond,
    const DLTensor* out,
    uint8_t expect_dtype_code,
    uint8_t expect_dtype_bits,
    uint32_t expect_vec_lanes,
    uint64_t* out_numel,
    uint64_t* out_hidden_dim
) {
    RafTensorInfo ip, ir, ie, ic, io;
    int32_t rc;
    if ((rc = check_cuda_vec_tensor(h_pre, expect_dtype_code, expect_dtype_bits, expect_vec_lanes, -1, &ip)) != RAF_OK) return rc;
    int32_t dev_id = ip.device_id;
    if ((rc = check_cuda_vec_tensor(h_rec, expect_dtype_code, expect_dtype_bits, expect_vec_lanes, dev_id, &ir)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(eps, expect_dtype_code, expect_dtype_bits, expect_vec_lanes, dev_id, &ie)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(cond, expect_dtype_code, expect_dtype_bits, expect_vec_lanes, dev_id, &ic)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(out, expect_dtype_code, expect_dtype_bits, expect_vec_lanes, dev_id, &io)) != RAF_OK) return rc;

    if (ip.numel != ir.numel || ip.numel != ie.numel || ip.numel != io.numel) return RAF_ERR_SHAPE_MISMATCH;
    if (ic.numel == 0 || (ip.numel % ic.numel) != 0) return RAF_ERR_BROADCAST_DIM;

    /* Output MUST be strictly disjoint from EVERY read input (Theorem 2) */
    if ((rc = raf_dl_check_disjoint(&io, &ip)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&io, &ir)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&io, &ie)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&io, &ic)) != RAF_OK) return rc;

    if (out_numel) *out_numel = ip.numel;
    if (out_hidden_dim) *out_hidden_dim = ic.numel;
    return RAF_OK;
}

/* ============================================================================
 * Dynamic CUDA Driver Loader & Fail-Closed SM87 Kernel Dispatcher
 * ============================================================================ */
typedef int (*cuModuleLoadData_fn)(void**, const void*);
typedef int (*cuModuleUnload_fn)(void*);
typedef int (*cuModuleGetFunction_fn)(void**, void*, const char*);
typedef int (*cuLaunchKernel_fn)(
    void*, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void*, void**, void**
);

struct RafCudaModule {
    void* libcuda;
    void* cu_mod;
    cuModuleUnload_fn unload_fn;
    cuLaunchKernel_fn launch_fn;
    void* fn_dblock_bf16;
    void* fn_dblock_f32;
    void* fn_dblock_bwd_bf16;
    void* fn_gated_res_bf16;
    void* fn_loop_mix_bf16;
    void* fn_euler_f32;
    uint64_t launches;
    char sha256_hex[65];
};

static int hex_eq_ci(const char* a, const char* b) {
    for (int i = 0; i < 64; ++i) {
        if (!a[i] || !b[i]) return 0;
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return 0;
    }
    return a[64] == '\0' && b[64] == '\0';
}

int32_t raf_cuda_load_cubin_verified(
    const char* cubin_path,
    const char* expected_sha256_hex,
    RafCudaModule** out_mod
) {
    if (!cubin_path || !out_mod) return RAF_ERR_NULL;
    *out_mod = NULL;

    char actual_hex[65];
    int32_t rc = raf_sha256_file_hex(cubin_path, actual_hex);
    if (rc != RAF_OK) return rc;
    if (expected_sha256_hex && expected_sha256_hex[0] != '\0') {
        if (!hex_eq_ci(actual_hex, expected_sha256_hex)) return RAF_ERR_CUBIN_HASH;
    }

    FILE* f = fopen(cubin_path, "rb");
    if (!f) return RAF_ERR_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return RAF_ERR_IO; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 64 * 1024 * 1024) { fclose(f); return RAF_ERR_IO; }
    rewind(f);
    uint8_t* img = (uint8_t*)malloc((size_t)sz);
    if (!img) { fclose(f); return RAF_ERR_IO; }
    if (fread(img, 1, (size_t)sz, f) != (size_t)sz) { free(img); fclose(f); return RAF_ERR_IO; }
    fclose(f);

    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("/usr/lib/aarch64-linux-gnu/libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) { free(img); return RAF_ERR_CUDA_DRIVER; }

    cuModuleLoadData_fn load_fn = (cuModuleLoadData_fn)dlsym(lib, "cuModuleLoadData");
    cuModuleUnload_fn unload_fn = (cuModuleUnload_fn)dlsym(lib, "cuModuleUnload");
    cuModuleGetFunction_fn get_fn = (cuModuleGetFunction_fn)dlsym(lib, "cuModuleGetFunction");
    cuLaunchKernel_fn launch_fn = (cuLaunchKernel_fn)dlsym(lib, "cuLaunchKernel");
    if (!load_fn || !unload_fn || !get_fn || !launch_fn) {
        dlclose(lib); free(img); return RAF_ERR_CUDA_DRIVER;
    }

    void* cu_mod = NULL;
    int cu_rc = load_fn(&cu_mod, img);
    free(img);
    if (cu_rc != 0 || !cu_mod) {
        dlclose(lib); return RAF_ERR_CUDA_DRIVER;
    }

    RafCudaModule* m = (RafCudaModule*)calloc(1, sizeof(RafCudaModule));
    if (!m) { unload_fn(cu_mod); dlclose(lib); return RAF_ERR_IO; }
    m->libcuda = lib;
    m->cu_mod = cu_mod;
    m->unload_fn = unload_fn;
    m->launch_fn = launch_fn;
    memcpy(m->sha256_hex, actual_hex, 65);

    if (get_fn(&m->fn_dblock_bf16, cu_mod, "rattle_sm87_dblock_latent_mix_v4_bf16") != 0 ||
        get_fn(&m->fn_dblock_f32, cu_mod, "rattle_sm87_dblock_latent_mix_v4_f32") != 0 ||
        get_fn(&m->fn_dblock_bwd_bf16, cu_mod, "rattle_sm87_dblock_bwd_v4_bf16") != 0 ||
        get_fn(&m->fn_gated_res_bf16, cu_mod, "rattle_sm87_gated_residual_v4_bf16") != 0 ||
        get_fn(&m->fn_loop_mix_bf16, cu_mod, "rattle_sm87_fused_loop_mix_bias_v4_bf16") != 0 ||
        get_fn(&m->fn_euler_f32, cu_mod, "rattle_sm87_euler_lerp_v4_f32") != 0) {
        unload_fn(cu_mod);
        dlclose(lib);
        free(m);
        return RAF_ERR_CUDA_DRIVER;
    }
    *out_mod = m;
    return RAF_OK;
}

void raf_cuda_unload_cubin(RafCudaModule* mod) {
    if (!mod) return;
    if (mod->cu_mod && mod->unload_fn) mod->unload_fn(mod->cu_mod);
    if (mod->libcuda) dlclose(mod->libcuda);
    free(mod);
}

uint64_t raf_cuda_launch_count(const RafCudaModule* mod) {
    return mod ? mod->launches : 0;
}

static int32_t launch_1d(RafCudaModule* mod, void* fn, uint64_t work_items, void** params, void* stream) {
    const unsigned int block = 256u;
    unsigned int grid = (unsigned int)((work_items + block - 1u) / block);
    if (grid == 0u) return RAF_ERR_UNALIGNED_LEN;
    int cu_rc = mod->launch_fn(fn, grid, 1u, 1u, block, 1u, 1u, 0u, stream, params, NULL);
    if (cu_rc != 0) return RAF_ERR_CUDA_DRIVER;
    mod->launches += 1u;
    return RAF_OK;
}

int32_t raf_cuda_launch_dblock_mix_bf16(
    RafCudaModule* mod, const DLTensor* h_pre, const DLTensor* h_rec,
    const DLTensor* eps, const DLTensor* cond, const DLTensor* out,
    float alpha, float sigma, void* cuda_stream
) {
    if (!mod) return RAF_ERR_NULL;
    uint64_t numel = 0, hidden = 0;
    int32_t rc = raf_dl_check_dblock_contract(h_pre, h_rec, eps, cond, out, kDLBfloat, 16, 8, &numel, &hidden);
    if (rc != RAF_OK) return rc;
    uint64_t p_out = (uint64_t)(uintptr_t)out->data + out->byte_offset;
    uint64_t p_pre = (uint64_t)(uintptr_t)h_pre->data + h_pre->byte_offset;
    uint64_t p_rec = (uint64_t)(uintptr_t)h_rec->data + h_rec->byte_offset;
    uint64_t p_eps = (uint64_t)(uintptr_t)eps->data + eps->byte_offset;
    uint64_t p_cond = (uint64_t)(uintptr_t)cond->data + cond->byte_offset;
    float oma = 1.0f - alpha;
    uint32_t d_u32 = (uint32_t)hidden;
    uint32_t n_u32 = (uint32_t)numel;
    void* args[] = { &p_out, &p_pre, &p_rec, &p_eps, &p_cond, &alpha, &oma, &sigma, &d_u32, &n_u32 };
    return launch_1d(mod, mod->fn_dblock_bf16, numel / 8u, args, cuda_stream);
}

int32_t raf_cuda_launch_dblock_mix_f32(
    RafCudaModule* mod, const DLTensor* h_pre, const DLTensor* h_rec,
    const DLTensor* eps, const DLTensor* cond, const DLTensor* out,
    float alpha, float sigma, void* cuda_stream
) {
    if (!mod) return RAF_ERR_NULL;
    uint64_t numel = 0, hidden = 0;
    int32_t rc = raf_dl_check_dblock_contract(h_pre, h_rec, eps, cond, out, kDLFloat, 32, 4, &numel, &hidden);
    if (rc != RAF_OK) return rc;
    uint64_t p_out = (uint64_t)(uintptr_t)out->data + out->byte_offset;
    uint64_t p_pre = (uint64_t)(uintptr_t)h_pre->data + h_pre->byte_offset;
    uint64_t p_rec = (uint64_t)(uintptr_t)h_rec->data + h_rec->byte_offset;
    uint64_t p_eps = (uint64_t)(uintptr_t)eps->data + eps->byte_offset;
    uint64_t p_cond = (uint64_t)(uintptr_t)cond->data + cond->byte_offset;
    float oma = 1.0f - alpha;
    uint32_t d_u32 = (uint32_t)hidden;
    uint32_t n_u32 = (uint32_t)numel;
    void* args[] = { &p_out, &p_pre, &p_rec, &p_eps, &p_cond, &alpha, &oma, &sigma, &d_u32, &n_u32 };
    return launch_1d(mod, mod->fn_dblock_f32, numel / 4u, args, cuda_stream);
}

int32_t raf_cuda_launch_dblock_bwd_bf16(
    RafCudaModule* mod, const DLTensor* grad_out, const DLTensor* grad_hpre,
    const DLTensor* grad_hrec, float alpha, void* cuda_stream
) {
    if (!mod) return RAF_ERR_NULL;
    RafTensorInfo igo, igp, igr;
    int32_t rc;
    if ((rc = check_cuda_vec_tensor(grad_out, kDLBfloat, 16, 8, -1, &igo)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(grad_hpre, kDLBfloat, 16, 8, igo.device_id, &igp)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(grad_hrec, kDLBfloat, 16, 8, igo.device_id, &igr)) != RAF_OK) return rc;
    if (igo.numel != igp.numel || igo.numel != igr.numel) return RAF_ERR_SHAPE_MISMATCH;
    if ((rc = raf_dl_check_disjoint(&igp, &igo)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&igr, &igo)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&igp, &igr)) != RAF_OK) return rc;
    uint64_t p_gp = igp.base_addr, p_gr = igr.base_addr, p_go = igo.base_addr;
    float oma = 1.0f - alpha;
    uint32_t n_u32 = (uint32_t)igo.numel;
    void* args[] = { &p_gp, &p_gr, &p_go, &oma, &alpha, &n_u32 };
    return launch_1d(mod, mod->fn_dblock_bwd_bf16, igo.numel / 8u, args, cuda_stream);
}

int32_t raf_cuda_launch_gated_residual_bf16(
    RafCudaModule* mod, const DLTensor* h_prev, const DLTensor* h_new,
    const DLTensor* out, float gamma, void* cuda_stream
) {
    if (!mod) return RAF_ERR_NULL;
    RafTensorInfo ip, inew, io;
    int32_t rc;
    if ((rc = check_cuda_vec_tensor(h_prev, kDLBfloat, 16, 8, -1, &ip)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(h_new, kDLBfloat, 16, 8, ip.device_id, &inew)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(out, kDLBfloat, 16, 8, ip.device_id, &io)) != RAF_OK) return rc;
    if (ip.numel != inew.numel || ip.numel != io.numel) return RAF_ERR_SHAPE_MISMATCH;
    if ((rc = raf_dl_check_disjoint(&io, &ip)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&io, &inew)) != RAF_OK) return rc;
    uint64_t p_out = io.base_addr, p_prev = ip.base_addr, p_new = inew.base_addr;
    uint32_t n_u32 = (uint32_t)ip.numel;
    void* args[] = { &p_out, &p_prev, &p_new, &gamma, &n_u32 };
    return launch_1d(mod, mod->fn_gated_res_bf16, ip.numel / 8u, args, cuda_stream);
}

int32_t raf_cuda_launch_loop_mix_bf16(
    RafCudaModule* mod, const DLTensor* h_pre, const DLTensor* h_rec,
    const DLTensor* cond, const DLTensor* out, float beta, void* cuda_stream
) {
    if (!mod) return RAF_ERR_NULL;
    RafTensorInfo ip, ir, ic, io;
    int32_t rc;
    if ((rc = check_cuda_vec_tensor(h_pre, kDLBfloat, 16, 8, -1, &ip)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(h_rec, kDLBfloat, 16, 8, ip.device_id, &ir)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(cond, kDLBfloat, 16, 8, ip.device_id, &ic)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(out, kDLBfloat, 16, 8, ip.device_id, &io)) != RAF_OK) return rc;
    if (ip.numel != ir.numel || ip.numel != io.numel) return RAF_ERR_SHAPE_MISMATCH;
    if (ic.numel == 0 || (ip.numel % ic.numel) != 0) return RAF_ERR_BROADCAST_DIM;
    if ((rc = raf_dl_check_disjoint(&io, &ip)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&io, &ir)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&io, &ic)) != RAF_OK) return rc;
    uint64_t p_out = io.base_addr, p_pre = ip.base_addr, p_rec = ir.base_addr, p_cond = ic.base_addr;
    float omb = 1.0f - beta;
    uint32_t d_u32 = (uint32_t)ic.numel, n_u32 = (uint32_t)ip.numel;
    void* args[] = { &p_out, &p_pre, &p_rec, &p_cond, &beta, &omb, &d_u32, &n_u32 };
    return launch_1d(mod, mod->fn_loop_mix_bf16, ip.numel / 8u, args, cuda_stream);
}

int32_t raf_cuda_launch_euler_lerp_f32(
    RafCudaModule* mod, const DLTensor* a, const DLTensor* b,
    const DLTensor* out, float r, void* cuda_stream
) {
    if (!mod) return RAF_ERR_NULL;
    RafTensorInfo ia, ib, io;
    int32_t rc;
    if ((rc = check_cuda_vec_tensor(a, kDLFloat, 32, 4, -1, &ia)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(b, kDLFloat, 32, 4, ia.device_id, &ib)) != RAF_OK) return rc;
    if ((rc = check_cuda_vec_tensor(out, kDLFloat, 32, 4, ia.device_id, &io)) != RAF_OK) return rc;
    if (ia.numel != ib.numel || ia.numel != io.numel) return RAF_ERR_SHAPE_MISMATCH;
    if ((rc = raf_dl_check_disjoint(&io, &ia)) != RAF_OK) return rc;
    if ((rc = raf_dl_check_disjoint(&io, &ib)) != RAF_OK) return rc;
    uint64_t p_out = io.base_addr, p_a = ia.base_addr, p_b = ib.base_addr;
    float omr = 1.0f - r;
    uint32_t n_u32 = (uint32_t)ia.numel;
    void* args[] = { &p_out, &p_a, &p_b, &r, &omr, &n_u32 };
    return launch_1d(mod, mod->fn_euler_f32, ia.numel / 4u, args, cuda_stream);
}

uint64_t raf_abi_dltensor_size(void) { return (uint64_t)sizeof(DLTensor); }
uint64_t raf_abi_dlmanaged_size(void) { return (uint64_t)sizeof(DLManagedTensor); }
