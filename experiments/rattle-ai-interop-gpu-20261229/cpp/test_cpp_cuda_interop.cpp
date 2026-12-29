// Copyright 2026 Open Rattle / ScAGI contributors — SPDX-License-Identifier: Apache-2.0
// Pure C++20 native client calling librattle_ai_interop.so + Jetson SM87 CUDA (ZERO Python!)
#include "rattle_ai_interop.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>

using cuInit_t = int(*)(unsigned int);
using cuDeviceGet_t = int(*)(int*, int);
using cuDevicePrimaryCtxRetain_t = int(*)(void**, int);
using cuCtxSetCurrent_t = int(*)(void*);
using cuMemAlloc_t = int(*)(uint64_t*, size_t);
using cuMemFree_t = int(*)(uint64_t);
using cuMemcpyHtoD_t = int(*)(uint64_t, const void*, size_t);
using cuMemcpyDtoH_t = int(*)(void*, uint64_t, size_t);
using cuCtxSynchronize_t = int(*)();

#define CU_OK(expr) do { int _r = (expr); if (_r != 0) { std::fprintf(stderr, "CUDA err %d at %s:%d\n", _r, #expr, __LINE__); return 2; } } while (0)

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <cubin_path> <expected_sha256>\n", argv[0]);
        return 1;
    }
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) { std::fprintf(stderr, "dlopen libcuda.so.1 failed\n"); return 2; }
    auto cuInit = reinterpret_cast<cuInit_t>(dlsym(lib, "cuInit"));
    auto cuDeviceGet = reinterpret_cast<cuDeviceGet_t>(dlsym(lib, "cuDeviceGet"));
    auto cuDevicePrimaryCtxRetain = reinterpret_cast<cuDevicePrimaryCtxRetain_t>(dlsym(lib, "cuDevicePrimaryCtxRetain"));
    auto cuCtxSetCurrent = reinterpret_cast<cuCtxSetCurrent_t>(dlsym(lib, "cuCtxSetCurrent"));
    auto cuMemAlloc = reinterpret_cast<cuMemAlloc_t>(dlsym(lib, "cuMemAlloc_v2"));
    auto cuMemFree = reinterpret_cast<cuMemFree_t>(dlsym(lib, "cuMemFree_v2"));
    auto cuMemcpyHtoD = reinterpret_cast<cuMemcpyHtoD_t>(dlsym(lib, "cuMemcpyHtoD_v2"));
    auto cuMemcpyDtoH = reinterpret_cast<cuMemcpyDtoH_t>(dlsym(lib, "cuMemcpyDtoH_v2"));
    auto cuCtxSynchronize = reinterpret_cast<cuCtxSynchronize_t>(dlsym(lib, "cuCtxSynchronize"));

    CU_OK(cuInit(0));
    int dev = 0; CU_OK(cuDeviceGet(&dev, 0));
    void* ctx = nullptr; CU_OK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_OK(cuCtxSetCurrent(ctx));

    // Negative test 1: bad SHA must fail-closed
    RafCudaModule* bad_mod = nullptr;
    int32_t rc_bad = raf_cuda_load_cubin_verified(argv[1], "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff", &bad_mod);
    if (rc_bad != RAF_ERR_CUBIN_HASH || bad_mod != nullptr) {
        std::fprintf(stderr, "Expected RAF_ERR_CUBIN_HASH, got %d\n", rc_bad);
        return 3;
    }

    RafCudaModule* mod = nullptr;
    int32_t rc = raf_cuda_load_cubin_verified(argv[1], argv[2], &mod);
    if (rc != RAF_OK) { std::fprintf(stderr, "load cubin failed: %s\n", raf_status_str(rc)); return 4; }

    constexpr int64_t D = 64;
    constexpr int64_t N = 4096;
    std::vector<float> h_pre(N), h_rec(N), h_eps(N), h_cond(D), h_out(N, 0.0f);
    for (int64_t i = 0; i < N; ++i) {
        h_pre[i] = std::sin(0.013f * static_cast<float>(i));
        h_rec[i] = std::cos(0.017f * static_cast<float>(i));
        h_eps[i] = 0.25f * std::sin(0.031f * static_cast<float>(i));
    }
    for (int64_t j = 0; j < D; ++j) h_cond[j] = 0.05f * static_cast<float>(j - 32);

    uint64_t d_pre = 0, d_rec = 0, d_eps = 0, d_cond = 0, d_out = 0;
    CU_OK(cuMemAlloc(&d_pre, N * sizeof(float)));
    CU_OK(cuMemAlloc(&d_rec, N * sizeof(float)));
    CU_OK(cuMemAlloc(&d_eps, N * sizeof(float)));
    CU_OK(cuMemAlloc(&d_cond, D * sizeof(float)));
    CU_OK(cuMemAlloc(&d_out, N * sizeof(float)));
    CU_OK(cuMemcpyHtoD(d_pre, h_pre.data(), N * sizeof(float)));
    CU_OK(cuMemcpyHtoD(d_rec, h_rec.data(), N * sizeof(float)));
    CU_OK(cuMemcpyHtoD(d_eps, h_eps.data(), N * sizeof(float)));
    CU_OK(cuMemcpyHtoD(d_cond, h_cond.data(), D * sizeof(float)));

    int64_t shape2[2] = { N / D, D };
    int64_t shape1[1] = { D };
    auto make_f32_dl = [](uint64_t ptr, int32_t ndim, int64_t* sh, uint64_t off = 0) {
        DLTensor t{};
        t.data = reinterpret_cast<void*>(static_cast<uintptr_t>(ptr));
        t.device = DLDevice{ kDLCUDA, 0 };
        t.ndim = ndim;
        t.dtype = DLDataType{ kDLFloat, 32, 1 };
        t.shape = sh;
        t.strides = nullptr;
        t.byte_offset = off;
        return t;
    };

    DLTensor t_pre = make_f32_dl(d_pre, 2, shape2);
    DLTensor t_rec = make_f32_dl(d_rec, 2, shape2);
    DLTensor t_eps = make_f32_dl(d_eps, 2, shape2);
    DLTensor t_cond = make_f32_dl(d_cond, 1, shape1);
    DLTensor t_out = make_f32_dl(d_out, 2, shape2);

    const float alpha = 0.35f, sigma = 0.15f;
    // Negative test 2: alias out == pre rejected
    if (raf_cuda_launch_dblock_mix_f32(mod, &t_pre, &t_rec, &t_eps, &t_cond, &t_pre, alpha, sigma, nullptr) != RAF_ERR_ALIAS_OVERLAP) return 5;
    // Negative test 3: misaligned byte_offset (+4 bytes) rejected
    DLTensor t_mis = make_f32_dl(d_pre, 2, shape2, 4);
    if (raf_cuda_launch_dblock_mix_f32(mod, &t_mis, &t_rec, &t_eps, &t_cond, &t_out, alpha, sigma, nullptr) != RAF_ERR_MISALIGNED_16B) return 6;

    // Positive GPU launch directly from C++20!
    rc = raf_cuda_launch_dblock_mix_f32(mod, &t_pre, &t_rec, &t_eps, &t_cond, &t_out, alpha, sigma, nullptr);
    if (rc != RAF_OK) { std::fprintf(stderr, "launch failed: %s\n", raf_status_str(rc)); return 7; }
    CU_OK(cuCtxSynchronize());
    CU_OK(cuMemcpyDtoH(h_out.data(), d_out, N * sizeof(float)));

    double max_diff = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        double ref = (1.0 - alpha) * h_pre[i] + alpha * h_rec[i] + sigma * h_eps[i] + h_cond[i % D];
        double diff = std::fabs(static_cast<double>(h_out[i]) - ref);
        if (diff > max_diff) max_diff = diff;
    }

    // Also test Euler Lerp F32x4 directly from C++20
    const float r = 0.25f;
    rc = raf_cuda_launch_euler_lerp_f32(mod, &t_pre, &t_rec, &t_out, r, nullptr);
    if (rc != RAF_OK) return 8;
    CU_OK(cuCtxSynchronize());
    CU_OK(cuMemcpyDtoH(h_out.data(), d_out, N * sizeof(float)));
    double max_diff_euler = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        double ref = r * h_pre[i] + (1.0 - r) * h_rec[i];
        double diff = std::fabs(static_cast<double>(h_out[i]) - ref);
        if (diff > max_diff_euler) max_diff_euler = diff;
    }

    uint64_t launches = raf_cuda_launch_count(mod);
    cuMemFree(d_pre); cuMemFree(d_rec); cuMemFree(d_eps); cuMemFree(d_cond); cuMemFree(d_out);
    raf_cuda_unload_cubin(mod);

    if (max_diff > 1e-6 || max_diff_euler > 1e-6) return 9;
    std::printf(
        "{\"ok\": true, \"lang\": \"C++20\", \"dblock_f32_max_diff\": %.3e, \"euler_f32_max_diff\": %.3e, "
        "\"negative_guards\": \"3/3\", \"cuda_launches\": %llu}\n",
        max_diff, max_diff_euler, static_cast<unsigned long long>(launches)
    );
    return 0;
}
