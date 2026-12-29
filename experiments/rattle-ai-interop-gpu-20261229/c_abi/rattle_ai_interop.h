/* Copyright 2026 Open Rattle / ScAGI contributors — SPDX-License-Identifier: Apache-2.0
 *
 * General Multi-Language AI Interop C ABI (DLPack v1.0 + CUDA Driver + AnTT Fail-Closed Gate).
 * Callable zero-copy from Python (PyTorch/NumPy/JAX), C, C++20, Rust, Go, Julia, etc.
 */
#ifndef RATTLE_AI_INTEROP_H
#define RATTLE_AI_INTEROP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standard DLPack v1.0 ABI (exact binary layout compatible with PyTorch/NumPy/JAX/CuPy) */
typedef enum {
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLCUDAManaged = 13
} DLDeviceType;

typedef struct {
    int32_t device_type;
    int32_t device_id;
} DLDevice;

typedef enum {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
    kDLBfloat = 4U
} DLDataTypeCode;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;

/* Fail-closed contract error codes (1-to-1 with TensorInteropABI.antt) */
typedef enum {
    RAF_OK = 0,
    RAF_ERR_NULL = 1,
    RAF_ERR_NDIM = 2,
    RAF_ERR_OVERFLOW = 3,
    RAF_ERR_NON_CONTIGUOUS = 4,
    RAF_ERR_DTYPE = 5,
    RAF_ERR_DEVICE = 6,
    RAF_ERR_MISALIGNED_16B = 7,
    RAF_ERR_UNALIGNED_LEN = 8,
    RAF_ERR_SHAPE_MISMATCH = 9,
    RAF_ERR_ALIAS_OVERLAP = 10,
    RAF_ERR_CUDA_DRIVER = 11,
    RAF_ERR_CUBIN_HASH = 12,
    RAF_ERR_IO = 13,
    RAF_ERR_BROADCAST_DIM = 14
} RafStatus;

typedef struct {
    uint64_t base_addr;
    uint64_t numel;
    uint64_t byte_span;
    uint32_t elem_bytes;
    int32_t device_type;
    int32_t device_id;
    uint8_t dtype_code;
    uint8_t dtype_bits;
    uint8_t aligned_16b;
    uint8_t contiguous;
} RafTensorInfo;

typedef struct RafCudaModule RafCudaModule;

const char* raf_status_str(int32_t status);

/* Pure-C RFC 6234 SHA-256 hex digest helper (zero external crypto dependency) */
int32_t raf_sha256_file_hex(const char* path, char out_hex[65]);

/* Fail-closed DLPack tensor inspection & contract validation (CPU or CUDA) */
int32_t raf_dl_validate_tensor(const DLTensor* t, RafTensorInfo* out_info);
int32_t raf_dl_check_disjoint(const RafTensorInfo* a, const RafTensorInfo* b);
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
);

/* Attested CUDA SM87 CUBIN loader & fail-closed GPU launchers */
int32_t raf_cuda_load_cubin_verified(
    const char* cubin_path,
    const char* expected_sha256_hex, /* NULL skips pinning; 64-char hex enforces exact SHA-256 */
    RafCudaModule** out_mod
);
void raf_cuda_unload_cubin(RafCudaModule* mod);
uint64_t raf_cuda_launch_count(const RafCudaModule* mod);

int32_t raf_cuda_launch_dblock_mix_bf16(
    RafCudaModule* mod,
    const DLTensor* h_pre,
    const DLTensor* h_rec,
    const DLTensor* eps,
    const DLTensor* cond,
    const DLTensor* out,
    float alpha,
    float sigma,
    void* cuda_stream
);

int32_t raf_cuda_launch_dblock_mix_f32(
    RafCudaModule* mod,
    const DLTensor* h_pre,
    const DLTensor* h_rec,
    const DLTensor* eps,
    const DLTensor* cond,
    const DLTensor* out,
    float alpha,
    float sigma,
    void* cuda_stream
);

int32_t raf_cuda_launch_dblock_bwd_bf16(
    RafCudaModule* mod,
    const DLTensor* grad_out,
    const DLTensor* grad_hpre,
    const DLTensor* grad_hrec,
    float alpha,
    void* cuda_stream
);

int32_t raf_cuda_launch_gated_residual_bf16(
    RafCudaModule* mod,
    const DLTensor* h_prev,
    const DLTensor* h_new,
    const DLTensor* out,
    float gamma,
    void* cuda_stream
);

int32_t raf_cuda_launch_loop_mix_bf16(
    RafCudaModule* mod,
    const DLTensor* h_pre,
    const DLTensor* h_rec,
    const DLTensor* cond,
    const DLTensor* out,
    float beta,
    void* cuda_stream
);

int32_t raf_cuda_launch_euler_lerp_f32(
    RafCudaModule* mod,
    const DLTensor* a,
    const DLTensor* b,
    const DLTensor* out,
    float r,
    void* cuda_stream
);

/* Direct ABI offset/size readback for cross-language verification */
uint64_t raf_abi_dltensor_size(void);
uint64_t raf_abi_dlmanaged_size(void);

#ifdef __cplusplus
}
#endif
#endif /* RATTLE_AI_INTEROP_H */
