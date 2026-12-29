#pragma once

#include "common.cuh"

#include <cstdint>

struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_device;

bool ggml_cuda_raf_mmvq_enabled();
void ggml_cuda_raf_mmvq_prepare();
bool ggml_cuda_raf_should_bypass_mmq_few(ggml_type type_x, int64_t ncols_x, int64_t nrows_x, int64_t ne11);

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
    cudaStream_t stream);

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
    cudaStream_t stream);
