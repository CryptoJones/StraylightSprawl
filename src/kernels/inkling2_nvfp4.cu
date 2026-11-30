// src/kernels/inkling2_nvfp4.cu - CUDA kernels for NVFP4 dequantization and matmul.
//
// Implements NVFP4 weight dequantization and matrix-vector multiplication for Inkling 2 Mini
// expert computation. Activations are FP32 (or Q8_1 for faster kernels), weights are NVFP4.
//
// Reference: ggml/src/ggml-cuda/vecdotq.cuh vec_dot_nvfp4_q8_1
#include "strata/inkling2_nvfp4.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace strata::inkling2 {
namespace cuda {

namespace {

// E2M1 value lookup table in device memory
__constant__ int8_t d_e2m1_values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// Decode UE4M3 scale byte to float (device version)
// Applies 0.5x factor per llama.cpp NVFP4 convention
__device__ __forceinline__ float ue4m3_to_float_dev(uint8_t v) {
    const uint32_t sign = (v >> 7) & 1;
    const uint32_t exp = (v >> 3) & 0xF;
    const uint32_t mant = v & 0x7;

    float val;
    if (exp == 0) {
        // Subnormal
        val = (1.0f / 128.0f) * (static_cast<float>(mant) / 8.0f);
    } else {
        // Normal
        val = static_cast<float>(1 << (exp - 7)) * (1.0f + static_cast<float>(mant) / 8.0f);
    }
    // Apply 0.5x factor per llama.cpp NVFP4 convention
    return (sign ? -val : val) * 0.5f;
}

// Dequantize one NVFP4 block (64 elements) to FP32
// NVFP4 uses split-8 packing (matching ggml block_nvfp4 layout):
//   - Elements 0-31: lo nibbles of bytes 0-31
//   - Elements 32-63: hi nibbles of bytes 0-31
// Sub-blocks: 0 = elements 0-15, 1 = elements 16-31, 2 = elements 32-47, 3 = elements 48-63
__device__ void dequant_nvfp4_block(const NVFP4Block* block, float* out) {
    // Decode scales for each sub-block
    float scales[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        scales[s] = ue4m3_to_float_dev(block->d[s]);
    }

    // Split-8 packing: lo nibbles for elements 0-31, hi nibbles for elements 32-63
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const uint8_t byte = block->qs[i];
        const uint8_t lo = byte & 0xF;
        const uint8_t hi = (byte >> 4) & 0xF;

        // Lo nibble -> element i (sub-block 0 or 1)
        const int subblock_lo = i / 16;  // 0 for i<16, 1 for i>=16
        out[i] = scales[subblock_lo] * static_cast<float>(d_e2m1_values[lo]);

        // Hi nibble -> element 32+i (sub-block 2 or 3)
        const int subblock_hi = 2 + (i / 16);  // 2 for i<16, 3 for i>=16
        out[32 + i] = scales[subblock_hi] * static_cast<float>(d_e2m1_values[hi]);
    }
}

// Kernel: dequantize NVFP4 row to FP32
// grid: (n_blocks, 1, 1), block: (64, 1, 1)
// Each thread handles one element
// NVFP4 uses split-8 packing: elements 0-31 from lo nibbles, elements 32-63 from hi nibbles
__global__ void dequant_nvfp4_row_kernel(
    const NVFP4Block* __restrict__ src,
    float* __restrict__ dst,
    int64_t n_elements)
{
    const int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_elements) return;

    const int64_t block_idx = tid / kNVFP4BlockSize;
    const int64_t elem_in_block = tid % kNVFP4BlockSize;

    // Decode scales for the sub-block containing this element
    const int subblock = elem_in_block / kNVFP4SubBlockSize;
    const float scale = ue4m3_to_float_dev(src[block_idx].d[subblock]);

    // Split-8 packing: elements 0-31 from lo nibbles, elements 32-63 from hi nibbles
    uint8_t nibble;
    if (elem_in_block < 32) {
        // Lo nibble of byte elem_in_block
        nibble = src[block_idx].qs[elem_in_block] & 0xF;
    } else {
        // Hi nibble of byte (elem_in_block - 32)
        nibble = (src[block_idx].qs[elem_in_block - 32] >> 4) & 0xF;
    }

    dst[tid] = scale * static_cast<float>(d_e2m1_values[nibble]);
}

// Kernel: compute dot product of FP32 activation with NVFP4 weight row
// Each block handles one output element (one row of weights)
// grid: (n_out, 1, 1), block: (64, 1, 1)
// Each thread handles one NVFP4 block (64 elements) of the dot product
__global__ void matvec_nvfp4_kernel(
    const NVFP4Block* __restrict__ weights,  // [n_out_rows, n_in / 64] blocks
    const float* __restrict__ x,             // [n_in]
    float* __restrict__ y,                   // [n_out]
    int64_t n_out,
    int64_t n_in)
{
    const int64_t row = blockIdx.x;
    if (row >= n_out) return;

    const int64_t n_blocks_per_row = n_in / kNVFP4BlockSize;
    const int tid = threadIdx.x;

    // Each thread computes partial sum over one NVFP4 block
    float partial_sum = 0.0f;

    if (tid < n_blocks_per_row) {
        const NVFP4Block* w_block = weights + row * n_blocks_per_row + tid;
        const int64_t x_offset = tid * kNVFP4BlockSize;

        // Decode the weight block
        float w_vals[kNVFP4BlockSize];
        dequant_nvfp4_block(w_block, w_vals);

        // Dot product with activation
        #pragma unroll
        for (int i = 0; i < kNVFP4BlockSize; ++i) {
            partial_sum += w_vals[i] * x[x_offset + i];
        }
    }

    // Reduce within block
    __shared__ float sdata[64];
    sdata[tid] = partial_sum;
    __syncthreads();

    // Tree reduction
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = sdata[0];
    }
}

// Kernel: SITU activation (design doc section 2.4)
// h = (beta * tanh(g/beta) * sigmoid(g)) * (linear_beta * tanh(u/linear_beta))
// x_gate, x_up: [n] inputs
// out: [n] output
__global__ void situ_kernel(
    const float* __restrict__ x_gate,
    const float* __restrict__ x_up,
    float* __restrict__ out,
    int64_t n,
    float beta,
    float linear_beta)
{
    const int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const float g = x_gate[tid];
    const float u = x_up[tid];

    // SITU: (beta * tanh(g/beta) * sigmoid(g)) * (linear_beta * tanh(u/linear_beta))
    const float g_scaled = g / beta;
    const float u_scaled = u / linear_beta;
    const float sigmoid_g = 1.0f / (1.0f + expf(-g));

    out[tid] = (beta * tanhf(g_scaled) * sigmoid_g) * (linear_beta * tanhf(u_scaled));
}

} // anonymous namespace

// Public API: dequantize NVFP4 row to FP32
void dequant_nvfp4_row(const NVFP4Block* src, float* dst, int64_t n_elements, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (n_elements + threads - 1) / threads;
    dequant_nvfp4_row_kernel<<<blocks, threads, 0, stream>>>(src, dst, n_elements);
}

// Public API: matrix-vector multiply with NVFP4 weights
// weights: [n_out, n_in] in NVFP4 format (row-major, n_in must be multiple of 64)
// x: [n_in] FP32 activation
// y: [n_out] FP32 output
void matvec_nvfp4(const NVFP4Block* weights, const float* x, float* y,
                  int64_t n_out, int64_t n_in, cudaStream_t stream) {
    // Each block computes one output row
    matvec_nvfp4_kernel<<<n_out, 64, 0, stream>>>(weights, x, y, n_out, n_in);
}

// Public API: SITU activation
void situ(const float* x_gate, const float* x_up, float* out, int64_t n, float beta, float linear_beta, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    situ_kernel<<<blocks, threads, 0, stream>>>(x_gate, x_up, out, n, beta, linear_beta);
}

} // namespace cuda
} // namespace strata::inkling2
