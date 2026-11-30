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

// Kernel: dequantize NVFP4 row to FP32
// grid covers n_elements threads. Each thread writes one ggml-ordered element.
__global__ void dequant_nvfp4_row_kernel(
    const NVFP4Block* __restrict__ src,
    float* __restrict__ dst,
    int64_t n_elements)
{
    const int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_elements) return;

    const int64_t block_idx = tid / kNVFP4BlockSize;
    const int elem_in_block = static_cast<int>(tid % kNVFP4BlockSize);
    dst[tid] = nvfp4_dequant_element(src[block_idx], elem_in_block);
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

    // Each thread walks blocks of this row. A row can be longer than the block size.
    float partial_sum = 0.0f;
    for (int64_t b = tid; b < n_blocks_per_row; b += blockDim.x) {
        const NVFP4Block* w_block = weights + row * n_blocks_per_row + b;
        const float* xb = x + b * kNVFP4BlockSize;
        #pragma unroll
        for (int i = 0; i < kNVFP4BlockSize; ++i) {
            partial_sum += nvfp4_dequant_element(*w_block, i) * xb[i];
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
