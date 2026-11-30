// src/helpers/inkling2_hip_helper.cu - HIP helper worker for Inkling 2 Mini NVFP4 experts.
//
// Implements the strata_helper_api_v1 ABI for an AMD card hosting Inkling 2 Mini's NVFP4 experts.
// This is the HIP counterpart to the CUDA path in src/kernels/inkling2_expert.cu.
//
// The worker:
//   1. Opens a device and allocates slot arena for expert blobs (NVFP4 format)
//   2. Receives grouped expert work from the engine (slot, token indices, routing)
//   3. Computes expert outputs using the same NVFP4 kernels as CUDA
//   4. Returns packed output rows to the engine
//
// Build: compiled as HIP (gfx1030 for V620), linked as libstrata_helper_inkling2_hip.so
// The CUDA engine dlopens this library and calls strata_helper_api_v1 to get the API table.
#include "strata/helper/strata_helper_abi.h"
#include "strata/inkling2_expert.hpp"
#include "strata/inkling2_nvfp4.hpp"

#include <cuda_runtime.h>  // Renamed to HIP by hip_compat headers when building for AMD

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
#if defined(STRATA_USE_HIP)
constexpr const char* kBackend = "hip-inkling2";
// HIP compatibility
#define cudaErrorInvalidValue hipErrorInvalidValue
#else
constexpr const char* kBackend = "cuda-inkling2-worker";
#endif

int fail(char* err, size_t cap, const std::string& msg, int code = 1) {
    if (err && cap) std::snprintf(err, cap, "%s", msg.c_str());
    return code;
}

bool check(cudaError_t st, const char* what, char* err, size_t cap) {
    if (st == cudaSuccess) return true;
    fail(err, cap, std::string(kBackend) + " worker: " + what + ": " + cudaGetErrorString(st));
    return false;
}

struct DeviceScope {
    int previous = -1;
    bool ok = false;
    cudaError_t status = cudaSuccess;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status != cudaSuccess) { previous = -1; return; }
        status = cudaSetDevice(device);
        ok = status == cudaSuccess;
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
};

} // anonymous namespace

struct strata_helper_device {
    int device = -1;
    int64_t n_embd = 0;
    int64_t n_ff_exp = 0;
    int64_t n_expert = 0;
    int64_t max_entries = 0;
    int64_t max_tokens = 0;

    // Slot arena for expert blobs
    uint8_t* arena = nullptr;
    std::vector<uint64_t> slot_off;      // n_slots + 1
    std::vector<int64_t> slot_bytes;
    uint64_t arena_bytes = 0;

    // Streams and buffers
    cudaStream_t stream = nullptr;
    float* h_x = nullptr;                // pinned: max_tokens * n_embd
    float* h_out = nullptr;              // pinned: max_entries * n_embd
    float* d_x = nullptr;
    float* d_out = nullptr;

    // Router weights (FP32, device memory)
    float* d_router_weights = nullptr;   // n_embd * n_expert

    // Intermediate buffers for expert computation (reused across launches)
    float* d_gate_up = nullptr;          // 2 * n_ff_exp
    float* d_ff = nullptr;               // n_ff_exp
    float* d_expert_out = nullptr;       // n_embd

    // Per-launch state
    int32_t n_entries = 0;
    bool pending = false;
    std::vector<uint8_t> staging;        // verify read-back

    // Timing
    bool timing = false;
    cudaEvent_t ev[4] = {};
    double stage_us = 0.0;
    int32_t timed_tok = 0;
};

namespace {

size_t align256(size_t bytes) { return (bytes + 255) / 256 * 256; }

// HIP kernel implementations for Inkling 2 expert computation
// These are ports of the CUDA kernels to HIP for AMD GPUs

#if defined(STRATA_USE_HIP)

// Import inkling2 types for convenience
using namespace strata::inkling2;

// E2M1 value lookup table in device memory
__constant__ int8_t d_e2m1_values_hip[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// Decode UE4M3 scale byte to float (device version)
// Applies 0.5x factor per llama.cpp NVFP4 convention
__device__ __forceinline__ float ue4m3_to_float_hip(uint8_t v) {
    const uint32_t sign = (v >> 7) & 1;
    const uint32_t exp = (v >> 3) & 0xF;
    const uint32_t mant = v & 0x7;

    float val;
    if (exp == 0) {
        // Subnormal
        val = (1.0f / 128.0f) * (static_cast<float>(mant) / 8.0f);
    } else {
        // Normal: 2^(exp-7) * (1 + mant/8)
        // Use float exponentiation to handle negative exponents correctly
        int exp_val = static_cast<int>(exp) - 7;
        float pow2 = (exp_val >= 0) ? static_cast<float>(1 << exp_val)
                                    : (1.0f / static_cast<float>(1 << (-exp_val)));
        val = pow2 * (1.0f + static_cast<float>(mant) / 8.0f);
    }
    // Apply 0.5x factor per llama.cpp NVFP4 convention
    return (sign ? -val : val) * 0.5f;
}

// Dequantize one NVFP4 block (64 elements) to FP32
// NVFP4 uses split-8 packing (matching ggml block_nvfp4 layout):
//   - Elements 0-31: lo nibbles of bytes 0-31
//   - Elements 32-63: hi nibbles of bytes 0-31
// Sub-blocks: 0 = elements 0-15, 1 = elements 16-31, 2 = elements 32-47, 3 = elements 48-63
__device__ void dequant_nvfp4_block_hip(const NVFP4Block* block, float* out) {
    // Decode scales for each sub-block
    float scales[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        scales[s] = ue4m3_to_float_hip(block->d[s]);
    }

    // Split-8 packing: lo nibbles for elements 0-31, hi nibbles for elements 32-63
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const uint8_t byte = block->qs[i];
        const uint8_t lo = byte & 0xF;
        const uint8_t hi = (byte >> 4) & 0xF;

        // Lo nibble -> element i (sub-block 0 or 1)
        const int subblock_lo = i / 16;  // 0 for i<16, 1 for i>=16
        out[i] = scales[subblock_lo] * static_cast<float>(d_e2m1_values_hip[lo]);

        // Hi nibble -> element 32+i (sub-block 2 or 3)
        const int subblock_hi = 2 + (i / 16);  // 2 for i<16, 3 for i>=16
        out[32 + i] = scales[subblock_hi] * static_cast<float>(d_e2m1_values_hip[hi]);
    }
}

// Kernel: compute dot product of FP32 activation with NVFP4 weight row
__global__ void matvec_nvfp4_kernel_hip(
    const NVFP4Block* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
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
        dequant_nvfp4_block_hip(w_block, w_vals);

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

// Kernel: transposed matvec - compute y[col] = sum_i x[i] * W[i, col]
// where W is [n_rows, n_cols] in row-major NVFP4 format
// This is needed because the weight matrix is stored as [n_embd, n_out]
// but we need to compute x @ W (column-wise reduction), not W @ x (row-wise)
__global__ void matvec_nvfp4_transposed_kernel_hip(
    const NVFP4Block* __restrict__ weights,  // [n_rows, n_cols] in NVFP4
    const float* __restrict__ x,              // [n_rows]
    float* __restrict__ y,                    // [n_cols]
    int64_t n_rows,
    int64_t n_cols)
{
    // Each block computes one output column
    const int64_t col = blockIdx.x;
    if (col >= n_cols) return;

    const int tid = threadIdx.x;
    const int n_threads = blockDim.x;

    // Each thread handles a subset of rows
    float partial_sum = 0.0f;

    for (int64_t row = tid; row < n_rows; row += n_threads) {
        // Get the weight element W[row, col]
        // In NVFP4 format, element at (row, col) is in:
        //   - row has n_cols elements, stored in (n_cols / 64) NVFP4 blocks
        //   - element col is in block (col / 64) of row `row`, at position (col % 64)
        const int64_t n_blocks_per_row = n_cols / kNVFP4BlockSize;
        const int64_t block_idx = row * n_blocks_per_row + (col / kNVFP4BlockSize);
        const int elem_in_block = col % kNVFP4BlockSize;

        // Dequantize the specific element
        const NVFP4Block* block = weights + block_idx;
        const int subblock = elem_in_block / kNVFP4SubBlockSize;
        const float scale = ue4m3_to_float_hip(block->d[subblock]);

        uint8_t nibble;
        if (elem_in_block < 32) {
            nibble = block->qs[elem_in_block] & 0xF;
        } else {
            nibble = (block->qs[elem_in_block - 32] >> 4) & 0xF;
        }

        const float w_val = scale * static_cast<float>(d_e2m1_values_hip[nibble]);
        partial_sum += x[row] * w_val;
    }

    // Reduce within block
    __shared__ float sdata[256];
    sdata[tid] = partial_sum;
    __syncthreads();

    // Tree reduction
    for (int s = n_threads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[col] = sdata[0];
    }
}

// Kernel: scale a vector by a scalar
__global__ void scale_vector_kernel_hip(
    float* __restrict__ x,
    int64_t n,
    float scale)
{
    const int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    x[tid] *= scale;
}

// Kernel: SITU activation
__global__ void situ_kernel_hip(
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

// Debug kernel: dequantize a single NVFP4 block (64 elements)
__global__ void dequant_block_debug_kernel(const NVFP4Block* block, float* out) {
    const int tid = threadIdx.x;
    if (tid >= 64) return;

    // Decode scales
    float scales[4];
    for (int s = 0; s < 4; ++s) {
        scales[s] = ue4m3_to_float_hip(block->d[s]);
    }

    // Split-8 packing
    if (tid < 32) {
        // Lo nibble -> element tid
        const int subblock = tid / 16;
        const uint8_t nibble = block->qs[tid] & 0xF;
        out[tid] = scales[subblock] * static_cast<float>(d_e2m1_values_hip[nibble]);
    } else {
        // Hi nibble -> element tid
        const int subblock = 2 + (tid - 32) / 16;
        const uint8_t nibble = (block->qs[tid - 32] >> 4) & 0xF;
        out[tid] = scales[subblock] * static_cast<float>(d_e2m1_values_hip[nibble]);
    }
}

// Public HIP API functions
void dequant_block_debug(const NVFP4Block* block, float* out, cudaStream_t stream) {
    dequant_block_debug_kernel<<<1, 64, 0, stream>>>(block, out);
}

void matvec_nvfp4_hip(const NVFP4Block* weights, const float* x, float* y,
                      int64_t n_out, int64_t n_in, cudaStream_t stream) {
    matvec_nvfp4_kernel_hip<<<n_out, 64, 0, stream>>>(weights, x, y, n_out, n_in);
}

// Transposed matvec: y[col] = sum_i x[i] * W[i, col]
// where W is [n_rows, n_cols] in NVFP4 row-major format
void matvec_nvfp4_transposed_hip(const NVFP4Block* weights, const float* x, float* y,
                                  int64_t n_rows, int64_t n_cols, cudaStream_t stream) {
    // Each block computes one output column, use 256 threads per block
    const int threads = 256;
    matvec_nvfp4_transposed_kernel_hip<<<n_cols, threads, 0, stream>>>(weights, x, y, n_rows, n_cols);
}

void scale_vector_hip(float* x, int64_t n, float scale, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    scale_vector_kernel_hip<<<blocks, threads, 0, stream>>>(x, n, scale);
}

void situ_hip(const float* x_gate, const float* x_up, float* out, int64_t n,
              float beta, float linear_beta, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    situ_kernel_hip<<<blocks, threads, 0, stream>>>(x_gate, x_up, out, n, beta, linear_beta);
}

#else

// Non-HIP fallback (should not be used)
void matvec_nvfp4_hip(const NVFP4Block* weights, const float* x, float* y,
                      int64_t n_out, int64_t n_in, cudaStream_t stream) {}
void scale_vector_hip(float* x, int64_t n, float scale, cudaStream_t stream) {}
void situ_hip(const float* x_gate, const float* x_up, float* out, int64_t n,
              float beta, float linear_beta, cudaStream_t stream) {}

#endif

int w_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { cudaGetLastError(); return 0; }
    return n;
}

int w_device_name(int device, char* name, size_t cap) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) { cudaGetLastError(); return 1; }
    std::snprintf(name, cap, "%s (Inkling 2)", prop.name);
    return 0;
}

int w_preflight(int device, double* free_gib, char* err, size_t cap) {
    int n = 0;
    if (!check(cudaGetDeviceCount(&n), "cudaGetDeviceCount", err, cap)) return 1;
    if (device < 0 || device >= n) return fail(err, cap, std::string(kBackend) + " worker: device " + std::to_string(device) + " is not visible");
    DeviceScope scope(device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: cudaSetDevice: " + cudaGetErrorString(scope.status));
    size_t free_b = 0, total_b = 0;
    if (!check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err, cap)) return 1;
    if (free_gib) *free_gib = (double) free_b / 1073741824.0;
    return 0;
}

void release(strata_helper_device* d) {
    if (!d) return;
    DeviceScope scope(d->device);
    if (scope.ok) {
        if (d->stream) cudaStreamSynchronize(d->stream);
        if (d->arena) cudaFree(d->arena);
        if (d->d_x) cudaFree(d->d_x);
        if (d->d_out) cudaFree(d->d_out);
        if (d->d_router_weights) cudaFree(d->d_router_weights);
        if (d->d_gate_up) cudaFree(d->d_gate_up);
        if (d->d_ff) cudaFree(d->d_ff);
        if (d->d_expert_out) cudaFree(d->d_expert_out);
        if (d->h_x) cudaFreeHost(d->h_x);
        if (d->h_out) cudaFreeHost(d->h_out);
        for (cudaEvent_t& e : d->ev) if (e) cudaEventDestroy(e);
        if (d->stream) cudaStreamDestroy(d->stream);
    }
    delete d;
}

int w_open(int device, const strata_helper_open_params* p, strata_helper_device** out, char* err, size_t cap) {
    if (!p || !out || p->n_slots <= 0 || !p->slot_bytes || p->max_entries <= 0 || p->max_tokens <= 0 || p->n_embd <= 0 || p->n_ff <= 0)
        return fail(err, cap, std::string(kBackend) + " worker: bad open parameters");

    int n = 0;
    if (!check(cudaGetDeviceCount(&n), "cudaGetDeviceCount", err, cap)) return 1;
    if (device < 0 || device >= n) return fail(err, cap, std::string(kBackend) + " worker: device is not visible");

    auto d = std::unique_ptr<strata_helper_device, void (*)(strata_helper_device*)>(new strata_helper_device(), release);
    d->device = device;
    d->n_embd = p->n_embd;
    d->n_ff_exp = p->n_ff;
    d->n_expert = strata::inkling2::kInkling2NExpert;
    d->max_entries = p->max_entries;
    d->max_tokens = p->max_tokens;

    DeviceScope scope(device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: cudaSetDevice: " + cudaGetErrorString(scope.status));

    // Set up slot arena
    d->slot_off.resize((size_t) p->n_slots + 1);
    d->slot_bytes.assign(p->slot_bytes, p->slot_bytes + p->n_slots);
    uint64_t off = 0;
    for (int64_t s = 0; s < p->n_slots; ++s) {
        if (p->slot_bytes[s] <= 0) return fail(err, cap, std::string(kBackend) + " worker: a slot of no bytes");
        d->slot_off[(size_t) s] = off;
        off += ((uint64_t) p->slot_bytes[s] + 255) / 256 * 256;
    }
    d->slot_off[(size_t) p->n_slots] = off;
    d->arena_bytes = off;

    size_t free_b = 0, total_b = 0;
    if (!check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err, cap)) return 1;
    if (off + (512ull << 20) > free_b)
        return fail(err, cap, std::string(kBackend) + " worker: " + std::to_string(off >> 20) + " MiB of slots leave less than 512 MiB free");

    const size_t H = (size_t) p->n_embd;
    const size_t FF = (size_t) p->n_ff;
    const size_t T = (size_t) p->max_tokens;
    const size_t CAP = (size_t) p->max_entries;

    const bool ok =
        check(cudaMalloc((void**) &d->arena, off), "slot arena", err, cap) &&
        check(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking), "stream", err, cap) &&
        check(cudaHostAlloc((void**) &d->h_x, T * H * sizeof(float), cudaHostAllocPortable), "input staging", err, cap) &&
        check(cudaHostAlloc((void**) &d->h_out, CAP * H * sizeof(float), cudaHostAllocPortable), "result staging", err, cap) &&
        check(cudaMalloc((void**) &d->d_x, T * H * sizeof(float)), "input", err, cap) &&
        check(cudaMalloc((void**) &d->d_out, CAP * H * sizeof(float)), "result", err, cap) &&
        check(cudaMalloc((void**) &d->d_router_weights, H * d->n_expert * sizeof(float)), "router weights", err, cap) &&
        // Intermediate buffers for expert computation (reused across launches)
        check(cudaMalloc((void**) &d->d_gate_up, 2 * FF * sizeof(float)), "gate_up intermediate", err, cap) &&
        check(cudaMalloc((void**) &d->d_ff, FF * sizeof(float)), "ff intermediate", err, cap) &&
        check(cudaMalloc((void**) &d->d_expert_out, H * sizeof(float)), "expert_out intermediate", err, cap);

    if (!ok) return 1;

    if (const char* t = std::getenv("STRATA_HELPER_TIMING"); t && t[0] == '1') {
        d->timing = true;
        for (cudaEvent_t& e : d->ev)
            if (!check(cudaEventCreate(&e), "timing event", err, cap)) return 1;
    }

    *out = d.release();
    return 0;
}

void w_close(strata_helper_device* d) { release(d); }

bool slot_ok(const strata_helper_device* d, int32_t slot, int64_t bytes) {
    return d && slot >= 0 && (size_t) slot < d->slot_bytes.size() && bytes > 0 && bytes <= d->slot_bytes[(size_t) slot];
}

int w_fill_slot(strata_helper_device* d, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(d, slot, bytes) || !blob) return fail(err, cap, std::string(kBackend) + " worker: fill of a bad slot or size");
    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
    return check(cudaMemcpy(d->arena + d->slot_off[(size_t) slot], blob, (size_t) bytes, cudaMemcpyHostToDevice), "fill", err, cap) ? 0 : 1;
}

int w_read_slot(strata_helper_device* d, int32_t slot, uint8_t* dst, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(d, slot, bytes) || !dst) return fail(err, cap, std::string(kBackend) + " worker: read of a bad slot or size");
    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
    if (d->pending && !check(cudaStreamSynchronize(d->stream), "read wait", err, cap)) return 1;
    return check(cudaMemcpy(dst, d->arena + d->slot_off[(size_t) slot], (size_t) bytes, cudaMemcpyDeviceToHost), "read", err, cap) ? 0 : 1;
}

int w_verify_slot(strata_helper_device* d, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(d, slot, bytes) || !blob) return fail(err, cap, std::string(kBackend) + " worker: verify of a bad slot or size");
    d->staging.resize((size_t) bytes);
    const int rc = w_read_slot(d, slot, d->staging.data(), bytes, err, cap);
    if (rc) return rc;
    for (int64_t i = 0; i < bytes; ++i)
        if (d->staging[(size_t) i] != blob[i])
            return fail(err, cap, std::string(kBackend) + " worker: slot " + std::to_string(slot) + " differs from the arena at byte " + std::to_string(i), 2);
    return 0;
}

int w_begin(strata_helper_device* d, const strata_helper_launch* L, char* err, size_t cap) {
    if (!d || !L || !L->x || L->n_tok <= 0 || L->n_tok > d->max_tokens || L->n_entries < 0 || L->n_entries > d->max_entries)
        return fail(err, cap, std::string(kBackend) + " worker: a launch outside the opened bounds");

    d->n_entries = L->n_entries;
    d->pending = false;

    if (L->n_entries == 0) {
        d->pending = true;
        return 0;
    }

    const size_t H = (size_t) d->n_embd;
    const size_t FF = (size_t) d->n_ff_exp;
    const auto t_stage = std::chrono::steady_clock::now();

    std::memcpy(d->h_x, L->x, (size_t) L->n_tok * H * sizeof(float));

    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");

    if (d->timing) {
        d->stage_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_stage).count();
        d->timed_tok = (int32_t) L->n_tok;
        cudaEventRecord(d->ev[0], d->stream);
    }

    if (!check(cudaMemcpyAsync(d->d_x, d->h_x, (size_t) L->n_tok * H * sizeof(float), cudaMemcpyHostToDevice, d->stream), "copy input", err, cap))
        return 1;

    // HIP implementation: run expert computation on GPU using HIP kernels
    // For each group (slot/expert), for each token in that group:
    //   1. gate_up = x @ gate_up_weights * gate_up_scale
    //   2. h = SITU(gate, up)
    //   3. out_e = h @ down_weights * down_scale
    //   4. Store result

    // Use pre-allocated intermediate buffers from device struct (no per-launch allocation)
    float* d_gate_up = d->d_gate_up;
    float* d_ff = d->d_ff;
    float* d_expert_out = d->d_expert_out;

    cudaError_t cuda_err = cudaSuccess;

    // Zero output
    cudaMemsetAsync(d->d_out, 0, (size_t) L->n_entries * H * sizeof(float), d->stream);

    // For each group (each group corresponds to one expert/slot)
    for (int32_t g = 0; g < L->n_groups; ++g) {
        // For each token in this group
        for (int32_t i = L->start[g]; i < L->start[g + 1]; ++i) {
            // One slot is one (layer, expert) pair; every token routed to that expert shares it. The output
            // row is indexed by i below, so the nibble/scale data must NOT be offset by the entry index.
            const int32_t slot = L->slot[g];
            if (slot < 0 || (size_t) slot >= d->slot_bytes.size()) {
                cuda_err = cudaErrorInvalidValue;
                goto cleanup;
            }

            // Get expert blob pointers from slot arena
            const uint8_t* slot_ptr = d->arena + d->slot_off[(size_t) slot];
            const strata::inkling2::NVFP4Block* gate_up_ptr = reinterpret_cast<const strata::inkling2::NVFP4Block*>(slot_ptr);
            const size_t weight_bytes = strata::inkling2::nvfp4_expert_blob_bytes(d->n_embd, d->n_ff_exp);
            const strata::inkling2::NVFP4Block* down_ptr = reinterpret_cast<const strata::inkling2::NVFP4Block*>(slot_ptr + strata::inkling2::nvfp4_row_bytes(2 * d->n_ff_exp) * d->n_embd);

            // Companion scales are stored after the weight data as two F32 values:
            // [gate_up_scale, down_scale]. The test packs them at the end of the slot.
            // If the slot has extra bytes beyond the weight data, read the scales from there;
            // otherwise default to 1.0.
            float gate_up_scale = 1.0f;
            float down_scale = 1.0f;
            if (d->slot_bytes[(size_t) slot] >= (int64_t) weight_bytes + (int64_t) 2 * sizeof(float)) {
                const float* scales_ptr = reinterpret_cast<const float*>(slot_ptr + weight_bytes);
                // Scales are on device; copy to host for use in kernel launch args.
                // Use a stack staging buffer and a synchronous D2H copy.
                float h_scales[2] = {1.0f, 1.0f};
                cudaMemcpy(h_scales, scales_ptr, sizeof(h_scales), cudaMemcpyDeviceToHost);
                gate_up_scale = h_scales[0];
                down_scale = h_scales[1];
            }

            const int32_t tok = L->tok[i];
            if (tok < 0 || tok >= L->n_tok) {
                cuda_err = cudaErrorInvalidValue;
                goto cleanup;
            }

            const float* xt = d->d_x + (size_t) tok * H;
            float* outt = d->d_out + (size_t) i * H;

            // Step 1: gate_up = x @ gate_up_weights (NVFP4 transposed matvec)
            // gate_up weights are [n_embd, 2*n_ff_exp], compute x @ W (column-wise)
            matvec_nvfp4_transposed_hip(gate_up_ptr, xt, d_gate_up, d->n_embd, 2 * d->n_ff_exp, d->stream);

            // Multiply by companion scale
            scale_vector_hip(d_gate_up, 2 * d->n_ff_exp, gate_up_scale, d->stream);

            // Debug: print gate_up values
            if (const char* dbg = std::getenv("STRATA_HELPER_DEBUG"); dbg && dbg[0] == '1') {
                cudaStreamSynchronize(d->stream);
                std::vector<float> h_gate_up(2 * d->n_ff_exp);
                cudaMemcpy(h_gate_up.data(), d_gate_up, 2 * d->n_ff_exp * sizeof(float), cudaMemcpyDeviceToHost);
                std::fprintf(stderr, "HIP-DEBUG gate_up (first 5): ");
                for (int dbg_i = 0; dbg_i < 5 && dbg_i < 2 * (int)d->n_ff_exp; ++dbg_i)
                    std::fprintf(stderr, "%.3f ", h_gate_up[dbg_i]);
                std::fprintf(stderr, "\n");
            }

            // Step 2: SITU activation
            situ_hip(d_gate_up, d_gate_up + d->n_ff_exp, d_ff, d->n_ff_exp,
                     strata::inkling2::kInkling2ActBeta, strata::inkling2::kInkling2ActLinearBeta, d->stream);

            // Debug: print ff values
            if (const char* dbg = std::getenv("STRATA_HELPER_DEBUG"); dbg && dbg[0] == '1') {
                cudaStreamSynchronize(d->stream);
                std::vector<float> h_ff(d->n_ff_exp);
                cudaMemcpy(h_ff.data(), d_ff, d->n_ff_exp * sizeof(float), cudaMemcpyDeviceToHost);
                std::fprintf(stderr, "HIP-DEBUG ff (first 5): ");
                for (int dbg_i = 0; dbg_i < 5 && dbg_i < (int)d->n_ff_exp; ++dbg_i)
                    std::fprintf(stderr, "%.3f ", h_ff[dbg_i]);
                std::fprintf(stderr, "\n");
            }

            // Step 3: out_e = ff @ down_weights (NVFP4 transposed matvec)
            // down weights are [n_ff_exp, n_embd], compute ff @ W (column-wise)
            matvec_nvfp4_transposed_hip(down_ptr, d_ff, d_expert_out, d->n_ff_exp, d->n_embd, d->stream);

            // Multiply by companion scale
            scale_vector_hip(d_expert_out, d->n_embd, down_scale, d->stream);

            // Debug: print expert_out values
            if (const char* dbg = std::getenv("STRATA_HELPER_DEBUG"); dbg && dbg[0] == '1') {
                cudaStreamSynchronize(d->stream);
                std::vector<float> h_expert_out(d->n_embd);
                cudaMemcpy(h_expert_out.data(), d_expert_out, d->n_embd * sizeof(float), cudaMemcpyDeviceToHost);
                std::fprintf(stderr, "HIP-DEBUG expert_out (first 5): ");
                for (int dbg_i = 0; dbg_i < 5 && dbg_i < (int)d->n_embd; ++dbg_i)
                    std::fprintf(stderr, "%.3f ", h_expert_out[dbg_i]);
                std::fprintf(stderr, "\n");
            }

            // Step 4: Store result (already in d_out at the right position)
            // Copy d_expert_out to outt
            cudaMemcpyAsync(outt, d_expert_out, H * sizeof(float), cudaMemcpyDeviceToDevice, d->stream);
        }
    }

    // Copy results to host
    if (!check(cudaMemcpyAsync(d->h_out, d->d_out, (size_t) L->n_entries * H * sizeof(float), cudaMemcpyDeviceToHost, d->stream), "copy to host", err, cap)) {
        cuda_err = cudaErrorMemoryAllocation;
    }

cleanup:
    if (cuda_err != cudaSuccess) {
        return fail(err, cap, std::string(kBackend) + " worker: CUDA error: " + cudaGetErrorString(cuda_err));
    }

    if (d->timing) cudaEventRecord(d->ev[3], d->stream);
    d->pending = true;

    return 0;
}

int w_finish(strata_helper_device* d, const float** rows, char* err, size_t cap) {
    if (!d || !rows) return fail(err, cap, std::string(kBackend) + " worker: bad finish arguments");
    if (!d->pending) return fail(err, cap, std::string(kBackend) + " worker: finish without a begin");
    d->pending = false;

    if (d->n_entries > 0) {
        DeviceScope scope(d->device);
        if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
        if (!check(cudaStreamSynchronize(d->stream), "finish", err, cap)) return 1;

        if (d->timing) {
            float ms[3] = {};
            for (int i = 0; i < 3; ++i) cudaEventElapsedTime(&ms[i], d->ev[i], d->ev[i + 1]);
            std::fprintf(stderr, "helper-timing backend=%s n_tok=%d entries=%d stage_us=%.1f h2d_us=%.1f kernel_us=%.1f d2h_us=%.1f\n",
                         kBackend, (int) d->timed_tok, (int) d->n_entries, d->stage_us, 1e3 * ms[0], 1e3 * ms[1], 1e3 * ms[2]);
        }
    }

    *rows = d->h_out;
    return 0;
}

double w_gib(strata_helper_device* d) { return d ? (double) d->arena_bytes / 1073741824.0 : 0.0; }

const strata_helper_api kApi = {
    STRATA_HELPER_ABI_VERSION,
    (uint32_t) sizeof(strata_helper_api),
    kBackend,
    w_device_count,
    w_device_name,
    w_preflight,
    w_open,
    w_close,
    w_fill_slot,
    w_verify_slot,
    w_read_slot,
    w_begin,
    w_finish,
    w_gib,
    0,  // caps
    nullptr,  // begin_reduced
};

} // anonymous namespace

extern "C"
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const strata_helper_api* strata_helper_api_v1(void) { return &kApi; }
