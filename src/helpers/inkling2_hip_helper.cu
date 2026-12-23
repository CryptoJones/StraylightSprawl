// src/helpers/inkling2_hip_helper.cu - HIP helper worker for Inkling 2 Mini experts.
//
// Implements the strata_helper_api_v1 ABI for an AMD card hosting Inkling 2 Mini's experts.
// NVFP4 (ggml type 40) keeps the existing dot. Q8_0 (ggml type 8, no companion scale) uses a
// direct fp32 dot of each 34-byte block. This is the HIP counterpart to src/kernels/inkling2_expert.cu.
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
#include "strata/inkling2_quant_tables.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/q8_1_host.hpp"

#include <cuda_runtime.h>  // Renamed to HIP by hip_compat headers when building for AMD

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(STRATA_USE_HIP)
// Device copies of the ggml IQ grids. Uploaded from inkling2_quant_tables.hpp in w_open.
// Names stay in the global namespace so hipMemcpyToSymbol can see them.
__device__ uint64_t strata_d_iq2xxs_grid[256];
__device__ uint64_t strata_d_iq2xs_grid[512];
__device__ uint64_t strata_d_iq2s_grid[1024];
__device__ uint32_t strata_d_iq3xxs_grid[256];
__device__ uint32_t strata_d_iq3s_grid[512];
__device__ uint64_t strata_d_iq1s_grid[2048];

namespace strata::inkling2::lbdev {
#define STRATA_LB_QUAL __device__
#define STRATA_LB_U64(name, i) (::strata_d_##name[(i)])
#define STRATA_LB_U32(name, i) (::strata_d_##name[(i)])
#include "strata/inkling2_lowbit.inl"
#undef STRATA_LB_U32
#undef STRATA_LB_U64
#undef STRATA_LB_QUAL
}  // namespace strata::inkling2::lbdev
#endif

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

// One routed token of one expert. Weight and scale pointers are device addresses.
struct ExpertEntry {
    const uint8_t* gate_up;
    const uint8_t* down;
    const float* scales;   // [gate_up_scale, down_scale] in d_slot_scales
    int32_t tok;
    int32_t pad;
};

struct strata_helper_device {
    int device = -1;
    static constexpr int32_t kFillStages = 4;
    int64_t n_embd = 0;
    int64_t n_ff_exp = 0;
    int64_t n_expert = 0;
    int64_t max_entries = 0;
    int64_t max_tokens = 0;

    // Slot arena for expert blobs
    uint8_t* arena = nullptr;
    std::vector<uint64_t> slot_off;      // n_slots + 1
    std::vector<int64_t> slot_bytes;
    std::vector<int64_t> filled_bytes;   // bytes last passed to fill_slot, 0 if empty
    uint64_t arena_bytes = 0;

    // Streams and buffers
    cudaStream_t stream = nullptr;
    cudaStream_t fill_stream = nullptr;
    uint8_t* h_fill[kFillStages] = {};
    float* h_fill_scales = nullptr;      // pinned: kFillStages * 2 floats
    cudaEvent_t fill_ev[kFillStages] = {};
    int32_t fill_next = 0;
    float* h_x = nullptr;                // pinned: max_tokens * n_embd
    uint8_t* h_q8_x = nullptr;           // pinned: max_tokens * (n_embd / 32) * 36
    float* h_out = nullptr;              // pinned: max_entries * n_embd (n_tok * n_embd when reduced)
    float* h_reduced = nullptr;          // pinned: max_tokens * n_embd, reduced D2H prefix only
    float* d_x = nullptr;
    float* d_out = nullptr;
    float* d_sum = nullptr;              // reduced result: max_tokens * n_embd
    // begin_reduced staging: packed-row index and routing weight per routed entry (n_tok * k <= max_entries)
    int32_t* h_red_row = nullptr;        // pinned: max_entries
    float* h_red_w = nullptr;            // pinned: max_entries
    int32_t* d_red_row = nullptr;
    float* d_red_w = nullptr;

    // Router weights (FP32, device memory)
    float* d_router_weights = nullptr;   // n_embd * n_expert

    // Reused across launches. d_ff holds every entry's SITU hidden row.
    // d_q8_x and d_q8_ff hold Q8_1 quantized activations (36 bytes per 32 elements).
    // d_slot_scales is n_slots*2 floats uploaded once in fill_slot (never copied back).
    float* d_ff = nullptr;               // max_entries * n_ff_exp
    uint8_t* d_q8_x = nullptr;           // max_tokens * (n_embd / 32) * 36
    uint8_t* d_q8_ff = nullptr;          // max_entries * (n_ff_exp / 32) * 36
    float* d_slot_scales = nullptr;      // n_slots * 2
    ExpertEntry* d_entries = nullptr;
    ExpertEntry* h_entries = nullptr;

    // Per-launch state
    int32_t n_entries = 0;
    bool pending = false;
    bool reduced = false;
    std::vector<uint8_t> staging;        // verify read-back

    // Timing and dispatch mode
    bool q8_dp4a = false;
    bool timing = false;
    cudaEvent_t ev[4] = {};
    double stage_us = 0.0;
    int32_t timed_tok = 0;
};

namespace {
constexpr int32_t kFillStages = strata_helper_device::kFillStages;

// Four waves, eight rows each: one launch covers every entry of every group.
constexpr int kWaves = 4;
constexpr int kRowsPerWave = 8;
constexpr int kRowsPerBlock = kWaves * kRowsPerWave; // 32
constexpr int kThreads = kWaves * 32;                // 128, wave32 on gfx1030
size_t align256(size_t bytes) { return (bytes + 255) / 256 * 256; }

size_t expert_smem_bytes(int64_t n_act) {
    return static_cast<size_t>(n_act) * sizeof(float);
}

// Weighted sum of the packed expert rows into one row per token, as hip_helper.cu's reduce kernel.
// row[t*k+j] names the packed row of routed entry (t,j), or -1 when the helper did not compute it;
// the reduced row is what crosses the link instead of one full row per routed expert.
__global__ void reduce_experts_kernel(const float* parts, const int32_t* row, const float* weights,
                                      int32_t n_tok, int32_t k, int64_t n_embd, float* sum) {
    const int t = (int) blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || c >= n_embd) return;
    float v = 0.0f;
    const int64_t base = (int64_t) t * k;
    for (int32_t j = 0; j < k; ++j) {
        const int32_t r = row[base + j];
        if (r >= 0) v += parts[(int64_t) r * n_embd + c] * weights[base + j];
    }
    sum[(int64_t) t * n_embd + c] = v;
}

// HIP kernel implementations for Inkling 2 expert computation.
// One gate+SITU kernel and one down kernel cover every entry in the launch.
// Dequant matches ggml: per-16 split-8, UE4M3 via ue4m3_to_float, column-major row dots.

#if defined(STRATA_USE_HIP)

using namespace strata::inkling2;

// One NVFP4 block against 64 activations. Low nibbles of each 16, then the high nibbles.
// One accumulator, so the add order matches the scalar dequant loop.
__device__ float dot_one_block(const NVFP4Block* blk, const float* x) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(blk);
    const uint32_t sd = w[0];
    float partial = 0.f;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const float scale = ue4m3_to_float(static_cast<uint8_t>((sd >> (8 * sub)) & 0xFF));
        const uint32_t q0 = w[1 + 2 * sub];
        const uint32_t q1 = w[2 + 2 * sub];
        const float* xs = x + sub * 16;
        const uint8_t b0 = static_cast<uint8_t>(q0);
        const uint8_t b1 = static_cast<uint8_t>(q0 >> 8);
        const uint8_t b2 = static_cast<uint8_t>(q0 >> 16);
        const uint8_t b3 = static_cast<uint8_t>(q0 >> 24);
        const uint8_t b4 = static_cast<uint8_t>(q1);
        const uint8_t b5 = static_cast<uint8_t>(q1 >> 8);
        const uint8_t b6 = static_cast<uint8_t>(q1 >> 16);
        const uint8_t b7 = static_cast<uint8_t>(q1 >> 24);
        partial += scale * e2m1_to_float(b0 & 0xF) * xs[0];
        partial += scale * e2m1_to_float(b1 & 0xF) * xs[1];
        partial += scale * e2m1_to_float(b2 & 0xF) * xs[2];
        partial += scale * e2m1_to_float(b3 & 0xF) * xs[3];
        partial += scale * e2m1_to_float(b4 & 0xF) * xs[4];
        partial += scale * e2m1_to_float(b5 & 0xF) * xs[5];
        partial += scale * e2m1_to_float(b6 & 0xF) * xs[6];
        partial += scale * e2m1_to_float(b7 & 0xF) * xs[7];
        partial += scale * e2m1_to_float(b0 >> 4) * xs[8];
        partial += scale * e2m1_to_float(b1 >> 4) * xs[9];
        partial += scale * e2m1_to_float(b2 >> 4) * xs[10];
        partial += scale * e2m1_to_float(b3 >> 4) * xs[11];
        partial += scale * e2m1_to_float(b4 >> 4) * xs[12];
        partial += scale * e2m1_to_float(b5 >> 4) * xs[13];
        partial += scale * e2m1_to_float(b6 >> 4) * xs[14];
        partial += scale * e2m1_to_float(b7 >> 4) * xs[15];
    }
    return partial;
}

__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

struct Q81Block {
    uint32_t ds;     // packed fp16 (low 16 bits = scale d, high 16 bits = sum) matching ggml block_q8_1
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

size_t expert_q8_smem_bytes(int64_t n_act) {
    return static_cast<size_t>(n_act / 32) * sizeof(Q81Block);
}

__global__ void dequant_q8_1_rows_kernel(const Q81Block* __restrict__ q8, float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Q81Block& b = q8[i / 32];
    const float d = strata::kernels::f32_from_f16((uint16_t) (b.ds & 0xFFFFu));
    x[i] = d * (float) b.qs[i % 32];
}

// Unpack 8 E2M1 nibbles in q4 into two int32 words (.x = low nibbles, .y = high nibbles)
// holding exact signed int8 doubled-E2M1 values in [-12, 12].
__device__ __forceinline__ int2 unpack_e2m1_x8(uint32_t q4) {
    constexpr uint32_t t0 = 0x03020100u;
    constexpr uint32_t t1 = 0x0C080604u;
    constexpr uint32_t t2 = 0xFDFEFF00u;
    constexpr uint32_t t3 = 0xF4F8FAFCu;
    const uint32_t sel_lh = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t low0 = __byte_perm(t0, t1, q4);
    const uint32_t high0 = __byte_perm(t2, t3, q4);
    const uint32_t tmp0 = __byte_perm(low0, high0, sel_lh);
    const uint32_t low1 = __byte_perm(t0, t1, q4 >> 16);
    const uint32_t high1 = __byte_perm(t2, t3, q4 >> 16);
    const uint32_t tmp1 = __byte_perm(low1, high1, sel_lh >> 16);
    return make_int2(
        static_cast<int>(__byte_perm(tmp0, tmp1, 0x6420u)),
        static_cast<int>(__byte_perm(tmp0, tmp1, 0x7531u)));
}

__device__ __forceinline__ int read_i32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<int>(static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16));
}

// One NVFP4 block (64 weights, 4x16 sub-blocks) against two Q8_1 blocks (64 activations) via __dp4a.
__device__ __forceinline__ float dot_nvfp4_q8_1_block(const NVFP4Block* blk, const Q81Block* xq2) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(blk);
    const uint32_t sd = w[0];
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const Q81Block* xb = xq2 + (s >> 1);
        const int* xqs = reinterpret_cast<const int*>(xb->qs + ((s & 1) << 4));
        const int2 v0 = unpack_e2m1_x8(w[1 + 2 * s]);
        const int2 v1 = unpack_e2m1_x8(w[2 + 2 * s]);
        int sumi = __dp4a(v0.x, xqs[0], 0);
        sumi = __dp4a(v0.y, xqs[2], sumi);
        sumi = __dp4a(v1.x, xqs[1], sumi);
        sumi = __dp4a(v1.y, xqs[3], sumi);
        const float d8 = strata::kernels::f32_from_f16(static_cast<uint16_t>(xb->ds & 0xFFFFu));
        sum += (ue4m3_to_float(static_cast<uint8_t>((sd >> (8 * s)) & 0xFFu)) * d8) * static_cast<float>(sumi);
    }
    return sum;
}

__device__ __forceinline__ float dot_nvfp4_q8_1_row(const NVFP4Block* row, const Q81Block* xq, int n_blocks, int lane) {
    float sum = 0.f;
    for (int b = lane; b < n_blocks; b += 32)
        sum += dot_nvfp4_q8_1_block(row + b, xq + b * 2);
    return wave_sum(sum);
}

__device__ __forceinline__ float dot_q8_0_q8_1_block(const uint8_t* blk, const Q81Block* xb) {
    const uint16_t h = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
    const float wd = strata::kernels::f32_from_f16(h);
    const int* xqs = reinterpret_cast<const int*>(xb->qs);
    int sumi = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        sumi = __dp4a(read_i32_b2(blk + 2 + i * 4), xqs[i], sumi);
    const float d8 = strata::kernels::f32_from_f16(static_cast<uint16_t>(xb->ds & 0xFFFFu));
    return (wd * d8) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_q8_0_q8_1_row(const uint8_t* row, const Q81Block* xq, int n_blocks, int lane) {
    float sum = 0.f;
    for (int b = lane; b < n_blocks; b += 32)
        sum += dot_q8_0_q8_1_block(row + static_cast<int64_t>(b) * kQ8_0BlockBytes, xq + b);
    return wave_sum(sum);
}

// Q8_0 block: little-endian fp16 scale, then 32 int8 (FP32 fallback + dot_typed_block).
__device__ float dot_q8_block(const uint8_t* blk, const float* x) {
    const uint16_t h = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
    const float d = strata::kernels::f32_from_f16(h);
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
    float partial = 0.f;
    #pragma unroll
    for (int i = 0; i < kQ8_0BlockElems; ++i)
        partial += d * static_cast<float>(qs[i]) * x[i];
    return partial;
}

__device__ __forceinline__ float dot_nvfp4_f32_row(const NVFP4Block* row, const float* x, int n_blocks, int lane) {
    float sum = 0.f;
    for (int b = lane; b < n_blocks; b += 32)
        sum += dot_one_block(row + b, x + b * kNVFP4BlockSize);
    return wave_sum(sum);
}

__device__ __forceinline__ float dot_q8_0_f32_row(const uint8_t* row, const float* x, int n_blocks, int lane) {
    float sum = 0.f;
    for (int b = lane; b < n_blocks; b += 32)
        sum += dot_q8_block(row + static_cast<int64_t>(b) * kQ8_0BlockBytes, x + b * kQ8_0BlockElems);
    return wave_sum(sum);
}

__device__ __forceinline__ float situ_one(float g, float u, float beta, float linear_beta) {
    const float sigmoid_g = 1.0f / (1.0f + expf(-g));
    return (beta * tanhf(g / beta) * sigmoid_g) * (linear_beta * tanhf(u / linear_beta));
}

struct Nvfp4F32Policy {
    using Act = float;
    static size_t smem_bytes(int n_act) { return expert_smem_bytes(n_act); }
    static __device__ __forceinline__ int smem_u32_count(int n_act) { return n_act; }
    static __device__ __forceinline__ int act_row_stride(int n_act) { return n_act; }
    static __device__ __forceinline__ float dot_row(const uint8_t* base, int row, int n_blocks,
                                                      const float* sx, int lane) {
        return dot_nvfp4_f32_row(reinterpret_cast<const NVFP4Block*>(base) + static_cast<int64_t>(row) * n_blocks,
                                 sx, n_blocks, lane);
    }
};

struct Nvfp4Q81Policy {
    using Act = Q81Block;
    static size_t smem_bytes(int n_act) { return expert_q8_smem_bytes(n_act); }
    static __device__ __forceinline__ int smem_u32_count(int n_act) { return (n_act / 32) * 9; }
    static __device__ __forceinline__ int act_row_stride(int n_act) { return n_act / 32; }
    static __device__ __forceinline__ float dot_row(const uint8_t* base, int row, int n_blocks,
                                                      const Q81Block* sx, int lane) {
        return dot_nvfp4_q8_1_row(reinterpret_cast<const NVFP4Block*>(base) + static_cast<int64_t>(row) * n_blocks,
                                  sx, n_blocks, lane);
    }
};

struct Q80F32Policy {
    using Act = float;
    static size_t smem_bytes(int n_act) { return expert_smem_bytes(n_act); }
    static __device__ __forceinline__ int smem_u32_count(int n_act) { return n_act; }
    static __device__ __forceinline__ int act_row_stride(int n_act) { return n_act; }
    static __device__ __forceinline__ float dot_row(const uint8_t* base, int row, int n_blocks,
                                                      const float* sx, int lane) {
        const int64_t row_bytes = static_cast<int64_t>(n_blocks) * kQ8_0BlockBytes;
        return dot_q8_0_f32_row(base + static_cast<int64_t>(row) * row_bytes, sx, n_blocks, lane);
    }
};

struct Q80Q81Policy {
    using Act = Q81Block;
    static size_t smem_bytes(int n_act) { return expert_q8_smem_bytes(n_act); }
    static __device__ __forceinline__ int smem_u32_count(int n_act) { return (n_act / 32) * 9; }
    static __device__ __forceinline__ int act_row_stride(int n_act) { return n_act / 32; }
    static __device__ __forceinline__ float dot_row(const uint8_t* base, int row, int n_blocks,
                                                      const Q81Block* sx, int lane) {
        const int64_t row_bytes = static_cast<int64_t>(n_blocks) * kQ8_0BlockBytes;
        return dot_q8_0_q8_1_row(base + static_cast<int64_t>(row) * row_bytes, sx, n_blocks, lane);
    }
};

// Grid (tiles, n_entries). Loads one token activation row (FP32 or Q8_1) into LDS, then each
// wave writes kRowsPerWave SITU outputs. Gate row i and up row n_ff+i share that token.
template <typename Policy>
__global__ void gate_situ_fast_kernel(
    const ExpertEntry* __restrict__ entries,
    const typename Policy::Act* __restrict__ xbase,
    float* __restrict__ ff,
    int n_ff,
    int n_embd,
    int n_blocks,
    float beta,
    float linear_beta)
{
    extern __shared__ uint32_t smem_u32[];
    const ExpertEntry e = entries[blockIdx.y];
    const int n_u32 = Policy::smem_u32_count(n_embd);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(
        xbase + static_cast<int64_t>(e.tok) * Policy::act_row_stride(n_embd));
    for (int i = threadIdx.x; i < n_u32; i += blockDim.x)
        smem_u32[i] = x_u32[i];
    __syncthreads();

    const typename Policy::Act* sx = reinterpret_cast<const typename Policy::Act*>(smem_u32);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float gu_scale = e.scales[0];
    #pragma unroll 1
    for (int r = 0; r < kRowsPerWave; ++r) {
        const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + wave * kRowsPerWave + r;
        if (row >= n_ff) continue;
        const float g = Policy::dot_row(e.gate_up, row, n_blocks, sx, lane) * gu_scale;
        const float u = Policy::dot_row(e.gate_up, n_ff + row, n_blocks, sx, lane) * gu_scale;
        if (lane == 0)
            ff[static_cast<int64_t>(blockIdx.y) * n_ff + row] = situ_one(g, u, beta, linear_beta);
    }
}

// Grid (tiles, n_entries). Hidden activation row is in LDS; each wave writes kRowsPerWave outputs.
template <typename Policy>
__global__ void down_fast_kernel(
    const ExpertEntry* __restrict__ entries,
    const typename Policy::Act* __restrict__ ff_act,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    int n_blocks)
{
    extern __shared__ uint32_t smem_u32[];
    const int entry = static_cast<int>(blockIdx.y);
    const ExpertEntry e = entries[entry];
    const int n_u32 = Policy::smem_u32_count(n_ff);
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(
        ff_act + static_cast<int64_t>(entry) * Policy::act_row_stride(n_ff));
    for (int i = threadIdx.x; i < n_u32; i += blockDim.x)
        smem_u32[i] = src_u32[i];
    __syncthreads();

    const typename Policy::Act* sh = reinterpret_cast<const typename Policy::Act*>(smem_u32);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float down_scale = e.scales[1];
    #pragma unroll 1
    for (int r = 0; r < kRowsPerWave; ++r) {
        const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + wave * kRowsPerWave + r;
        if (row >= n_embd) continue;
        const float y = Policy::dot_row(e.down, row, n_blocks, sh, lane) * down_scale;
        if (lane == 0)
            out[static_cast<int64_t>(entry) * n_embd + row] = y;
    }
}

// One block dot for a ggml type. NVFP4 and Q8_0 keep the specialized dots above.
template<int Type>
__device__ double dot_typed_block(const uint8_t* blk, const float* x) {
    if constexpr (Type == kGgmlTypeNVFP4)
        return dot_one_block(reinterpret_cast<const NVFP4Block*>(blk), x);
    else if constexpr (Type == kGgmlTypeQ8_0)
        return dot_q8_block(blk, x);
    else if constexpr (Type == kGgmlTypeIQ1_S)
        return strata::inkling2::lbdev::lb_dot_iq1_s(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeIQ2_XXS)
        return strata::inkling2::lbdev::lb_dot_iq2_xxs(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeIQ2_XS)
        return strata::inkling2::lbdev::lb_dot_iq2_xs(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeIQ2_S)
        return strata::inkling2::lbdev::lb_dot_iq2_s(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeQ2_0)
        return strata::inkling2::lbdev::lb_dot_q2_0(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeMXFP4)
        return strata::inkling2::lbdev::lb_dot_mxfp4(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeIQ3_XXS)
        return strata::inkling2::lbdev::lb_dot_iq3_xxs(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeIQ3_S)
        return strata::inkling2::lbdev::lb_dot_iq3_s(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeIQ4_NL)
        return strata::inkling2::lbdev::lb_dot_iq4_nl(blk, x, nullptr);
    else if constexpr (Type == kGgmlTypeQ3_K)
        return strata::inkling2::lbdev::lb_dot_q3_k(blk, x, nullptr);
    else
        return 0.0;
}

// Lane 0 walks blocks in order and accumulates in double. A float butterfly
// reassociates cancelling IQ3 / IQ4_NL partials enough to miss 1e-3.
template<int Type>
__device__ float dot_typed_row(const uint8_t* row, const float* x, int n_blocks, int lane) {
    constexpr int elems = lowbit_block_elems(Type);
    constexpr int bytes = lowbit_block_bytes(Type);
    double sum = 0.0;
    if (lane == 0) {
        for (int b = 0; b < n_blocks; ++b)
            sum += dot_typed_block<Type>(row + static_cast<int64_t>(b) * bytes, x + b * elems);
    }
    return static_cast<float>(sum);
}

template<int Type>
__global__ void gate_situ_typed_kernel(
    const ExpertEntry* __restrict__ entries,
    const float* __restrict__ xbase,
    float* __restrict__ ff,
    int n_ff,
    int n_embd,
    int n_blocks,
    float beta,
    float linear_beta)
{
    extern __shared__ float smem[];
    const ExpertEntry e = entries[blockIdx.y];
    const float* x = xbase + static_cast<int64_t>(e.tok) * n_embd;
    float* sx = smem;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x)
        sx[i] = x[i];
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float gu_scale = e.scales[0];
    const uint8_t* gu = e.gate_up;
    constexpr int bytes = lowbit_block_bytes(Type);
    const int64_t row_bytes = static_cast<int64_t>(n_blocks) * bytes;
    #pragma unroll 1
    for (int r = 0; r < kRowsPerWave; ++r) {
        const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + wave * kRowsPerWave + r;
        if (row >= n_ff) continue;
        const float g = dot_typed_row<Type>(gu + static_cast<int64_t>(row) * row_bytes, sx, n_blocks, lane) * gu_scale;
        const float u = dot_typed_row<Type>(gu + static_cast<int64_t>(n_ff + row) * row_bytes, sx, n_blocks, lane) * gu_scale;
        if (lane == 0)
            ff[static_cast<int64_t>(blockIdx.y) * n_ff + row] = situ_one(g, u, beta, linear_beta);
    }
}

template<int Type>
__global__ void down_typed_kernel(
    const ExpertEntry* __restrict__ entries,
    const float* __restrict__ ff,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    int n_blocks)
{
    extern __shared__ float smem[];
    const int entry = static_cast<int>(blockIdx.y);
    const ExpertEntry e = entries[entry];
    const float* src = ff + static_cast<int64_t>(entry) * n_ff;
    float* sh = smem;
    for (int i = threadIdx.x; i < n_ff; i += blockDim.x)
        sh[i] = src[i];
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float down_scale = e.scales[1];
    const uint8_t* dn = e.down;
    constexpr int bytes = lowbit_block_bytes(Type);
    const int64_t row_bytes = static_cast<int64_t>(n_blocks) * bytes;
    #pragma unroll 1
    for (int r = 0; r < kRowsPerWave; ++r) {
        const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + wave * kRowsPerWave + r;
        if (row >= n_embd) continue;
        const float y = dot_typed_row<Type>(dn + static_cast<int64_t>(row) * row_bytes, sh, n_blocks, lane) * down_scale;
        if (lane == 0)
            out[static_cast<int64_t>(entry) * n_embd + row] = y;
    }
}

template<int Type>
void launch_gate_typed(const ExpertEntry* entries, const float* x, float* ff,
                       int n_entries, int n_ff, int n_embd, cudaStream_t stream) {
    const int tiles = (n_ff + kRowsPerBlock - 1) / kRowsPerBlock;
    const int n_blocks = n_embd / lowbit_block_elems(Type);
    gate_situ_typed_kernel<Type><<<dim3(tiles, n_entries), kThreads, expert_smem_bytes(n_embd), stream>>>(
        entries, x, ff, n_ff, n_embd, n_blocks, kInkling2ActBeta, kInkling2ActLinearBeta);
}

template<int Type>
void launch_down_typed(const ExpertEntry* entries, const float* ff, float* out,
                       int n_entries, int n_ff, int n_embd, cudaStream_t stream) {
    const int tiles = (n_embd + kRowsPerBlock - 1) / kRowsPerBlock;
    const int n_blocks = n_ff / lowbit_block_elems(Type);
    down_typed_kernel<Type><<<dim3(tiles, n_entries), kThreads, expert_smem_bytes(n_ff), stream>>>(
        entries, ff, out, n_embd, n_ff, n_blocks);
}

bool launch_gate_dispatch(int type, const ExpertEntry* entries, const float* x, float* ff,
                          int n_entries, int n_ff, int n_embd, cudaStream_t stream) {
    switch (type) {
    case kGgmlTypeQ8_0:    launch_gate_typed<kGgmlTypeQ8_0>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeQ3_K:    launch_gate_typed<kGgmlTypeQ3_K>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ2_XXS: launch_gate_typed<kGgmlTypeIQ2_XXS>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ2_XS:  launch_gate_typed<kGgmlTypeIQ2_XS>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ3_XXS: launch_gate_typed<kGgmlTypeIQ3_XXS>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ1_S:   launch_gate_typed<kGgmlTypeIQ1_S>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ4_NL:  launch_gate_typed<kGgmlTypeIQ4_NL>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ3_S:   launch_gate_typed<kGgmlTypeIQ3_S>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ2_S:   launch_gate_typed<kGgmlTypeIQ2_S>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeMXFP4:   launch_gate_typed<kGgmlTypeMXFP4>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeNVFP4:   launch_gate_typed<kGgmlTypeNVFP4>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeQ2_0:    launch_gate_typed<kGgmlTypeQ2_0>(entries, x, ff, n_entries, n_ff, n_embd, stream); return true;
    default: return false;
    }
}

bool launch_down_dispatch(int type, const ExpertEntry* entries, const float* ff, float* out,
                          int n_entries, int n_ff, int n_embd, cudaStream_t stream) {
    switch (type) {
    case kGgmlTypeQ8_0:    launch_down_typed<kGgmlTypeQ8_0>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeQ3_K:    launch_down_typed<kGgmlTypeQ3_K>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ2_XXS: launch_down_typed<kGgmlTypeIQ2_XXS>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ2_XS:  launch_down_typed<kGgmlTypeIQ2_XS>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ3_XXS: launch_down_typed<kGgmlTypeIQ3_XXS>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ1_S:   launch_down_typed<kGgmlTypeIQ1_S>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ4_NL:  launch_down_typed<kGgmlTypeIQ4_NL>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ3_S:   launch_down_typed<kGgmlTypeIQ3_S>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeIQ2_S:   launch_down_typed<kGgmlTypeIQ2_S>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeMXFP4:   launch_down_typed<kGgmlTypeMXFP4>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeNVFP4:   launch_down_typed<kGgmlTypeNVFP4>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    case kGgmlTypeQ2_0:    launch_down_typed<kGgmlTypeQ2_0>(entries, ff, out, n_entries, n_ff, n_embd, stream); return true;
    default: return false;
    }
}

template <typename Policy>
void launch_pair(const ExpertEntry* entries, const typename Policy::Act* x, float* ff,
                 const typename Policy::Act* ff_act, float* out, int n_entries, int n_ff, int n_embd,
                 int gu_blocks, int dn_blocks, cudaStream_t stream) {
    const int gu_tiles = (n_ff + kRowsPerBlock - 1) / kRowsPerBlock;
    const int dn_tiles = (n_embd + kRowsPerBlock - 1) / kRowsPerBlock;
    gate_situ_fast_kernel<Policy><<<dim3(gu_tiles, n_entries), kThreads, Policy::smem_bytes(n_embd), stream>>>(
        entries, x, ff, n_ff, n_embd, gu_blocks, kInkling2ActBeta, kInkling2ActLinearBeta);
    down_fast_kernel<Policy><<<dim3(dn_tiles, n_entries), kThreads, Policy::smem_bytes(n_ff), stream>>>(
        entries, ff_act, out, n_embd, n_ff, dn_blocks);
}

// gu_type/d_type are ggml ids, with 0 already normalized to NVFP4 by the caller.
// When q8_dp4a is active (CUDA, native dot4 HIP, or RDNA1 with STRATA_RDNA1_SDWA_DOT),
// both-NVFP4 and both-Q8_0 quantize activations to Q8_1 and accumulate via __dp4a.
// Otherwise they keep the unquantized FP32 scalar kernels; mixed pairs keep dot_typed_block.
void launch_expert_kernels(const ExpertEntry* entries, const float* x, uint8_t* q8_x, float* ff, uint8_t* q8_ff,
                           float* out, int n_tok, int n_entries, int n_ff, int n_embd, int gu_type, int d_type,
                           bool q8_dp4a, bool x_q8_ready, cudaStream_t stream) {
    if (gu_type == kGgmlTypeQ8_0 && d_type == kGgmlTypeQ8_0) {
        const int gu_blocks = n_embd / kQ8_0BlockElems;
        const int dn_blocks = n_ff / kQ8_0BlockElems;
        if (q8_dp4a) {
            const auto* qx = reinterpret_cast<const Q81Block*>(q8_x);
            const auto* qff = reinterpret_cast<const Q81Block*>(q8_ff);
            if (!x_q8_ready) strata::kernels::quantize_q8_1_rows(x, n_tok, n_embd, q8_x, stream);
            gate_situ_fast_kernel<Q80Q81Policy><<<dim3((n_ff + kRowsPerBlock - 1) / kRowsPerBlock, n_entries),
                                                  kThreads, Q80Q81Policy::smem_bytes(n_embd), stream>>>(
                entries, qx, ff, n_ff, n_embd, gu_blocks, kInkling2ActBeta, kInkling2ActLinearBeta);
            strata::kernels::quantize_q8_1_rows(ff, n_entries, n_ff, q8_ff, stream);
            down_fast_kernel<Q80Q81Policy><<<dim3((n_embd + kRowsPerBlock - 1) / kRowsPerBlock, n_entries),
                                             kThreads, Q80Q81Policy::smem_bytes(n_ff), stream>>>(
                entries, qff, out, n_embd, n_ff, dn_blocks);
        } else {
            launch_pair<Q80F32Policy>(entries, x, ff, ff, out, n_entries, n_ff, n_embd, gu_blocks, dn_blocks, stream);
        }
        return;
    }
    if (gu_type == kGgmlTypeNVFP4 && d_type == kGgmlTypeNVFP4) {
        const int gu_blocks = n_embd / kNVFP4BlockSize;
        const int dn_blocks = n_ff / kNVFP4BlockSize;
        if (q8_dp4a) {
            const auto* qx = reinterpret_cast<const Q81Block*>(q8_x);
            const auto* qff = reinterpret_cast<const Q81Block*>(q8_ff);
            if (!x_q8_ready) strata::kernels::quantize_q8_1_rows(x, n_tok, n_embd, q8_x, stream);
            gate_situ_fast_kernel<Nvfp4Q81Policy><<<dim3((n_ff + kRowsPerBlock - 1) / kRowsPerBlock, n_entries),
                                                    kThreads, Nvfp4Q81Policy::smem_bytes(n_embd), stream>>>(
                entries, qx, ff, n_ff, n_embd, gu_blocks, kInkling2ActBeta, kInkling2ActLinearBeta);
            strata::kernels::quantize_q8_1_rows(ff, n_entries, n_ff, q8_ff, stream);
            down_fast_kernel<Nvfp4Q81Policy><<<dim3((n_embd + kRowsPerBlock - 1) / kRowsPerBlock, n_entries),
                                               kThreads, Nvfp4Q81Policy::smem_bytes(n_ff), stream>>>(
                entries, qff, out, n_embd, n_ff, dn_blocks);
        } else {
            launch_pair<Nvfp4F32Policy>(entries, x, ff, ff, out, n_entries, n_ff, n_embd, gu_blocks, dn_blocks, stream);
        }
        return;
    }
    launch_gate_dispatch(gu_type, entries, x, ff, n_entries, n_ff, n_embd, stream);
    launch_down_dispatch(d_type, entries, ff, out, n_entries, n_ff, n_embd, stream);
}

#else

void launch_expert_kernels(const ExpertEntry*, const float*, uint8_t*, float*, uint8_t*, float*,
                           int, int, int, int, int, int, bool, bool, cudaStream_t) {}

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

int w_device_pci_bus_id(int device, char* bus_id, size_t cap) {
    if (!bus_id || cap == 0) return 1;
    if (cudaDeviceGetPCIBusId(bus_id, (int) cap, device) != cudaSuccess) { cudaGetLastError(); return 1; }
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
        if (d->fill_stream) cudaStreamSynchronize(d->fill_stream);
        if (d->stream) cudaStreamSynchronize(d->stream);
        if (d->arena) cudaFree(d->arena);
        if (d->d_x) cudaFree(d->d_x);
        if (d->d_out) cudaFree(d->d_out);
        if (d->d_sum) cudaFree(d->d_sum);
        if (d->d_router_weights) cudaFree(d->d_router_weights);
        if (d->d_ff) cudaFree(d->d_ff);
        if (d->d_q8_x) cudaFree(d->d_q8_x);
        if (d->d_q8_ff) cudaFree(d->d_q8_ff);
        if (d->d_slot_scales) cudaFree(d->d_slot_scales);
        if (d->d_entries) cudaFree(d->d_entries);
        if (d->d_red_row) cudaFree(d->d_red_row);
        if (d->d_red_w) cudaFree(d->d_red_w);
        if (d->h_x) cudaFreeHost(d->h_x);
        if (d->h_q8_x) cudaFreeHost(d->h_q8_x);
        if (d->h_out) cudaFreeHost(d->h_out);
        if (d->h_reduced) cudaFreeHost(d->h_reduced);
        if (d->h_entries) cudaFreeHost(d->h_entries);
        if (d->h_red_row) cudaFreeHost(d->h_red_row);
        if (d->h_red_w) cudaFreeHost(d->h_red_w);
        if (d->h_fill_scales) cudaFreeHost(d->h_fill_scales);
        for (int32_t i = 0; i < kFillStages; ++i) {
            if (d->h_fill[i]) cudaFreeHost(d->h_fill[i]);
            if (d->fill_ev[i]) cudaEventDestroy(d->fill_ev[i]);
        }
        for (cudaEvent_t& e : d->ev) if (e) cudaEventDestroy(e);
        if (d->stream) cudaStreamDestroy(d->stream);
        if (d->fill_stream) cudaStreamDestroy(d->fill_stream);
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
    if (p->n_embd % strata::inkling2::kNVFP4BlockSize != 0 || p->n_ff % strata::inkling2::kNVFP4BlockSize != 0)
        return fail(err, cap, std::string(kBackend) + " worker: NVFP4 rows must be a multiple of 64");
    if (expert_smem_bytes(p->n_embd) > 48u * 1024u ||
        expert_smem_bytes(p->n_ff) > 48u * 1024u)
        return fail(err, cap, std::string(kBackend) + " worker: expert tile does not fit in shared memory");

    d->device = device;
    d->n_embd = p->n_embd;
    d->n_ff_exp = p->n_ff;
    d->n_expert = strata::inkling2::kInkling2NExpert;
    d->max_entries = p->max_entries;
    d->max_tokens = p->max_tokens;
    {
        cudaDeviceProp prop{};
        if (!check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties", err, cap)) return 1;
#if defined(STRATA_USE_HIP)
        d->q8_dp4a = strata::kernels::gfx_arch_uses_sdwa_or_dot4(prop.gcnArchName);
#else
        d->q8_dp4a = true;
#endif
    }

    DeviceScope scope(device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: cudaSetDevice: " + cudaGetErrorString(scope.status));
    // Set up slot arena
    d->slot_off.resize((size_t) p->n_slots + 1);
    d->slot_bytes.assign(p->slot_bytes, p->slot_bytes + p->n_slots);
    d->filled_bytes.assign(static_cast<size_t>(p->n_slots), 0);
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
        check(cudaHostAlloc((void**) &d->h_q8_x, T * (H / 32) * 36, cudaHostAllocPortable), "input q8_1 staging", err, cap) &&
        check(cudaHostAlloc((void**) &d->h_out, CAP * H * sizeof(float), cudaHostAllocPortable), "result staging", err, cap) &&
        check(cudaHostAlloc((void**) &d->h_reduced, T * H * sizeof(float), cudaHostAllocPortable), "reduced result staging", err, cap) &&
        check(cudaMalloc((void**) &d->d_x, T * H * sizeof(float)), "input", err, cap) &&
        check(cudaMalloc((void**) &d->d_out, CAP * H * sizeof(float)), "result", err, cap) &&
        check(cudaMalloc((void**) &d->d_sum, T * H * sizeof(float)), "reduced result", err, cap) &&
        check(cudaMalloc((void**) &d->d_router_weights, H * d->n_expert * sizeof(float)), "router weights", err, cap) &&
        check(cudaMalloc((void**) &d->d_ff, CAP * FF * sizeof(float)), "hidden rows", err, cap) &&
        check(cudaMalloc((void**) &d->d_q8_x, T * (H / 32) * 36), "input q8_1", err, cap) &&
        (!d->q8_dp4a || check(cudaMalloc((void**) &d->d_q8_ff, CAP * (FF / 32) * 36), "hidden q8_1", err, cap)) &&
        check(cudaMalloc((void**) &d->d_slot_scales, (size_t) p->n_slots * 2 * sizeof(float)), "slot scales", err, cap) &&
        check(cudaMalloc((void**) &d->d_entries, CAP * sizeof(ExpertEntry)), "entry table", err, cap) &&
        check(cudaHostAlloc((void**) &d->h_entries, CAP * sizeof(ExpertEntry), cudaHostAllocPortable), "entry staging", err, cap) &&
        check(cudaHostAlloc((void**) &d->h_red_row, CAP * sizeof(int32_t), cudaHostAllocPortable), "reduce row staging", err, cap) &&
        check(cudaHostAlloc((void**) &d->h_red_w, CAP * sizeof(float), cudaHostAllocPortable), "reduce weight staging", err, cap) &&
        check(cudaMalloc((void**) &d->d_red_row, CAP * sizeof(int32_t)), "reduce row", err, cap) &&
        check(cudaMalloc((void**) &d->d_red_w, CAP * sizeof(float)), "reduce weight", err, cap);

    if (!ok) return 1;

    if (!check(cudaStreamCreateWithFlags(&d->fill_stream, cudaStreamNonBlocking), "fill stream", err, cap) ||
        !check(cudaHostAlloc((void**) &d->h_fill_scales, (size_t) kFillStages * 2 * sizeof(float),
                             cudaHostAllocPortable), "fill scale staging", err, cap))
        return 1;
    const size_t max_slot = (size_t) *std::max_element(d->slot_bytes.begin(), d->slot_bytes.end());
    for (int32_t i = 0; i < kFillStages; ++i) {
        if (!check(cudaHostAlloc((void**) &d->h_fill[i], max_slot, cudaHostAllocPortable), "fill staging", err, cap) ||
            !check(cudaEventCreate(&d->fill_ev[i]), "fill event", err, cap))
            return 1;
    }

    std::vector<float> ones(static_cast<size_t>(p->n_slots) * 2, 1.0f);
    if (!check(cudaMemcpy(d->d_slot_scales, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice),
               "init slot scales", err, cap))
        return 1;

#if defined(STRATA_USE_HIP)
    using strata::inkling2::quant::iq1s_grid;
    using strata::inkling2::quant::iq2s_grid;
    using strata::inkling2::quant::iq2xs_grid;
    using strata::inkling2::quant::iq2xxs_grid;
    using strata::inkling2::quant::iq3s_grid;
    using strata::inkling2::quant::iq3xxs_grid;
    const bool tables =
        check(cudaMemcpyToSymbol(strata_d_iq2xxs_grid, iq2xxs_grid, sizeof(iq2xxs_grid), 0, cudaMemcpyHostToDevice), "iq2xxs grid", err, cap) &&
        check(cudaMemcpyToSymbol(strata_d_iq2xs_grid, iq2xs_grid, sizeof(iq2xs_grid), 0, cudaMemcpyHostToDevice), "iq2xs grid", err, cap) &&
        check(cudaMemcpyToSymbol(strata_d_iq2s_grid, iq2s_grid, sizeof(iq2s_grid), 0, cudaMemcpyHostToDevice), "iq2s grid", err, cap) &&
        check(cudaMemcpyToSymbol(strata_d_iq3xxs_grid, iq3xxs_grid, sizeof(iq3xxs_grid), 0, cudaMemcpyHostToDevice), "iq3xxs grid", err, cap) &&
        check(cudaMemcpyToSymbol(strata_d_iq3s_grid, iq3s_grid, sizeof(iq3s_grid), 0, cudaMemcpyHostToDevice), "iq3s grid", err, cap) &&
        check(cudaMemcpyToSymbol(strata_d_iq1s_grid, iq1s_grid, sizeof(iq1s_grid), 0, cudaMemcpyHostToDevice), "iq1s grid", err, cap);
    if (!tables) return 1;
#endif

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

bool drain_fills(strata_helper_device* d, char* err, size_t cap) {
    return !d->fill_stream || check(cudaStreamSynchronize(d->fill_stream), "fill drain", err, cap);
}

int w_fill_slot(strata_helper_device* d, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(d, slot, bytes) || !blob) return fail(err, cap, std::string(kBackend) + " worker: fill of a bad slot or size");
    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
    if (d->pending && !check(cudaStreamSynchronize(d->stream), "fill wait", err, cap)) return 1;
    // Pinned staging + async H2D: the engine can build the next blob while this one crosses the link.
    const int32_t stage = d->fill_next++ % kFillStages;
    if (!check(cudaEventSynchronize(d->fill_ev[stage]), "fill stage wait", err, cap)) return 1;
    std::memcpy(d->h_fill[stage], blob, (size_t) bytes);
    if (!check(cudaMemcpyAsync(d->arena + d->slot_off[(size_t) slot], d->h_fill[stage], (size_t) bytes,
                               cudaMemcpyHostToDevice, d->fill_stream), "fill", err, cap))
        return 1;
    // Companion scales sit after the weight bytes. Upload them once; launches read the device copy.
    // Match the blob size exactly. A Q8_0 expert is larger than NVFP4, and a >= test would
    // treat Q8_0 weight bytes at the NVFP4 boundary as the F32 scale pair.
    float* scales = d->h_fill_scales + (size_t) stage * 2;
    scales[0] = scales[1] = 1.0f;
    constexpr size_t kScaleBytes = 2 * sizeof(float);
    const size_t nv_bytes = strata::inkling2::nvfp4_expert_blob_bytes(d->n_embd, d->n_ff_exp);
    const size_t q8_bytes = strata::inkling2::q8_0_expert_blob_bytes(d->n_embd, d->n_ff_exp);
    if (static_cast<size_t>(bytes) == nv_bytes + kScaleBytes)
        std::memcpy(scales, d->h_fill[stage] + nv_bytes, kScaleBytes);
    else if (static_cast<size_t>(bytes) == q8_bytes + kScaleBytes)
        std::memcpy(scales, d->h_fill[stage] + q8_bytes, kScaleBytes);
    if (!check(cudaMemcpyAsync(d->d_slot_scales + static_cast<size_t>(slot) * 2, scales, kScaleBytes,
                               cudaMemcpyHostToDevice, d->fill_stream), "slot scales", err, cap) ||
        !check(cudaEventRecord(d->fill_ev[stage], d->fill_stream), "fill event", err, cap))
        return 1;
    d->filled_bytes[static_cast<size_t>(slot)] = bytes;
    return 0;
}

int w_read_slot(strata_helper_device* d, int32_t slot, uint8_t* dst, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(d, slot, bytes) || !dst) return fail(err, cap, std::string(kBackend) + " worker: read of a bad slot or size");
    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
    if (d->pending && !check(cudaStreamSynchronize(d->stream), "read wait", err, cap)) return 1;
    if (!drain_fills(d, err, cap)) return 1;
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

int launch_impl(strata_helper_device* d, const strata_helper_launch* L, const float* weights,
                const int32_t* orig_row, int32_t k, bool reduced, char* err, size_t cap) {
    if (!d || !L || (!L->x && !L->q8_x) || L->n_tok <= 0 || L->n_tok > d->max_tokens || L->n_entries < 0 || L->n_entries > d->max_entries)
        return fail(err, cap, std::string(kBackend) + " worker: a launch outside the opened bounds");
    if (reduced && (k <= 0 || !weights || (L->n_entries > 0 && !orig_row)))
        return fail(err, cap, std::string(kBackend) + " worker: bad begin_reduced arguments");
    const int64_t nk = reduced ? (int64_t) L->n_tok * k : 0;
    if (nk > d->max_entries)
        return fail(err, cap, std::string(kBackend) + " worker: a reduced launch wider than the opened entries");

    d->n_entries = L->n_entries;
    d->pending = false;
    d->reduced = reduced;

    if (L->n_entries == 0) {
        if (reduced) std::memset(d->h_reduced, 0, (size_t) L->n_tok * (size_t) d->n_embd * sizeof(float));
        d->pending = true;
        return 0;
    }

    if ((!L->x && !L->q8_x) || !L->slot || !L->start || !L->tok || L->n_groups <= 0)
        return fail(err, cap, std::string(kBackend) + " worker: a launch with entries but no group tables");
    if (L->start[0] != 0 || L->start[L->n_groups] != L->n_entries)
        return fail(err, cap, std::string(kBackend) + " worker: group ranges do not cover the entries");

    const size_t H = (size_t) d->n_embd;
    const size_t q8_row = strata::kernels::q8_1_row_bytes(d->n_embd);
    const bool q8_upload = L->q8_x != nullptr;
    if (q8_upload && (q8_row == 0 || L->q8_x_bytes != (int64_t) L->n_tok * (int64_t) q8_row))
        return fail(err, cap, std::string(kBackend) + " worker: bad Q8_1 activation upload");
    const auto t_stage = std::chrono::steady_clock::now();

    if (q8_upload) std::memcpy(d->h_q8_x, L->q8_x, (size_t) L->q8_x_bytes);
    else std::memcpy(d->h_x, L->x, (size_t) L->n_tok * H * sizeof(float));

    // gu_type/d_type 0 is the untagged NVFP4 path (older callers). Anything else is a ggml type id.
    const int gu_type = (L->gu_type == 0) ? strata::inkling2::kGgmlTypeNVFP4 : L->gu_type;
    const int d_type = (L->d_type == 0) ? strata::inkling2::kGgmlTypeNVFP4 : L->d_type;
    if (!strata::inkling2::lowbit_type_supported(gu_type) || !strata::inkling2::lowbit_type_supported(d_type))
        return fail(err, cap, std::string(kBackend) + " worker: unsupported expert ggml types gu=" +
                    std::to_string(L->gu_type) + " d=" + std::to_string(L->d_type));

    // One descriptor per entry. Every token of a group shares that slot's weights and device scales.
    const size_t gu_row = strata::inkling2::ggml_type_row_bytes(gu_type, d->n_embd);
    const size_t dn_row = strata::inkling2::ggml_type_row_bytes(d_type, d->n_ff_exp);
    if (gu_row == 0 || dn_row == 0)
        return fail(err, cap, std::string(kBackend) + " worker: ggml type block does not divide the row gu=" +
                    strata::inkling2::ggml_expert_type_name(gu_type) + " d=" +
                    strata::inkling2::ggml_expert_type_name(d_type));
    const size_t gu_bytes = static_cast<size_t>(2 * d->n_ff_exp) * gu_row;
    const size_t weight_bytes = gu_bytes + static_cast<size_t>(d->n_embd) * dn_row;
    const bool pure_q8 = gu_type == strata::inkling2::kGgmlTypeQ8_0 && d_type == strata::inkling2::kGgmlTypeQ8_0;
    const bool pure_nv = gu_type == strata::inkling2::kGgmlTypeNVFP4 && d_type == strata::inkling2::kGgmlTypeNVFP4;
    int32_t prev = 0;
    for (int32_t g = 0; g < L->n_groups; ++g) {
        if (L->start[g] != prev)
            return fail(err, cap, std::string(kBackend) + " worker: group ranges overlap or leave a gap");
        const int32_t slot = L->slot[g];
        if (slot < 0 || static_cast<size_t>(slot) >= d->slot_bytes.size())
            return fail(err, cap, std::string(kBackend) + " worker: a launch names a slot that does not exist");
        if (static_cast<size_t>(d->slot_bytes[static_cast<size_t>(slot)]) < weight_bytes)
            return fail(err, cap, std::string(kBackend) + " worker: slot " + std::to_string(slot) +
                        " is smaller than the " + strata::inkling2::ggml_expert_type_name(gu_type) + "/" +
                        strata::inkling2::ggml_expert_type_name(d_type) + " expert");
        const uint8_t* slot_ptr = d->arena + d->slot_off[static_cast<size_t>(slot)];
        const uint8_t* gate_up = slot_ptr;
        const uint8_t* down = slot_ptr + gu_bytes;
        const float* scales = d->d_slot_scales + static_cast<size_t>(slot) * 2;
        for (int32_t i = L->start[g]; i < L->start[g + 1]; ++i) {
            const int32_t tok = L->tok[i];
            if (tok < 0 || tok >= L->n_tok)
                return fail(err, cap, std::string(kBackend) + " worker: an entry names a token outside the launch");
            ExpertEntry& e = d->h_entries[i];
            e.gate_up = gate_up;
            e.down = down;
            e.scales = scales;
            e.tok = tok;
            e.pad = 0;
        }
        prev = L->start[g + 1];
    }

    // Reduce metadata: packed row i answers routed entry orig_row[i]; the rest stay -1 (primary/CPU rows).
    if (reduced) {
        std::fill(d->h_red_row, d->h_red_row + nk, -1);
        for (int32_t i = 0; i < L->n_entries; ++i) {
            const int32_t r = orig_row[i];
            if (r < 0 || r >= nk)
                return fail(err, cap, std::string(kBackend) + " worker: orig_row index out of range");
            d->h_red_row[r] = i;
        }
        std::memcpy(d->h_red_w, weights, (size_t) nk * sizeof(float));
    }

    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
    if (!drain_fills(d, err, cap)) return 1;

    if (d->timing) {
        d->stage_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_stage).count();
        d->timed_tok = (int32_t) L->n_tok;
        cudaEventRecord(d->ev[0], d->stream);
    }

    const cudaError_t x_copy = q8_upload
        ? cudaMemcpyAsync(d->d_q8_x, d->h_q8_x, (size_t) L->q8_x_bytes, cudaMemcpyHostToDevice, d->stream)
        : cudaMemcpyAsync(d->d_x, d->h_x, (size_t) L->n_tok * H * sizeof(float), cudaMemcpyHostToDevice, d->stream);
    if (!check(x_copy, "copy input", err, cap) ||
        !check(cudaMemcpyAsync(d->d_entries, d->h_entries, (size_t) L->n_entries * sizeof(ExpertEntry), cudaMemcpyHostToDevice, d->stream), "copy entries", err, cap))
        return 1;
    if (reduced &&
        (!check(cudaMemcpyAsync(d->d_red_row, d->h_red_row, (size_t) nk * sizeof(int32_t), cudaMemcpyHostToDevice, d->stream), "copy reduce rows", err, cap) ||
         !check(cudaMemcpyAsync(d->d_red_w, d->h_red_w, (size_t) nk * sizeof(float), cudaMemcpyHostToDevice, d->stream), "copy reduce weights", err, cap)))
        return 1;

    if (d->timing) cudaEventRecord(d->ev[1], d->stream);

#if !defined(STRATA_USE_HIP)
    return fail(err, cap, std::string(kBackend) + " worker: expert kernels were not built");
#else
    if (q8_upload && !d->q8_dp4a) {
        const int64_t n = (int64_t) L->n_tok * H;
        dequant_q8_1_rows_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, d->stream>>>(
            reinterpret_cast<const Q81Block*>(d->d_q8_x), d->d_x, n);
        if (!check(cudaGetLastError(), "dequant q8_1 input", err, cap)) return 1;
    }
    // Mixed-type experts carry the two F32 companion scales in the arena tail. NVFP4 and Q8_0
    // already uploaded theirs in fill_slot. Copy here, on the launch stream, before the kernels.
    if (!pure_q8 && !pure_nv) {
        int32_t prev_slot = -1;
        for (int32_t g = 0; g < L->n_groups; ++g) {
            const int32_t slot = L->slot[g];
            if (slot == prev_slot) continue;
            prev_slot = slot;
            if (d->filled_bytes[static_cast<size_t>(slot)] != static_cast<int64_t>(weight_bytes) + static_cast<int64_t>(2 * sizeof(float)))
                continue;
            if (!check(cudaMemcpyAsync(d->d_slot_scales + static_cast<size_t>(slot) * 2,
                                       d->arena + d->slot_off[static_cast<size_t>(slot)] + weight_bytes,
                                       2 * sizeof(float), cudaMemcpyDeviceToDevice, d->stream),
                       "typed slot scales", err, cap))
                return 1;
        }
    }

    // Two quantize+compute passes for Q8_1+dp4a: gate+SITU for every entry, then down for every entry.
    launch_expert_kernels(d->d_entries, d->d_x, d->d_q8_x, d->d_ff, d->d_q8_ff, d->d_out, L->n_tok,
                          L->n_entries, static_cast<int>(d->n_ff_exp), static_cast<int>(d->n_embd), gu_type, d_type,
                          d->q8_dp4a, q8_upload && d->q8_dp4a, d->stream);
    if (!check(cudaGetLastError(), "expert kernels", err, cap)) return 1;
#endif

    if (d->timing) cudaEventRecord(d->ev[2], d->stream);
    if (reduced) {
        reduce_experts_kernel<<<dim3((unsigned) ((H + 255) / 256), (unsigned) L->n_tok), 256, 0, d->stream>>>(
            d->d_out, d->d_red_row, d->d_red_w, (int32_t) L->n_tok, k, (int64_t) H, d->d_sum);
        if (!check(cudaGetLastError(), "reduce kernel", err, cap)) return 1;
        if (!check(cudaMemcpyAsync(d->h_reduced, d->d_sum, (size_t) L->n_tok * H * sizeof(float), cudaMemcpyDeviceToHost, d->stream),
                   "copy reduced results", err, cap))
            return 1;
    } else {
        if (!check(cudaMemcpyAsync(d->h_out, d->d_out, (size_t) L->n_entries * H * sizeof(float), cudaMemcpyDeviceToHost, d->stream), "copy to host", err, cap))
            return 1;
    }
    if (d->timing) cudaEventRecord(d->ev[3], d->stream);
    d->pending = true;
    return 0;
}

int w_begin(strata_helper_device* d, const strata_helper_launch* L, char* err, size_t cap) {
    return launch_impl(d, L, nullptr, nullptr, 0, false, err, cap);
}

int w_begin_reduced(strata_helper_device* d, const strata_helper_launch* L, const float* weights,
                    const int32_t* orig_row, int32_t k, char* err, size_t cap) {
    return launch_impl(d, L, weights, orig_row, k, true, err, cap);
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

    *rows = d->reduced ? d->h_reduced : d->h_out;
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
    STRATA_HELPER_CAP_REDUCE | STRATA_HELPER_CAP_Q8_1_X | STRATA_HELPER_CAP_USED_PREFIX |
    STRATA_HELPER_CAP_ASYNC_FILL,
    w_begin_reduced,
    0,
    nullptr,
    nullptr,
    nullptr,
    w_device_pci_bus_id,
};

} // anonymous namespace

extern "C"
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const strata_helper_api* strata_helper_api_v1(void) { return &kApi; }
