// src/prefill/inkling_experts.cu - CUDA0 grouped NVFP4 / Q8_0 MoE kernels with SITU activation.
// FP32 dots: Ada's FP64 throughput made this cache slower than the V620 helper roundtrip.
#include "inkling_experts.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strata::core {
namespace {

constexpr uint32_t kTypeQ8_0 = 8;
constexpr uint32_t kTypeNVFP4 = 40;
constexpr int kWarpsPerBlock = 4;

__device__ __constant__ float kE2M1[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask, 32);
    return v;
}

__device__ __forceinline__ float ue4m3_f(uint8_t x) {
    if (x == 0 || x == 0x7Fu) return 0.0f;
    const int exp = (int) ((x >> 3) & 0xFu);
    const int man = (int) (x & 0x7u);
    float raw;
    if (exp == 0) {
        raw = (float) man * (1.0f / 512.0f);
    } else {
        const int e = exp - 7;
        const float pow2 = (e >= 0) ? (float) (1 << e) : (1.0f / (float) (1 << -e));
        raw = (1.0f + (float) man * 0.125f) * pow2;
    }
    return raw * 0.5f;
}

__device__ __forceinline__ float situ_f(float g, float u, float beta, float linear_beta) {
    const float sig = g >= 88.0f ? 1.0f : (g <= -88.0f ? 0.0f : 1.0f / (1.0f + expf(-g)));
    return (beta * tanhf(g / beta) * sig) * (linear_beta * tanhf(u / linear_beta));
}

template <int MAX_CNT>
__device__ __forceinline__ void dot_nvfp4_blocks(const uint8_t* __restrict__ row_ptr, int n_blocks, int lane,
                                                 const float* const* __restrict__ x_ptrs, int cnt,
                                                 float* __restrict__ acc) {
    for (int b = lane; b < n_blocks; b += 32) {
        const uint32_t* blk32 = reinterpret_cast<const uint32_t*>(row_ptr + (size_t) b * 36u);
        const uint32_t d_packed = blk32[0];
        const int base = b * 64;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3_f((uint8_t) ((d_packed >> (s * 8)) & 0xFFu));
            const uint32_t q0 = blk32[1 + s * 2];
            const uint32_t q1 = blk32[2 + s * 2];
            float w[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = (q0 >> (j * 8)) & 0xFFu;
                const uint32_t b1 = (q1 >> (j * 8)) & 0xFFu;
                w[j] = kE2M1[b0 & 0xFu] * d;
                w[j + 4] = kE2M1[b1 & 0xFu] * d;
                w[j + 8] = kE2M1[(b0 >> 4) & 0xFu] * d;
                w[j + 12] = kE2M1[(b1 >> 4) & 0xFu] * d;
            }
            const int off = base + s * 16;
#pragma unroll
            for (int i = 0; i < MAX_CNT; ++i) {
                if (i >= cnt) break;
                const float4* x4 = reinterpret_cast<const float4*>(x_ptrs[i] + off);
                const float4 a = x4[0], b4 = x4[1], c = x4[2], d4 = x4[3];
                acc[i] += a.x * w[0] + a.y * w[1] + a.z * w[2] + a.w * w[3];
                acc[i] += b4.x * w[4] + b4.y * w[5] + b4.z * w[6] + b4.w * w[7];
                acc[i] += c.x * w[8] + c.y * w[9] + c.z * w[10] + c.w * w[11];
                acc[i] += d4.x * w[12] + d4.y * w[13] + d4.z * w[14] + d4.w * w[15];
            }
        }
    }
}

template <int MAX_CNT>
__device__ __forceinline__ void dot_q8_0_blocks(const uint8_t* __restrict__ row_ptr, int n_blocks, int lane,
                                                const float* const* __restrict__ x_ptrs, int cnt,
                                                float* __restrict__ acc) {
    for (int b = lane; b < n_blocks; b += 32) {
        const uint8_t* blk = row_ptr + (size_t) b * 34u;
        const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const int base = b * 32;
        float w[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = (float) qs[j] * d;
#pragma unroll
        for (int i = 0; i < MAX_CNT; ++i) {
            if (i >= cnt) break;
            const float4* x4 = reinterpret_cast<const float4*>(x_ptrs[i] + base);
            float sum = 0.0f;
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
                const float4 xv = x4[k4];
                sum += xv.x * w[k4 * 4 + 0] + xv.y * w[k4 * 4 + 1] + xv.z * w[k4 * 4 + 2] +
                       xv.w * w[k4 * 4 + 3];
            }
            acc[i] += sum;
        }
    }
}

template <uint32_t TYPE, int MAX_CNT>
__global__ void inkling_primary_gate_up_situ_kernel(InklingPrimaryBatch batch, const float* __restrict__ d_x,
                                                    float* __restrict__ d_hidden) {
    const int g = (int) blockIdx.y;
    const int r = (int) blockIdx.x * kWarpsPerBlock + (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    if (g >= batch.n_groups || r >= batch.n_ff) return;

    const int e0 = batch.start[g];
    const int e1 = batch.start[g + 1];
    const int cnt = e1 - e0;
    if (cnt <= 0) return;

    const int n_embd = batch.n_embd;
    const int n_ff = batch.n_ff;
    constexpr int kBlockElems = (TYPE == kTypeNVFP4) ? 64 : 32;
    constexpr size_t kBlockBytes = (TYPE == kTypeNVFP4) ? 36u : 34u;
    const int n_blocks = n_embd / kBlockElems;
    const size_t gu_row_bytes = (size_t) n_blocks * kBlockBytes;

    const uint8_t* blob = batch.blob_ptrs[g];
    const uint8_t* gate_row = blob + (size_t) r * gu_row_bytes;
    const uint8_t* up_row = blob + (size_t) (n_ff + r) * gu_row_bytes;

    const size_t dn_row_bytes = (size_t) (n_ff / ((batch.d_type == kTypeNVFP4) ? 64 : 32)) *
                                ((batch.d_type == kTypeNVFP4) ? 36u : 34u);
    const size_t gu_bytes = (size_t) (2 * n_ff) * gu_row_bytes;
    const size_t dn_bytes = (size_t) n_embd * dn_row_bytes;
    const float gu_scale = *reinterpret_cast<const float*>(blob + gu_bytes + dn_bytes);

    const float* x_ptrs[MAX_CNT];
#pragma unroll
    for (int i = 0; i < MAX_CNT; ++i) {
        x_ptrs[i] = (i < cnt) ? (d_x + (size_t) batch.tok[e0 + i] * (size_t) n_embd) : d_x;
    }

    float acc_g[MAX_CNT];
    float acc_u[MAX_CNT];
#pragma unroll
    for (int i = 0; i < MAX_CNT; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    if constexpr (TYPE == kTypeNVFP4) {
        dot_nvfp4_blocks<MAX_CNT>(gate_row, n_blocks, lane, x_ptrs, cnt, acc_g);
        dot_nvfp4_blocks<MAX_CNT>(up_row, n_blocks, lane, x_ptrs, cnt, acc_u);
    } else {
        dot_q8_0_blocks<MAX_CNT>(gate_row, n_blocks, lane, x_ptrs, cnt, acc_g);
        dot_q8_0_blocks<MAX_CNT>(up_row, n_blocks, lane, x_ptrs, cnt, acc_u);
    }

#pragma unroll
    for (int i = 0; i < MAX_CNT; ++i) {
        if (i >= cnt) break;
        const float sg = warp_sum(acc_g[i]) * gu_scale;
        const float su = warp_sum(acc_u[i]) * gu_scale;
        if (lane == 0) {
            d_hidden[(size_t) (e0 + i) * (size_t) n_ff + (size_t) r] =
                situ_f(sg, su, batch.situ_beta, batch.situ_linear_beta);
        }
    }
}

template <uint32_t TYPE, int MAX_CNT>
__global__ void inkling_primary_down_kernel(InklingPrimaryBatch batch, const float* __restrict__ d_hidden,
                                            float* __restrict__ d_out_rows) {
    const int g = (int) blockIdx.y;
    const int o = (int) blockIdx.x * kWarpsPerBlock + (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    if (g >= batch.n_groups || o >= batch.n_embd) return;

    const int e0 = batch.start[g];
    const int e1 = batch.start[g + 1];
    const int cnt = e1 - e0;
    if (cnt <= 0) return;

    const int n_embd = batch.n_embd;
    const int n_ff = batch.n_ff;
    constexpr int kBlockElems = (TYPE == kTypeNVFP4) ? 64 : 32;
    constexpr size_t kBlockBytes = (TYPE == kTypeNVFP4) ? 36u : 34u;
    const int n_blocks = n_ff / kBlockElems;
    const size_t dn_row_bytes = (size_t) n_blocks * kBlockBytes;

    const size_t gu_row_bytes = (size_t) (n_embd / ((batch.gu_type == kTypeNVFP4) ? 64 : 32)) *
                                ((batch.gu_type == kTypeNVFP4) ? 36u : 34u);
    const size_t gu_bytes = (size_t) (2 * n_ff) * gu_row_bytes;
    const size_t dn_bytes = (size_t) n_embd * dn_row_bytes;

    const uint8_t* blob = batch.blob_ptrs[g];
    const uint8_t* dn_row = blob + gu_bytes + (size_t) o * dn_row_bytes;
    const float dn_scale = *reinterpret_cast<const float*>(blob + gu_bytes + dn_bytes + sizeof(float));

    const float* h_ptrs[MAX_CNT];
#pragma unroll
    for (int i = 0; i < MAX_CNT; ++i) {
        h_ptrs[i] = (i < cnt) ? (d_hidden + (size_t) (e0 + i) * (size_t) n_ff) : d_hidden;
    }

    float acc[MAX_CNT];
#pragma unroll
    for (int i = 0; i < MAX_CNT; ++i) acc[i] = 0.0f;

    if constexpr (TYPE == kTypeNVFP4) {
        dot_nvfp4_blocks<MAX_CNT>(dn_row, n_blocks, lane, h_ptrs, cnt, acc);
    } else {
        dot_q8_0_blocks<MAX_CNT>(dn_row, n_blocks, lane, h_ptrs, cnt, acc);
    }

#pragma unroll
    for (int i = 0; i < MAX_CNT; ++i) {
        if (i >= cnt) break;
        const float val = warp_sum(acc[i]) * dn_scale;
        if (lane == 0) {
            d_out_rows[(size_t) batch.out_slot[e0 + i] * (size_t) n_embd + (size_t) o] = val;
        }
    }
}

__global__ void inkling_primary_reduce_kernel(InklingPrimaryBatch batch, const float* __restrict__ d_out_rows,
                                              const float* __restrict__ d_extra_add, float* __restrict__ d_moe_out) {
    const int t = (int) blockIdx.y;
    const int c = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (t >= batch.n_tokens || c >= batch.n_embd) return;

    float sum = d_extra_add != nullptr ? d_extra_add[(size_t) t * (size_t) batch.n_embd + (size_t) c] : 0.0f;
    const int base_idx = t * batch.k;
    for (int r = 0; r < batch.k; ++r) {
        const int idx = base_idx + r;
        if (batch.entry_mask[idx] != 0) {
            sum += batch.weights[idx] * d_out_rows[(size_t) idx * (size_t) batch.n_embd + (size_t) c];
        }
    }
    d_moe_out[(size_t) t * (size_t) batch.n_embd + (size_t) c] = sum;
}

bool check_cuda(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("inkling_experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

bool inkling_primary_types_supported(uint32_t gu_type, uint32_t d_type, int64_t n_embd, int64_t n_ff) {
    auto ok_type = [](uint32_t t, int64_t cols) -> bool {
        if (t == kTypeNVFP4) return cols > 0 && (cols % 64) == 0;
        if (t == kTypeQ8_0) return cols > 0 && (cols % 32) == 0;
        return false;
    };
    return ok_type(gu_type, n_embd) && ok_type(d_type, n_ff);
}

bool launch_inkling_primary_experts(const InklingPrimaryBatch& batch, const float* d_x, float* d_hidden,
                                    float* d_out_rows, const float* d_extra_add, float* d_moe_out, void* stream_ptr,
                                    std::string& err, InklingPrimaryPhase phase) {
    if (batch.n_tokens <= 0 || batch.n_tokens > kInklingPrimaryMaxBatch || batch.n_groups <= 0 ||
        batch.n_entries <= 0 || batch.n_entries > kInklingPrimaryMaxEntries || batch.k <= 0 ||
        batch.n_tokens * batch.k > kInklingPrimaryMaxEntries) {
        err = "inkling_experts: batch bounds exceeded";
        return false;
    }
    if (!inkling_primary_types_supported(batch.gu_type, batch.d_type, batch.n_embd, batch.n_ff)) {
        err = "inkling_experts: unsupported primary expert weight format";
        return false;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const dim3 block(32, kWarpsPerBlock);
    const dim3 grid_gu((unsigned) ((batch.n_ff + kWarpsPerBlock - 1) / kWarpsPerBlock), (unsigned) batch.n_groups);
    const dim3 grid_dn((unsigned) ((batch.n_embd + kWarpsPerBlock - 1) / kWarpsPerBlock), (unsigned) batch.n_groups);

    if (phase != InklingPrimaryPhase::Reduce && batch.n_tokens == 1) {
        if (batch.gu_type == kTypeNVFP4) {
            inkling_primary_gate_up_situ_kernel<kTypeNVFP4, 1><<<grid_gu, block, 0, stream>>>(batch, d_x, d_hidden);
        } else {
            inkling_primary_gate_up_situ_kernel<kTypeQ8_0, 1><<<grid_gu, block, 0, stream>>>(batch, d_x, d_hidden);
        }
        if (!check_cuda(cudaGetLastError(), "gate_up_situ(1)", err)) return false;

        if (batch.d_type == kTypeNVFP4) {
            inkling_primary_down_kernel<kTypeNVFP4, 1><<<grid_dn, block, 0, stream>>>(batch, d_hidden, d_out_rows);
        } else {
            inkling_primary_down_kernel<kTypeQ8_0, 1><<<grid_dn, block, 0, stream>>>(batch, d_hidden, d_out_rows);
        }
        if (!check_cuda(cudaGetLastError(), "down(1)", err)) return false;
    } else if (phase != InklingPrimaryPhase::Reduce) {
        if (batch.gu_type == kTypeNVFP4) {
            inkling_primary_gate_up_situ_kernel<kTypeNVFP4, kInklingPrimaryMaxBatch>
                <<<grid_gu, block, 0, stream>>>(batch, d_x, d_hidden);
        } else {
            inkling_primary_gate_up_situ_kernel<kTypeQ8_0, kInklingPrimaryMaxBatch>
                <<<grid_gu, block, 0, stream>>>(batch, d_x, d_hidden);
        }
        if (!check_cuda(cudaGetLastError(), "gate_up_situ(N)", err)) return false;

        if (batch.d_type == kTypeNVFP4) {
            inkling_primary_down_kernel<kTypeNVFP4, kInklingPrimaryMaxBatch>
                <<<grid_dn, block, 0, stream>>>(batch, d_hidden, d_out_rows);
        } else {
            inkling_primary_down_kernel<kTypeQ8_0, kInklingPrimaryMaxBatch>
                <<<grid_dn, block, 0, stream>>>(batch, d_hidden, d_out_rows);
        }
        if (!check_cuda(cudaGetLastError(), "down(N)", err)) return false;
    }

    if (phase != InklingPrimaryPhase::Project) {
        const dim3 grid_red((unsigned) ((batch.n_embd + 255) / 256), (unsigned) batch.n_tokens);
        inkling_primary_reduce_kernel<<<grid_red, 256, 0, stream>>>(batch, d_out_rows, d_extra_add, d_moe_out);
        if (!check_cuda(cudaGetLastError(), "reduce", err)) return false;
    }

    return true;
}

}  // namespace strata::core
