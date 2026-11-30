// src/kernels/cuda/inkling_attn.cu - Inkling 2 Mini (`inkling2_loop`) CUDA attention & KV ops.
#include "strata/kernels/inkling_attn.hpp"
#include "strata/kernels/inkling_ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kHeadDim = 128;
constexpr int kMaxGroup = 8;
constexpr int kMaxRel = 16;
constexpr int kChunkKV = 128;
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kKvQ8Group = 64;

void check_cuda(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", op, cudaGetErrorString(err));
        std::exit(1);
    }
}

void sync_if_needed(void* stream, const char* op) {
    check_cuda(cudaGetLastError(), op);
    if (stream == nullptr) check_cuda(cudaDeviceSynchronize(), op);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask, 32));
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    if (x >= 88.0f) return 1.0f;
    if (x <= -88.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

// ---- V head RMSNorm (no weights) --------------------------------------------

__global__ void rms_norm_v_kernel(float* __restrict__ v, int head_dim, float eps) {
    const int vec = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    float* row = v + (size_t) vec * (size_t) head_dim;
    float sq = 0.0f;
    for (int c = lane; c < head_dim; c += 32) {
        const float x = row[c];
        sq += x * x;
    }
    const float inv = rsqrtf(warp_sum(sq) / (float) head_dim + eps);
    for (int c = lane; c < head_dim; c += 32) row[c] *= inv;
}

// ---- KV store (FP16 and kv_q8 INT8) -----------------------------------------

__global__ void kv_store_f16_kernel(uint16_t* __restrict__ k_f16, uint16_t* __restrict__ v_f16,
                                    const int64_t* __restrict__ pos_dev, const float* __restrict__ k,
                                    const float* __restrict__ v, int n_head_kv, int head_dim,
                                    int64_t kv_cap, bool is_swa) {
    const int kvh = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (d >= head_dim) return;

    const int64_t p = pos_dev[t];
    if (p < 0) return;
    const int64_t slot = is_swa ? (p % kv_cap) : p;
    if (slot < 0 || slot >= kv_cap) return;

    const size_t src = ((size_t) t * (size_t) n_head_kv + (size_t) kvh) * (size_t) head_dim + (size_t) d;
    const size_t dst = ((size_t) slot * (size_t) n_head_kv + (size_t) kvh) * (size_t) head_dim + (size_t) d;
    k_f16[dst] = __half_as_ushort(__float2half_rn(k[src]));
    v_f16[dst] = __half_as_ushort(__float2half_rn(v[src]));
}

__global__ void kv_store_q8_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                   uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                   const int64_t* __restrict__ pos_dev, const float* __restrict__ k,
                                   const float* __restrict__ v, int n_head_kv, int head_dim, int n_groups,
                                   int64_t kv_cap, bool is_swa) {
    const int kg = (int) blockIdx.x;
    const int kvh = kg / n_groups;
    const int grp = kg % n_groups;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;   // 0..63 (KV_Q8_GROUP == 64)

    const int64_t p = pos_dev[t];
    if (p < 0) return;
    const int64_t slot = is_swa ? (p % kv_cap) : p;
    if (slot < 0 || slot >= kv_cap) return;

    const int d = grp * kKvQ8Group + tid;
    const size_t src_row = (size_t) t * (size_t) n_head_kv + (size_t) kvh;
    const size_t dst_row = (size_t) slot * (size_t) n_head_kv + (size_t) kvh;

    const float kv = k[src_row * (size_t) head_dim + (size_t) d];
    const float vv = v[src_row * (size_t) head_dim + (size_t) d];

    __shared__ float s_mk[2];
    __shared__ float s_mv[2];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float wmk = warp_max(fabsf(kv));
    const float wmv = warp_max(fabsf(vv));
    if (lane == 0) {
        s_mk[warp] = wmk;
        s_mv[warp] = wmv;
    }
    __syncthreads();

    const float amax_k = fmaxf(s_mk[0], s_mk[1]);
    const float amax_v = fmaxf(s_mv[0], s_mv[1]);
    const __half hsk = __float2half_rn(amax_k / 127.0f);
    const __half hsv = __float2half_rn(amax_v / 127.0f);
    const float fsk = __half2float(hsk);
    const float fsv = __half2float(hsv);
    const float inv_k = fsk > 0.0f ? (1.0f / fsk) : 0.0f;
    const float inv_v = fsv > 0.0f ? (1.0f / fsv) : 0.0f;

    int qk = (int) rintf(kv * inv_k);
    int qv = (int) rintf(vv * inv_v);
    qk = max(-127, min(127, qk));
    qv = max(-127, min(127, qv));

    k_q[dst_row * (size_t) head_dim + (size_t) d] = (int8_t) qk;
    v_q[dst_row * (size_t) head_dim + (size_t) d] = (int8_t) qv;
    if (tid == 0) {
        k_scale[dst_row * (size_t) n_groups + (size_t) grp] = __half_as_ushort(hsk);
        v_scale[dst_row * (size_t) n_groups + (size_t) grp] = __half_as_ushort(hsv);
    }
}

// ---- Split-K Relative-Bias + Sink Attention ---------------------------------

struct F16KvReader {
    const uint16_t* k_f16;
    const uint16_t* v_f16;

    __device__ __forceinline__ void load_k4(size_t row, int d0, float* out) const {
        const uint2 raw = *reinterpret_cast<const uint2*>(k_f16 + row * (size_t) kHeadDim + (size_t) d0);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        out[0] = a.x;
        out[1] = a.y;
        out[2] = b.x;
        out[3] = b.y;
    }

    __device__ __forceinline__ float load_v1(size_t row, int d) const {
        return __half2float(__ushort_as_half(v_f16[row * (size_t) kHeadDim + (size_t) d]));
    }
};

struct Q8KvReader {
    const int8_t* k_q;
    const int8_t* v_q;
    const uint16_t* k_scale;
    const uint16_t* v_scale;

    __device__ __forceinline__ void load_k4(size_t row, int d0, float* out) const {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(k_q + row * (size_t) kHeadDim + (size_t) d0);
        const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
        const float sc = __half2float(__ushort_as_half(k_scale[row * 2 + (d0 / kKvQ8Group)]));
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = (float) c[i] * sc;
    }

    __device__ __forceinline__ float load_v1(size_t row, int d) const {
        const float sc = __half2float(__ushort_as_half(v_scale[row * 2 + (d / kKvQ8Group)]));
        return (float) v_q[row * (size_t) kHeadDim + (size_t) d] * sc;
    }
};

template <typename KvReader>
__global__ void inkling_attn_split_kernel(const float* __restrict__ q, const float* __restrict__ r,
                                          const float* __restrict__ rel_bias, const float* __restrict__ sinks,
                                          KvReader kv, const int64_t* __restrict__ pos_dev,
                                          float* __restrict__ scratch, int split_chunks, int n_head,
                                          int n_head_kv, int n_rel, int rel_extent, int swa_window,
                                          int64_t kv_cap, bool is_swa) {
    const int chunk0 = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int t = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g_count = n_head / n_head_kv;
    const int slot_stride = 2 + kHeadDim;

    const int64_t pos_q = pos_dev[t];
    const int64_t raw_start = pos_q - (int64_t) swa_window + 1;
    const int64_t win_start = is_swa ? (raw_start > 0 ? raw_start : 0) : 0;
    const int64_t win_len = pos_q >= win_start ? (pos_q - win_start + 1) : 0;
    const int64_t total_chunks = (win_len + kChunkKV - 1) / kChunkKV;

    auto write_scratch = [&](int g, float m_val, float l_val, float acc_val) {
        const int h = kvh * g_count + g;
        const size_t base = (((size_t) t * (size_t) n_head + (size_t) h) * (size_t) split_chunks +
                             (size_t) chunk0) *
                            (size_t) slot_stride;
        if (tid == 0) {
            scratch[base] = m_val;
            scratch[base + 1] = l_val;
        }
        scratch[base + 2 + (size_t) tid] = acc_val;
    };

    if ((int64_t) chunk0 >= total_chunks) {
        for (int g = 0; g < g_count; ++g) write_scratch(g, -INFINITY, 0.0f, 0.0f);
        return;
    }

    __shared__ float s_q[kMaxGroup][kHeadDim];
    __shared__ float s_r[kMaxGroup][kMaxRel];
    __shared__ float s_sink[kMaxGroup];
    __shared__ float s_scores[kMaxGroup][kChunkKV];
    __shared__ float s_mc[kMaxGroup];
    __shared__ float s_lc[kMaxGroup];

    for (int g = 0; g < g_count; ++g) {
        const int h = kvh * g_count + g;
        s_q[g][tid] = q[((size_t) t * (size_t) n_head + (size_t) h) * (size_t) kHeadDim + (size_t) tid];
        if (tid < n_rel) {
            s_r[g][tid] = r[((size_t) t * (size_t) n_head + (size_t) h) * (size_t) n_rel + (size_t) tid];
        }
    }
    if (tid < g_count) s_sink[tid] = sinks[(size_t) t * (size_t) n_head + (size_t) (kvh * g_count + tid)];
    __syncthreads();

    const float inv_sqrt_d = rsqrtf((float) kHeadDim);
    float m_acc[kMaxGroup];
    float l_acc[kMaxGroup];
    float acc[kMaxGroup];
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
        m_acc[g] = -INFINITY;
        l_acc[g] = 0.0f;
        acc[g] = 0.0f;
    }

    for (int64_t c = chunk0; c < total_chunks; c += split_chunks) {
        const int64_t c_start = win_start + c * kChunkKV;
        const int64_t rem = pos_q - c_start + 1;
        const int count = rem < (int64_t) kChunkKV ? (int) rem : kChunkKV;

        // Phase A: compute Q·K / sqrt(d) + relative bias - sink across 4 warps.
        for (int j = warp; j < count; j += kWarps) {
            const int64_t pos_k = c_start + j;
            const int64_t kv_slot = is_swa ? (pos_k % kv_cap) : pos_k;
            const size_t row = (size_t) kv_slot * (size_t) n_head_kv + (size_t) kvh;
            const int d0 = lane * 4;
            float k4[4];
            kv.load_k4(row, d0, k4);

            const int64_t dist = pos_q - pos_k;
            const float rb = (dist >= 0 && dist < (int64_t) rel_extent && lane < n_rel)
                                 ? rel_bias[(size_t) dist * (size_t) n_rel + (size_t) lane]
                                 : 0.0f;

            for (int g = 0; g < g_count; ++g) {
                float dqk = k4[0] * s_q[g][d0] + k4[1] * s_q[g][d0 + 1] + k4[2] * s_q[g][d0 + 2] +
                            k4[3] * s_q[g][d0 + 3];
                dqk = warp_sum(dqk);
                float br = lane < n_rel ? rb * s_r[g][lane] : 0.0f;
                br = warp_sum(br);
                if (lane == 0) s_scores[g][j] = dqk * inv_sqrt_d + br - s_sink[g];
            }
        }
        __syncthreads();

        // Chunk softmax per head (one warp handles each head).
        for (int g = warp; g < g_count; g += kWarps) {
            float m_c = -INFINITY;
            for (int j = lane; j < count; j += 32) m_c = fmaxf(m_c, s_scores[g][j]);
            m_c = warp_max(m_c);

            float l_c = 0.0f;
            for (int j = lane; j < count; j += 32) {
                const float p = m_c > -INFINITY ? expf(s_scores[g][j] - m_c) : 0.0f;
                s_scores[g][j] = p;
                l_c += p;
            }
            l_c = warp_sum(l_c);
            if (lane == 0) {
                s_mc[g] = m_c;
                s_lc[g] = l_c;
            }
        }
        __syncthreads();

        // Phase B: P·V (load V once across all G query heads) + online merge.
        float chunk_v[kMaxGroup];
        for (int g = 0; g < g_count; ++g) chunk_v[g] = 0.0f;
        for (int j = 0; j < count; ++j) {
            const int64_t pos_k = c_start + j;
            const int64_t kv_slot = is_swa ? (pos_k % kv_cap) : pos_k;
            const size_t row = (size_t) kv_slot * (size_t) n_head_kv + (size_t) kvh;
            const float vv = kv.load_v1(row, tid);
            for (int g = 0; g < g_count; ++g) chunk_v[g] += s_scores[g][j] * vv;
        }

        for (int g = 0; g < g_count; ++g) {
            const float mc = s_mc[g];
            const float lc = s_lc[g];
            const float m_new = fmaxf(m_acc[g], mc);
            const float alpha = (m_acc[g] > -INFINITY && m_new > -INFINITY) ? expf(m_acc[g] - m_new) : 0.0f;
            const float beta = (mc > -INFINITY && m_new > -INFINITY) ? expf(mc - m_new) : 0.0f;
            acc[g] = acc[g] * alpha + chunk_v[g] * beta;
            l_acc[g] = l_acc[g] * alpha + lc * beta;
            m_acc[g] = m_new;
        }
        __syncthreads();
    }

    for (int g = 0; g < g_count; ++g) write_scratch(g, m_acc[g], l_acc[g], acc[g]);
}

__global__ void inkling_attn_merge_kernel(const float* __restrict__ scratch, const float* __restrict__ gate,
                                          float* __restrict__ out, int split_chunks, int n_head) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int slot_stride = 2 + kHeadDim;
    const size_t head_base = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) split_chunks;

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (int c = 0; c < split_chunks; ++c) {
        const size_t slot = (head_base + (size_t) c) * (size_t) slot_stride;
        const float mc = scratch[slot];
        const float lc = scratch[slot + 1];
        if (lc <= 0.0f) continue;
        const float ac = scratch[slot + 2 + (size_t) d];
        const float m_new = fmaxf(m, mc);
        const float alpha = m > -INFINITY ? expf(m - m_new) : 0.0f;
        const float beta = expf(mc - m_new);
        acc = acc * alpha + ac * beta;
        l = l * alpha + lc * beta;
        m = m_new;
    }

    // Apply zero-sink term: exp(0) added to denominator (matches table[d] - sink_h formulation).
    const float m_final = l > 0.0f ? fmaxf(m, 0.0f) : 0.0f;
    const float alpha_final = l > 0.0f ? expf(m - m_final) : 0.0f;
    const float denom = l * alpha_final + expf(-m_final);
    float val = (acc * alpha_final) / denom;

    const size_t out_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) kHeadDim + (size_t) d;
    if (gate != nullptr) val *= sigmoid_f(gate[out_idx]);
    out[out_idx] = val;
}

}  // namespace

void inkling_attn_rms_norm_v(float* v, int n_tokens, int n_head_kv, int head_dim, float eps, void* stream) {
    if (v == nullptr || n_tokens <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    const unsigned grid = (unsigned) ((int64_t) n_tokens * (int64_t) n_head_kv);
    rms_norm_v_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(v, head_dim, eps);
    sync_if_needed(stream, "inkling_attn_rms_norm_v");
}

void inkling_attn_kv_store(const InklingKvSlot& slot, const int64_t* pos_dev, const float* k, const float* v,
                           int n_tokens, int n_head_kv, int head_dim, void* stream) {
    if (pos_dev == nullptr || k == nullptr || v == nullptr || n_tokens <= 0 || n_head_kv <= 0 ||
        head_dim <= 0 || slot.kv_cap <= 0) {
        return;
    }
    if (slot.k_f16 != nullptr && slot.v_f16 != nullptr) {
        const dim3 grid((unsigned) n_head_kv, (unsigned) n_tokens);
        kv_store_f16_kernel<<<grid, (unsigned) head_dim, 0, (cudaStream_t) stream>>>(
            slot.k_f16, slot.v_f16, pos_dev, k, v, n_head_kv, head_dim, slot.kv_cap, slot.is_swa);
        sync_if_needed(stream, "inkling_attn_kv_store_f16");
        return;
    }
    if (slot.k_q != nullptr && slot.v_q != nullptr && slot.k_scale != nullptr && slot.v_scale != nullptr) {
        if ((head_dim % kKvQ8Group) != 0) {
            std::fprintf(stderr, "inkling_attn_kv_store: head_dim=%d must be divisible by %d for kv_q8\n",
                         head_dim, kKvQ8Group);
            std::exit(1);
        }
        const int n_groups = head_dim / kKvQ8Group;
        const dim3 grid((unsigned) (n_head_kv * n_groups), (unsigned) n_tokens);
        kv_store_q8_kernel<<<grid, kKvQ8Group, 0, (cudaStream_t) stream>>>(
            slot.k_q, slot.v_q, slot.k_scale, slot.v_scale, pos_dev, k, v, n_head_kv, head_dim, n_groups,
            slot.kv_cap, slot.is_swa);
        sync_if_needed(stream, "inkling_attn_kv_store_q8");
    }
}

void inkling_attn_prep_and_store(float* q, float* k, float* v, float* r, const float* q_clip_w,
                                 const float* rel_clip_w, float* conv_state_ring, int ring_channels,
                                 const float* k_conv_w, const float* v_conv_w, const float* k_dyn_taps,
                                 const float* v_dyn_taps, const InklingKvSlot& slot, const int64_t* pos_dev,
                                 int n_tokens, const InklingAttnConfig& cfg, void* stream) {
    if (n_tokens <= 0 || pos_dev == nullptr) return;
    const int kv_dim = cfg.n_head_kv * cfg.head_dim;

    if (conv_state_ring != nullptr && k != nullptr && k_conv_w != nullptr) {
        inkling_shortconv(conv_state_ring, k, k_conv_w, slot.is_swa ? nullptr : k_dyn_taps, k, n_tokens, kv_dim,
                          ring_channels, 0, cfg.head_dim, stream);
    }
    if (conv_state_ring != nullptr && v != nullptr && v_conv_w != nullptr) {
        inkling_shortconv(conv_state_ring, v, v_conv_w, slot.is_swa ? nullptr : v_dyn_taps, v, n_tokens, kv_dim,
                          ring_channels, kv_dim, cfg.head_dim, stream);
    }
    if (q != nullptr) {
        inkling_l2_clip_scaled(q, q_clip_w, n_tokens, cfg.n_head, cfg.head_dim, cfg.qk_clip, stream);
    }
    if (k != nullptr) {
        inkling_l2_clip_scaled(k, nullptr, n_tokens, cfg.n_head_kv, cfg.head_dim, cfg.qk_clip, stream);
    }
    if (v != nullptr) {
        inkling_attn_rms_norm_v(v, n_tokens, cfg.n_head_kv, cfg.head_dim, cfg.rms_eps, stream);
    }
    if (r != nullptr) {
        inkling_l2_clip_scaled(r, rel_clip_w, n_tokens, cfg.n_head, cfg.n_rel, cfg.rel_clip, stream);
    }
    if (!slot.is_swa) {
        inkling_tau_scale(q, r, pos_dev, n_tokens, cfg.n_head * cfg.head_dim, cfg.n_head * cfg.n_rel,
                          cfg.log_scale_floor, cfg.log_scale_alpha, stream);
    }
    if (k != nullptr && v != nullptr) {
        inkling_attn_kv_store(slot, pos_dev, k, v, n_tokens, cfg.n_head_kv, cfg.head_dim, stream);
    }
}

uint64_t inkling_attn_scratch_floats(int split_chunks, int n_tokens, const InklingAttnConfig& cfg) {
    if (split_chunks <= 0 || n_tokens <= 0 || cfg.n_head <= 0 || cfg.head_dim <= 0) return 0;
    return (uint64_t) n_tokens * (uint64_t) cfg.n_head * (uint64_t) split_chunks * (uint64_t) (2 + cfg.head_dim);
}

void inkling_attn_forward(const float* q, const float* r, const float* rel_bias, const float* sinks,
                          const float* gate, const InklingKvSlot& slot, const int64_t* pos_dev,
                          float* scratch, int split_chunks, float* out, int n_tokens,
                          const InklingAttnConfig& cfg, void* stream) {
    if (q == nullptr || r == nullptr || rel_bias == nullptr || sinks == nullptr || pos_dev == nullptr ||
        scratch == nullptr || out == nullptr || split_chunks <= 0 || n_tokens <= 0 || slot.kv_cap <= 0) {
        return;
    }
    if (cfg.head_dim != kHeadDim || cfg.n_rel <= 0 || cfg.n_rel > kMaxRel || cfg.n_head_kv <= 0 ||
        (cfg.n_head % cfg.n_head_kv) != 0 || (cfg.n_head / cfg.n_head_kv) > kMaxGroup) {
        std::fprintf(stderr,
                     "inkling_attn_forward: unsupported geometry head_dim=%d n_head=%d n_head_kv=%d n_rel=%d\n",
                     cfg.head_dim, cfg.n_head, cfg.n_head_kv, cfg.n_rel);
        std::exit(1);
    }

    const dim3 split_grid((unsigned) split_chunks, (unsigned) cfg.n_head_kv, (unsigned) n_tokens);
    if (slot.k_f16 != nullptr && slot.v_f16 != nullptr) {
        const F16KvReader kv{slot.k_f16, slot.v_f16};
        inkling_attn_split_kernel<<<split_grid, kThreads, 0, (cudaStream_t) stream>>>(
            q, r, rel_bias, sinks, kv, pos_dev, scratch, split_chunks, cfg.n_head, cfg.n_head_kv, cfg.n_rel,
            cfg.rel_extent, cfg.swa_window, slot.kv_cap, slot.is_swa);
        check_cuda(cudaGetLastError(), "inkling_attn_split_f16");
    } else if (slot.k_q != nullptr && slot.v_q != nullptr && slot.k_scale != nullptr &&
               slot.v_scale != nullptr) {
        const Q8KvReader kv{slot.k_q, slot.v_q, slot.k_scale, slot.v_scale};
        inkling_attn_split_kernel<<<split_grid, kThreads, 0, (cudaStream_t) stream>>>(
            q, r, rel_bias, sinks, kv, pos_dev, scratch, split_chunks, cfg.n_head, cfg.n_head_kv, cfg.n_rel,
            cfg.rel_extent, cfg.swa_window, slot.kv_cap, slot.is_swa);
        check_cuda(cudaGetLastError(), "inkling_attn_split_q8");
    } else {
        std::fprintf(stderr, "inkling_attn_forward: neither FP16 nor kv_q8 pool pointers are set\n");
        std::exit(1);
    }

    const dim3 merge_grid((unsigned) cfg.n_head, (unsigned) n_tokens);
    inkling_attn_merge_kernel<<<merge_grid, kHeadDim, 0, (cudaStream_t) stream>>>(
        scratch, gate, out, split_chunks, cfg.n_head);
    sync_if_needed(stream, "inkling_attn_merge");
}

}  // namespace strata::kernels
