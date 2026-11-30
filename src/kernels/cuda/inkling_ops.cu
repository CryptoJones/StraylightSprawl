// src/kernels/cuda/inkling_ops.cu - Inkling 2 Mini (`inkling2_loop`) CUDA dense/loop/conv/router ops.
#include "strata/kernels/inkling_ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kWarpsPerBlock = kBlockThreads / 32;
constexpr int kMaxDepthStates = 32;
constexpr int kMaxDepthQueries = 8;
constexpr int kMaxRouterItemsPerLane = 32;   // 32 lanes * 32 items = 1024 experts max
constexpr int kMaxRouterK = 32;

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

__device__ __forceinline__ float block_sum_256(float v, float* warp_scratch) {
    const int tid = (int) threadIdx.y * (int) blockDim.x + (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) warp_scratch[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < kWarpsPerBlock ? warp_scratch[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) warp_scratch[0] = total;
    }
    __syncthreads();
    return warp_scratch[0];
}

__device__ __forceinline__ float sigmoid_f(float x) {
    if (x >= 88.0f) return 1.0f;
    if (x <= -88.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float situ_elem(float gate, float up, float beta, float linear_beta) {
    const float g_act = beta * tanhf(gate / beta) * sigmoid_f(gate);
    const float u_act = linear_beta * tanhf(up / linear_beta);
    return g_act * u_act;
}

// ---- l2_clip_scaled ---------------------------------------------------------

__global__ void l2_clip_scaled_kernel(float* __restrict__ x, const float* __restrict__ scale, int n_heads,
                                      int head_dim, float threshold) {
    const int vec = (int) blockIdx.x;
    const int h = vec % n_heads;
    const int lane = (int) threadIdx.x;
    float* xv = x + (size_t) vec * (size_t) head_dim;
    const float* sv = scale != nullptr ? scale + (size_t) h * (size_t) head_dim : nullptr;

    float sq = 0.0f;
    for (int c = lane; c < head_dim; c += 32) {
        const float y = sv != nullptr ? xv[c] * sv[c] : xv[c];
        sq += y * y;
    }
    sq = warp_sum(sq);
    const float norm = sqrtf(sq);
    const float inv = norm > threshold ? (threshold / norm) : 1.0f;
    for (int c = lane; c < head_dim; c += 32) {
        const float y = sv != nullptr ? xv[c] * sv[c] : xv[c];
        xv[c] = y * inv;
    }
}

// ---- tau_scale --------------------------------------------------------------

__global__ void tau_scale_kernel(float* __restrict__ q, float* __restrict__ r, const int64_t* __restrict__ pos,
                                 int q_dim, int r_dim, int64_t log_scale_floor, float log_scale_alpha) {
    const int t = (int) blockIdx.y;
    const int idx = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int max_dim = q != nullptr && r != nullptr ? (q_dim > r_dim ? q_dim : r_dim)
                      : q != nullptr               ? q_dim
                                                   : r_dim;
    if (idx >= max_dim) return;

    const double ratio = (double) (pos[t] + 1) / (double) log_scale_floor;
    const float tau = 1.0f + log_scale_alpha * (float) log(ratio > 1.0 ? ratio : 1.0);
    if (q != nullptr && idx < q_dim) q[(size_t) t * (size_t) q_dim + (size_t) idx] *= tau;
    if (r != nullptr && idx < r_dim) r[(size_t) t * (size_t) r_dim + (size_t) idx] *= tau;
}

// ---- depth_mix --------------------------------------------------------------

struct PtrStateSource {
    const float* const* ptrs;
    __device__ __forceinline__ const float* token_row(int s, int t, int /*n_tokens*/, int n_embd) const {
        return ptrs[s] + (size_t) t * (size_t) n_embd;
    }
};

struct ContiguousStateSource {
    const float* base;
    __device__ __forceinline__ const float* token_row(int s, int t, int n_tokens, int n_embd) const {
        return base + ((size_t) s * (size_t) n_tokens + (size_t) t) * (size_t) n_embd;
    }
};

template <typename StateSource>
__global__ void depth_mix_kernel(StateSource src, const float* __restrict__ query, float* __restrict__ out,
                                 int n_states, int n_queries, int n_tokens, int n_embd,
                                 int64_t out_query_stride, float eps) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    __shared__ float s_warp[kWarpsPerBlock];
    __shared__ float s_inv[kMaxDepthStates];
    __shared__ float s_scores[kMaxDepthQueries][kMaxDepthStates];

    const float q_scale = rsqrtf((float) n_embd);

    // Pass 1: RMS-normalize each state and accumulate its dot product with every query.
    for (int s = 0; s < n_states; ++s) {
        const float* xs = src.token_row(s, t, n_tokens, n_embd);
        float sq = 0.0f;
        float dots[kMaxDepthQueries];
#pragma unroll
        for (int q = 0; q < kMaxDepthQueries; ++q) dots[q] = 0.0f;

        for (int c = tid; c < n_embd; c += kBlockThreads) {
            const float v = xs[c];
            sq += v * v;
            for (int q = 0; q < n_queries; ++q) dots[q] += v * query[(size_t) q * (size_t) n_embd + (size_t) c];
        }
        const float mean_sq = block_sum_256(sq, s_warp) / (float) n_embd;
        const float inv = rsqrtf(mean_sq + eps);
        if (tid == 0) s_inv[s] = inv;
        for (int q = 0; q < n_queries; ++q) {
            const float d = block_sum_256(dots[q], s_warp);
            if (tid == 0) s_scores[q][s] = d * inv * q_scale;
        }
    }
    __syncthreads();

    // Softmax over states independently for each query (one thread per query).
    if (tid < n_queries) {
        float m = -INFINITY;
        for (int s = 0; s < n_states; ++s) m = fmaxf(m, s_scores[tid][s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            const float w = expf(s_scores[tid][s] - m);
            s_scores[tid][s] = w;
            sum += w;
        }
        const float inv_sum = 1.0f / sum;
        for (int s = 0; s < n_states; ++s) s_scores[tid][s] *= inv_sum;
    }
    __syncthreads();

    // Pass 2: Weighted combination of the normalized states written per query.
    for (int c = tid; c < n_embd; c += kBlockThreads) {
        float acc[kMaxDepthQueries];
#pragma unroll
        for (int q = 0; q < kMaxDepthQueries; ++q) acc[q] = 0.0f;

        for (int s = 0; s < n_states; ++s) {
            const float xn = src.token_row(s, t, n_tokens, n_embd)[c] * s_inv[s];
            for (int q = 0; q < n_queries; ++q) acc[q] += s_scores[q][s] * xn;
        }
        for (int q = 0; q < n_queries; ++q) {
            out[(size_t) q * (size_t) out_query_stride + (size_t) t * (size_t) n_embd + (size_t) c] = acc[q];
        }
    }
}

// ---- loop_control -----------------------------------------------------------

__global__ void loop_ctrl_down_kernel(const float* __restrict__ inp, const float* __restrict__ msg,
                                      const float* __restrict__ ctrl_down, float* __restrict__ g_out,
                                      int n_embd, int gate_rank, float eps) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.y * 32 + (int) threadIdx.x;
    const float* inp_t = inp + (size_t) t * (size_t) n_embd;
    const float* msg_t = msg + (size_t) t * (size_t) n_embd;

    __shared__ float s_warp[kWarpsPerBlock];
    __shared__ float s_inv_inp;
    __shared__ float s_inv_msg;

    float sq_i = 0.0f, sq_m = 0.0f;
    for (int c = tid; c < n_embd; c += kBlockThreads) {
        const float vi = inp_t[c];
        const float vm = msg_t[c];
        sq_i += vi * vi;
        sq_m += vm * vm;
    }
    const float sum_i = block_sum_256(sq_i, s_warp);
    const float sum_m = block_sum_256(sq_m, s_warp);
    if (tid == 0) {
        s_inv_inp = rsqrtf(sum_i / (float) n_embd + eps);
        s_inv_msg = rsqrtf(sum_m / (float) n_embd + eps);
    }
    __syncthreads();

    const int r = (int) blockIdx.y * kWarpsPerBlock + (int) threadIdx.y;
    if (r >= gate_rank) return;

    const float inv_i = s_inv_inp;
    const float inv_m = s_inv_msg;
    const float* w_row = ctrl_down + (size_t) r * (size_t) (2 * n_embd);
    float acc = 0.0f;
    for (int c = (int) threadIdx.x; c < n_embd; c += 32) {
        acc += w_row[c] * (inp_t[c] * inv_i) + w_row[(size_t) n_embd + (size_t) c] * (msg_t[c] * inv_m);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) g_out[(size_t) t * (size_t) gate_rank + (size_t) r] = acc;
}

__global__ void loop_ctrl_apply_kernel(const float* __restrict__ inp, const float* __restrict__ msg,
                                       const float* __restrict__ g_in, const float* __restrict__ ctrl_gain,
                                       const float* __restrict__ ctrl_forget, float* __restrict__ out,
                                       int n_embd, int gate_rank) {
    extern __shared__ float sg[];
    const int t = (int) blockIdx.y;
    for (int r = (int) threadIdx.x; r < gate_rank; r += kBlockThreads) {
        sg[r] = g_in[(size_t) t * (size_t) gate_rank + (size_t) r];
    }
    __syncthreads();

    const int c = (int) blockIdx.x * kBlockThreads + (int) threadIdx.x;
    if (c >= n_embd) return;

    const float* wg = ctrl_gain + (size_t) c * (size_t) gate_rank;
    const float* wf = ctrl_forget + (size_t) c * (size_t) gate_rank;
    float gain_acc = 0.0f, fgt_acc = 0.0f;
    for (int r = 0; r < gate_rank; ++r) {
        const float gr = sg[r];
        gain_acc += wg[r] * gr;
        fgt_acc += wf[r] * gr;
    }
    const size_t idx = (size_t) t * (size_t) n_embd + (size_t) c;
    out[idx] = (1.0f - tanhf(fgt_acc)) * inp[idx] + tanhf(gain_acc) * msg[idx];
}

// ---- causal shortconv (4 taps over (3, ring_channels)) ----------------------

__global__ void shortconv_kernel(float* __restrict__ state_ring, const float* __restrict__ x,
                                 const float* __restrict__ static_weight,
                                 const float* __restrict__ dynamic_taps, float* __restrict__ out,
                                 int n_tokens, int channels, int ring_channels, int ring_offset,
                                 int head_dim) {
    const int c = (int) blockIdx.x * kBlockThreads + (int) threadIdx.x;
    if (c >= channels) return;

    const size_t ring_col = (size_t) ring_offset + (size_t) c;
    float h0 = state_ring[ring_col];                              // t - 3
    float h1 = state_ring[(size_t) ring_channels + ring_col];     // t - 2
    float h2 = state_ring[(size_t) 2 * ring_channels + ring_col]; // t - 1

    const float* sw = static_weight + (size_t) c * 4;
    const float w0 = sw[0], w1 = sw[1], w2 = sw[2], w3 = sw[3];
    const bool has_dyn = dynamic_taps != nullptr;
    const int n_heads = has_dyn ? (channels / head_dim) : 0;
    const int h = has_dyn ? (c / head_dim) : 0;
    const float scale = rsqrtf(has_dyn ? 9.0f : 5.0f);

    for (int t = 0; t < n_tokens; ++t) {
        const size_t io_idx = (size_t) t * (size_t) channels + (size_t) c;
        const float cur = x[io_idx];
        float sum = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
        if (has_dyn) {
            const float* dt = dynamic_taps + ((size_t) t * (size_t) n_heads + (size_t) h) * 4;
            // lag = 0..3 indexes x[t - lag]: cur, h2 (t-1), h1 (t-2), h0 (t-3).
            sum += dt[0] * cur + dt[1] * h2 + dt[2] * h1 + dt[3] * h0;
        }
        out[io_idx] = (cur + sum) * scale;
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    state_ring[ring_col] = h0;
    state_ring[(size_t) ring_channels + ring_col] = h1;
    state_ring[(size_t) 2 * ring_channels + ring_col] = h2;
}

// ---- inkling_router_top8 ----------------------------------------------------

__global__ void router_top8_kernel(const float* __restrict__ logits, const float* __restrict__ exp_probs_b,
                                   int32_t* __restrict__ ids, float* __restrict__ weights, int n_expert,
                                   int k, float eps, float weight_scale) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const float* lg = logits + (size_t) t * (size_t) n_expert;
    int32_t* out_ids = ids + (size_t) t * (size_t) k;
    float* out_w = weights + (size_t) t * (size_t) k;

    float lp[kMaxRouterItemsPerLane];
    float ls[kMaxRouterItemsPerLane];
    int count = 0;
    for (int e = lane; e < n_expert; e += 32) {
        const float p = sigmoid_f(lg[e]);
        const float s = exp_probs_b != nullptr ? p + exp_probs_b[e] : p;
        lp[count] = p;
        ls[count] = s;
        ++count;
    }

    int32_t picked_id[kMaxRouterK];
    float picked_p[kMaxRouterK];

    for (int rank = 0; rank < k; ++rank) {
        float best_s = -INFINITY;
        float best_p = 0.0f;
        int best_e = n_expert;
        int best_idx = -1;
        for (int i = 0; i < count; ++i) {
            const int e = lane + i * 32;
            const float s = ls[i];
            if (s > best_s || (s == best_s && e < best_e)) {
                best_s = s;
                best_p = lp[i];
                best_e = e;
                best_idx = i;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, best_s, mask, 32);
            const float op = __shfl_xor_sync(0xffffffffu, best_p, mask, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, mask, 32);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_p = op;
                best_e = oe;
            }
        }
        if ((best_e & 31) == lane && best_idx >= 0) ls[best_idx] = -INFINITY;
        picked_id[rank] = best_e;
        picked_p[rank] = best_p;
    }

    if (lane == 0) {
        float sum = 0.0f;
        for (int r = 0; r < k; ++r) sum += picked_p[r];
        const float denom = sum + eps;
        for (int r = 0; r < k; ++r) {
            out_ids[r] = picked_id[r];
            out_w[r] = picked_p[r] / denom * weight_scale;
        }
    }
}

// ---- SITU & logit softcap ---------------------------------------------------

__global__ void situ_split_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                  float* __restrict__ out, int64_t n, float beta, float linear_beta) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + (int64_t) threadIdx.x;
    if (i < n) out[i] = situ_elem(gate[i], up[i], beta, linear_beta);
}

__global__ void situ_gate_up_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int rows,
                                    int n_ff, float beta, float linear_beta) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + (int64_t) threadIdx.x;
    const int64_t total = (int64_t) rows * (int64_t) n_ff;
    if (idx >= total) return;
    const int row = (int) (idx / n_ff);
    const int col = (int) (idx % n_ff);
    const size_t base = (size_t) row * (size_t) (2 * n_ff);
    out[idx] = situ_elem(gate_up[base + (size_t) col], gate_up[base + (size_t) n_ff + (size_t) col], beta,
                         linear_beta);
}

__global__ void logit_softcap_kernel(float* __restrict__ logits, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + (int64_t) threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(logits[i] / cap);
}

// ---- F32 GEMV (arbitrary widths) --------------------------------------------

__global__ void gemv_f32_kernel(const float* __restrict__ weights, const float* __restrict__ x,
                                const float* __restrict__ bias, float* __restrict__ out, int n_in,
                                int n_out) {
    const int row = (int) blockIdx.x * kWarpsPerBlock + (int) threadIdx.y;
    const int t = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (row >= n_out) return;

    const float* wr = weights + (size_t) row * (size_t) n_in;
    const float* xt = x + (size_t) t * (size_t) n_in;
    float acc = 0.0f;

    const bool aligned4 = (n_in & 3) == 0 && ((((uintptr_t) wr) | ((uintptr_t) xt)) & 15u) == 0u;
    if (aligned4) {
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        const float4* xt4 = reinterpret_cast<const float4*>(xt);
        const int n4 = n_in >> 2;
        for (int c4 = lane; c4 < n4; c4 += 32) {
            const float4 wv = wr4[c4];
            const float4 xv = xt4[c4];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int c = lane; c < n_in; c += 32) acc += wr[c] * xt[c];
    }

    acc = warp_sum(acc);
    if (lane == 0) out[(size_t) t * (size_t) n_out + (size_t) row] = acc + (bias != nullptr ? bias[row] : 0.0f);
}

}  // namespace

void inkling_l2_clip_scaled(float* x, const float* scale, int n_tokens, int n_heads, int head_dim,
                            float threshold, void* stream) {
    if (x == nullptr || n_tokens <= 0 || n_heads <= 0 || head_dim <= 0 || threshold <= 0.0f) return;
    const unsigned grid = (unsigned) ((int64_t) n_tokens * (int64_t) n_heads);
    l2_clip_scaled_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(x, scale, n_heads, head_dim, threshold);
    sync_if_needed(stream, "inkling_l2_clip_scaled");
}

void inkling_tau_scale(float* q, float* r, const int64_t* pos_dev, int n_tokens, int q_dim, int r_dim,
                       int64_t log_scale_floor, float log_scale_alpha, void* stream) {
    if (pos_dev == nullptr || n_tokens <= 0 || log_scale_floor <= 0) return;
    const int max_dim = q != nullptr && r != nullptr ? (q_dim > r_dim ? q_dim : r_dim)
                      : q != nullptr               ? q_dim
                      : r != nullptr               ? r_dim
                                                   : 0;
    if (max_dim <= 0) return;
    const dim3 grid((unsigned) ((max_dim + kBlockThreads - 1) / kBlockThreads), (unsigned) n_tokens);
    tau_scale_kernel<<<grid, kBlockThreads, 0, (cudaStream_t) stream>>>(q, r, pos_dev, q_dim, r_dim,
                                                                        log_scale_floor, log_scale_alpha);
    sync_if_needed(stream, "inkling_tau_scale");
}

void inkling_depth_mix(const float* const* state_ptrs_dev, const float* query, float* out, int n_states,
                       int n_queries, int n_tokens, int n_embd, int64_t out_query_stride, float eps,
                       void* stream) {
    if (state_ptrs_dev == nullptr || query == nullptr || out == nullptr || n_states <= 0 || n_queries <= 0 ||
        n_tokens <= 0 || n_embd <= 0) {
        return;
    }
    if (n_states > kMaxDepthStates || n_queries > kMaxDepthQueries) {
        std::fprintf(stderr, "inkling_depth_mix: n_states=%d n_queries=%d exceed limits (%d, %d)\n", n_states,
                     n_queries, kMaxDepthStates, kMaxDepthQueries);
        std::exit(1);
    }
    const int64_t stride = out_query_stride > 0 ? out_query_stride : (int64_t) n_tokens * (int64_t) n_embd;
    depth_mix_kernel<<<(unsigned) n_tokens, kBlockThreads, 0, (cudaStream_t) stream>>>(
        PtrStateSource{state_ptrs_dev}, query, out, n_states, n_queries, n_tokens, n_embd, stride, eps);
    sync_if_needed(stream, "inkling_depth_mix");
}

void inkling_depth_mix_contiguous(const float* states, const float* query, float* out, int n_states,
                                  int n_queries, int n_tokens, int n_embd, int64_t out_query_stride,
                                  float eps, void* stream) {
    if (states == nullptr || query == nullptr || out == nullptr || n_states <= 0 || n_queries <= 0 ||
        n_tokens <= 0 || n_embd <= 0) {
        return;
    }
    if (n_states > kMaxDepthStates || n_queries > kMaxDepthQueries) {
        std::fprintf(stderr, "inkling_depth_mix_contiguous: n_states=%d n_queries=%d exceed limits (%d, %d)\n",
                     n_states, n_queries, kMaxDepthStates, kMaxDepthQueries);
        std::exit(1);
    }
    const int64_t stride = out_query_stride > 0 ? out_query_stride : (int64_t) n_tokens * (int64_t) n_embd;
    depth_mix_kernel<<<(unsigned) n_tokens, kBlockThreads, 0, (cudaStream_t) stream>>>(
        ContiguousStateSource{states}, query, out, n_states, n_queries, n_tokens, n_embd, stride, eps);
    sync_if_needed(stream, "inkling_depth_mix_contiguous");
}

void inkling_loop_control(const float* inp, const float* msg, const float* ctrl_down,
                          const float* ctrl_gain, const float* ctrl_forget, float* out,
                          float* g_scratch, int n_tokens, int n_embd, int gate_rank, float eps,
                          void* stream) {
    if (inp == nullptr || msg == nullptr || ctrl_down == nullptr || ctrl_gain == nullptr ||
        ctrl_forget == nullptr || out == nullptr || g_scratch == nullptr || n_tokens <= 0 || n_embd <= 0 ||
        gate_rank <= 0) {
        return;
    }
    const dim3 grid_down((unsigned) n_tokens, (unsigned) ((gate_rank + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block_down(32, kWarpsPerBlock);
    loop_ctrl_down_kernel<<<grid_down, block_down, 0, (cudaStream_t) stream>>>(
        inp, msg, ctrl_down, g_scratch, n_embd, gate_rank, eps);
    check_cuda(cudaGetLastError(), "inkling_loop_control_down");

    const dim3 grid_apply((unsigned) ((n_embd + kBlockThreads - 1) / kBlockThreads), (unsigned) n_tokens);
    const size_t smem = (size_t) gate_rank * sizeof(float);
    loop_ctrl_apply_kernel<<<grid_apply, kBlockThreads, smem, (cudaStream_t) stream>>>(
        inp, msg, g_scratch, ctrl_gain, ctrl_forget, out, n_embd, gate_rank);
    sync_if_needed(stream, "inkling_loop_control_apply");
}

void inkling_shortconv(float* state_ring, const float* x, const float* static_weight,
                       const float* dynamic_taps, float* out, int n_tokens, int channels,
                       int ring_channels, int ring_offset, int head_dim, void* stream) {
    if (state_ring == nullptr || x == nullptr || static_weight == nullptr || out == nullptr || n_tokens <= 0 ||
        channels <= 0 || ring_channels <= 0 || ring_offset < 0 || ring_offset + channels > ring_channels) {
        return;
    }
    if (dynamic_taps != nullptr && (head_dim <= 0 || (channels % head_dim) != 0)) {
        std::fprintf(stderr, "inkling_shortconv: invalid dynamic head_dim=%d for channels=%d\n", head_dim,
                     channels);
        std::exit(1);
    }
    const unsigned grid = (unsigned) ((channels + kBlockThreads - 1) / kBlockThreads);
    shortconv_kernel<<<grid, kBlockThreads, 0, (cudaStream_t) stream>>>(
        state_ring, x, static_weight, dynamic_taps, out, n_tokens, channels, ring_channels, ring_offset,
        head_dim);
    sync_if_needed(stream, "inkling_shortconv");
}

void inkling_router_top8(const float* logits, const float* exp_probs_b, int32_t* ids, float* weights,
                         int n_tokens, int n_expert, int k, float eps, float weight_scale, void* stream) {
    if (logits == nullptr || ids == nullptr || weights == nullptr || n_tokens <= 0 || n_expert <= 0 || k <= 0) {
        return;
    }
    if (n_expert > 32 * kMaxRouterItemsPerLane || k > kMaxRouterK || k > n_expert) {
        std::fprintf(stderr, "inkling_router_top8: unsupported n_expert=%d k=%d (max 1024, 32)\n", n_expert, k);
        std::exit(1);
    }
    router_top8_kernel<<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
        logits, exp_probs_b, ids, weights, n_expert, k, eps, weight_scale);
    sync_if_needed(stream, "inkling_router_top8");
}

void inkling_router_top8_gemv(const float* router_w, const float* exp_probs_b, const float* hidden,
                              int32_t* ids, float* weights, float* logits_scratch, int n_tokens,
                              int n_embd, int n_expert, int k, float eps, float weight_scale, void* stream) {
    if (router_w == nullptr || hidden == nullptr || logits_scratch == nullptr) return;
    inkling_gemv_f32(router_w, hidden, nullptr, logits_scratch, n_tokens, n_embd, n_expert, stream);
    inkling_router_top8(logits_scratch, exp_probs_b, ids, weights, n_tokens, n_expert, k, eps, weight_scale,
                        stream);
}

void inkling_situ(const float* gate, const float* up, float* out, int64_t n, float beta,
                  float linear_beta, void* stream) {
    if (gate == nullptr || up == nullptr || out == nullptr || n <= 0) return;
    const unsigned grid = (unsigned) ((n + kBlockThreads - 1) / kBlockThreads);
    situ_split_kernel<<<grid, kBlockThreads, 0, (cudaStream_t) stream>>>(gate, up, out, n, beta, linear_beta);
    sync_if_needed(stream, "inkling_situ");
}

void inkling_situ_gate_up(const float* gate_up, float* out, int rows, int n_ff, float beta,
                          float linear_beta, void* stream) {
    if (gate_up == nullptr || out == nullptr || rows <= 0 || n_ff <= 0) return;
    const int64_t total = (int64_t) rows * (int64_t) n_ff;
    const unsigned grid = (unsigned) ((total + kBlockThreads - 1) / kBlockThreads);
    situ_gate_up_kernel<<<grid, kBlockThreads, 0, (cudaStream_t) stream>>>(gate_up, out, rows, n_ff, beta,
                                                                           linear_beta);
    sync_if_needed(stream, "inkling_situ_gate_up");
}

void inkling_logit_softcap(float* logits, int64_t n, float cap, void* stream) {
    if (logits == nullptr || n <= 0 || cap <= 0.0f) return;
    const unsigned grid = (unsigned) ((n + kBlockThreads - 1) / kBlockThreads);
    logit_softcap_kernel<<<grid, kBlockThreads, 0, (cudaStream_t) stream>>>(logits, n, cap);
    sync_if_needed(stream, "inkling_logit_softcap");
}

void inkling_gemv_f32(const float* weights, const float* x, const float* bias, float* out,
                      int n_tokens, int n_in, int n_out, void* stream) {
    if (weights == nullptr || x == nullptr || out == nullptr || n_tokens <= 0 || n_in <= 0 || n_out <= 0) {
        return;
    }
    const dim3 grid((unsigned) ((n_out + kWarpsPerBlock - 1) / kWarpsPerBlock), (unsigned) n_tokens);
    const dim3 block(32, kWarpsPerBlock);
    gemv_f32_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(weights, x, bias, out, n_in, n_out);
    sync_if_needed(stream, "inkling_gemv_f32");
}

}  // namespace strata::kernels
