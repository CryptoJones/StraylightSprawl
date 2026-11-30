// include/strata/kernels/inkling_ops.hpp - Inkling 2 Mini (`inkling2_loop`) CUDA dense/loop/conv/router ops.
//
// Parameterized entry points matching docs/INKLING2_NATIVE_DESIGN.md Section 2 and the CPU contract in
// include/strata/inkling2/model.hpp. All launchers run asynchronously on the supplied CUDA stream with zero
// device allocation (CUDA Graph capture safe); passing `stream == nullptr` synchronizes the default stream
// after launch.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// L2 clip with optional per-head scaling over the last axis (`head_dim`):
///   y[c] = scale ? x[t, h, c] * scale[h * head_dim + c] : x[t, h, c]
///   x[t, h, c] = threshold * y[c] / max(||y||_2, threshold)
/// Used for Qcur (`head_dim=128, n_heads=24, threshold=22.627417`), Kcur (`scale=nullptr, n_heads=8,
/// threshold=22.627417`), and Rcur (`head_dim=16, n_heads=24, threshold=8.0`).
void inkling_l2_clip_scaled(float* x, const float* scale, int n_tokens, int n_heads, int head_dim,
                            float threshold, void* stream);

/// Full-attention position log-scale factor (`tau`):
///   tau = 1.0f + log_scale_alpha * log(max(1.0, (pos[t] + 1.0) / log_scale_floor))
/// Multiplies `q` (`[n_tokens, q_dim]`, nullable) and `r` (`[n_tokens, r_dim]`, nullable) in place.
void inkling_tau_scale(float* q, float* r, const int64_t* pos_dev, int n_tokens, int q_dim, int r_dim,
                       int64_t log_scale_floor, float log_scale_alpha, void* stream);

/// Depth-wise attention residual mix (`attn_res.block_size = 6`):
///   states_norm[s][t] = rms_norm_no_w(state_ptrs_dev[s][t], eps)
///   logits[q][s]      = dot(states_norm[s][t], query[q]) * rsqrtf((float)n_embd)
///   scores[q][:]      = softmax(logits[q][:])
///   out[q * out_query_stride + t * n_embd + c] = sum_{s=0..n_states-1} scores[q][s] * states_norm[s][t, c]
/// `state_ptrs_dev` points to `n_states` device buffers (`[n_tokens, n_embd]` each). When `out_query_stride <= 0`,
/// defaults to `(int64_t) n_tokens * n_embd`. Supports 1-query (SWA/FFN/output), 3-query (full-attn Q/K/V),
/// and 4-query (`loop_msg_query`) forms. Maximum `n_states = 32`, `n_queries = 8`.
void inkling_depth_mix(const float* const* state_ptrs_dev, const float* query, float* out, int n_states,
                       int n_queries, int n_tokens, int n_embd, int64_t out_query_stride, float eps,
                       void* stream);

/// Contiguous variant of `inkling_depth_mix` where `states` is laid out as `[n_states, n_tokens, n_embd]`.
void inkling_depth_mix_contiguous(const float* states, const float* query, float* out, int n_states,
                                  int n_queries, int n_tokens, int n_embd, int64_t out_query_stride,
                                  float eps, void* stream);

/// Cross-pass rank-`gate_rank` loop controller (`gate_rank = 64` for `loop_ctrl_{down,gain,forget}`):
///   gate_in = [rms_norm_no_w(inp, eps); rms_norm_no_w(msg, eps)]   // [n_tokens, 2 * n_embd]
///   g       = ctrl_down @ gate_in                                   // [n_tokens, gate_rank]
///   out     = (1.0f - tanh(ctrl_forget @ g)) * inp + tanh(ctrl_gain @ g) * msg
/// Weights use GGUF fastest-axis-first layout: `ctrl_down [gate_rank, 2*n_embd]`,
/// `ctrl_gain/ctrl_forget [n_embd, gate_rank]`. `g_scratch` holds at least `n_tokens * gate_rank` F32 values.
void inkling_loop_control(const float* inp, const float* msg, const float* ctrl_down,
                          const float* ctrl_gain, const float* ctrl_forget, float* out,
                          float* g_scratch, int n_tokens, int n_embd, int gate_rank, float eps,
                          void* stream);

/// Causal 4-tap short convolution over a sequence slot's `(3, ring_channels)` state ring (`ring_channels = 6656`):
///   `state_ring`:  `[3, ring_channels]` F32 (frame 0 oldest `t-3`, 1 `t-2`, 2 newest `t-1`); slice
///                  `[ring_offset, ring_offset + channels)` is read and updated in place across `n_tokens`.
///   `static_weight`: `[channels, 4]` F32 (`l=0` -> `t-3`, `3` -> `t`).
///   `dynamic_taps`:  nullable `[n_tokens, channels / head_dim, 4]` F32 (`lag=0` -> `t`, `lag=3` -> `t-3`).
///   Residual & variance scaling:
///     `out[t, c] = (x[t, c] + static_sum + dynamic_sum) * rsqrtf((dynamic_taps ? 2 : 1) * 4.0f + 1.0f)`
///   (`1/sqrt(5)` static, `1/3` dynamic).
void inkling_shortconv(float* state_ring, const float* x, const float* static_weight,
                       const float* dynamic_taps, float* out, int n_tokens, int channels,
                       int ring_channels, int ring_offset, int head_dim, void* stream);

/// Inkling sigmoid top-k MoE router (`n_expert = 128`, `k = 8`, `eps = 1e-20f`, `weight_scale = 8.0f`):
///   probs     = sigmoid(logits)                         // [n_tokens, n_expert]
///   sel_probs = probs + exp_probs_b                     // `exp_probs_b` nullable `[n_expert]`
///   ids       = top_k(sel_probs, k)                     // lower expert index breaks ties
///   weights   = probs[ids] / (sum(probs[ids]) + eps) * weight_scale
/// Supports `n_expert <= 1024`, `1 <= k <= 32`.
void inkling_router_top8(const float* logits, const float* exp_probs_b, int32_t* ids, float* weights,
                         int n_tokens, int n_expert, int k, float eps, float weight_scale, void* stream);

/// Convenience wrapper: computes F32 router logits `[n_tokens, n_expert]` from `router_w [n_expert, n_embd]`
/// and `hidden [n_tokens, n_embd]` into `logits_scratch`, then runs `inkling_router_top8`.
void inkling_router_top8_gemv(const float* router_w, const float* exp_probs_b, const float* hidden,
                              int32_t* ids, float* weights, float* logits_scratch, int n_tokens,
                              int n_embd, int n_expert, int k, float eps, float weight_scale, void* stream);

/// SITU activation (`beta = 4.0f`, `linear_beta = 25.0f`):
///   out[i] = (beta * tanh(gate[i] / beta) * sigmoid(gate[i])) * (linear_beta * tanh(up[i] / linear_beta))
void inkling_situ(const float* gate, const float* up, float* out, int64_t n, float beta,
                  float linear_beta, void* stream);

/// Concatenated `[rows, 2 * n_ff]` SITU activation (`gate` in `0..n_ff-1`, `up` in `n_ff..2*n_ff-1`),
/// writing `[rows, n_ff]` to `out`. Handles `n_ff = 1152` and arbitrary widths.
void inkling_situ_gate_up(const float* gate_up, float* out, int rows, int n_ff, float beta,
                          float linear_beta, void* stream);

/// Final logit softcap (`cap = 30.0f`): `logits[i] = cap * tanh(logits[i] / cap)` in place.
void inkling_logit_softcap(float* logits, int64_t n, float cap, void* stream);

/// General F32 matrix-vector / small-batch matrix multiply (`weights` `[n_out, n_in]`, optional `bias` `[n_out]`):
///   out[t * n_out + r] = dot(weights[r], x[t]) + (bias ? bias[r] : 0.0f)
/// Makes no 256-wide divisibility assumption (`n_embd = 2304`, `n_ff = 1152`, `gate_rank = 64`, etc.).
void inkling_gemv_f32(const float* weights, const float* x, const float* bias, float* out,
                      int n_tokens, int n_in, int n_out, void* stream);

}  // namespace strata::kernels
