// include/strata/kernels/inkling_attn.hpp - Inkling 2 Mini (`inkling2_loop`) CUDA attention & KV ops.
//
// Matches docs/INKLING2_NATIVE_DESIGN.md Sections 1.2 & 2.3 and pinned llama.cpp src/models/inkling2.cpp:
//   - head_dim = 128, n_head = 24, n_head_kv = 8 (3:1 GQA), n_rel = 16, rel_extent = 1024.
//   - 48 logical KV slots: 40 SWA slots (`pos % swa_window`, swa_window = 1024) + 8 full-attention slots.
//   - Supports FP16 KV pools (`k_f16`, `v_f16`) and 8-bit `kv_q8` KV pools (`k_q`, `v_q`, `k_scale`, `v_scale`).
//   - Pre-attention preprocessing reuses inkling_ops (`inkling_shortconv`, `inkling_l2_clip_scaled`,
//     `inkling_tau_scale`) plus per-head V RMSNorm (`eps = 1e-6f`) and KV append.
//   - Attention computes `dot(attn_rel_bias[dist], Rcur) - sink` on the fly in-kernel (0 fallback at
//     dist >= rel_extent = 1024), zero-sink online softmax, and optional fused sigmoid output gate (`attn_gate`).
//   - Fixed-grid split-K launch with caller-owned scratch (`zero device allocation`, CUDA Graph safe),
//     handling 1-token decode and small batches (`n_tok <= 8`).
#pragma once

#include <cstdint>

namespace strata::kernels {

struct InklingAttnConfig {
    int n_head = 24;
    int n_head_kv = 8;
    int head_dim = 128;
    int n_rel = 16;
    int rel_extent = 1024;
    int swa_window = 1024;
    float rms_eps = 1e-6f;
    float qk_clip = 22.627417f;
    float rel_clip = 8.0f;
    int64_t log_scale_floor = 8192;
    float log_scale_alpha = 0.1f;
};

/// Describes one logical KV slot's storage (`is_swa` ring of capacity `kv_cap` cells, or full-attention
/// linear buffer of capacity `kv_cap` cells). Either FP16 pointers (`k_f16`, `v_f16`) OR INT8 `kv_q8` pointers
/// (`k_q`, `v_q`, `k_scale`, `v_scale`) must be non-null.
/// Layout inside each slot (`row = cell * n_head_kv + kvh`):
///   FP16:  [kv_cap, n_head_kv, head_dim] uint16_t
///   kv_q8: codes [kv_cap, n_head_kv, head_dim] int8_t, scales [kv_cap, n_head_kv, head_dim / 64] uint16_t
struct InklingKvSlot {
    uint16_t* k_f16 = nullptr;
    uint16_t* v_f16 = nullptr;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    int64_t kv_cap = 0;
    bool is_swa = true;
};

/// Maps a logical KV/conv cache slot `[0, 48)` of Inkling 2 Mini to SWA vs full attention:
/// physical full-attention blocks are `{5, 11, 17, 23}`; looped core `[6, 18)` repeats across slots
/// `24..35` (pass 1) and `36..47` (pass 2). Matches docs/INKLING2_NATIVE_DESIGN.md Section 1.2.
inline bool inkling_logical_slot_is_swa(int logical_slot) {
    int phys = logical_slot;
    if (logical_slot >= 24) phys = 6 + (logical_slot - 24) % 12;
    return (phys % 6) != 5;
}

/// Per-head weightless RMSNorm over `Vcur [n_tokens, n_head_kv, head_dim]` in place (`eps = 1e-6f`).
void inkling_attn_rms_norm_v(float* v, int n_tokens, int n_head_kv, int head_dim, float eps, void* stream);

/// Stores `[n_tokens, n_head_kv, head_dim]` F32 `k` and `v` into `slot` at cell index
/// `slot.is_swa ? (pos_dev[t] % slot.kv_cap) : pos_dev[t]`.
void inkling_attn_kv_store(const InklingKvSlot& slot, const int64_t* pos_dev, const float* k, const float* v,
                           int n_tokens, int n_head_kv, int head_dim, void* stream);

/// Pre-attention normalization, causal shortconv, L2 clipping, full-attention `tau` scaling, and KV store:
///   1. Optional K/V 4-tap shortconv over `(3, ring_channels)` state ring (`k_off=0, v_off=n_head_kv*head_dim`).
///      Dynamic per-head taps `k_dyn_taps` / `v_dyn_taps` are passed on full-attention layers (`!slot.is_swa`),
///      null on SWA layers.
///   2. `Q`: L2 clip with `q_clip_w` (threshold `cfg.qk_clip`); on full attention multiplied by `tau`.
///   3. `K`: L2 clip with nullptr (threshold `cfg.qk_clip`), written to KV cache.
///   4. `V`: head-wise RMSNorm (`cfg.rms_eps`), written to KV cache.
///   5. `R`: L2 clip with `rel_clip_w` (threshold `cfg.rel_clip`); on full attention multiplied by `tau`.
/// Note: `q`, `k`, `v`, `r` are modified in place (with shortconv outputs written into `k`, `v`).
void inkling_attn_prep_and_store(float* q, float* k, float* v, float* r, const float* q_clip_w,
                                 const float* rel_clip_w, float* conv_state_ring, int ring_channels,
                                 const float* k_conv_w, const float* v_conv_w, const float* k_dyn_taps,
                                 const float* v_dyn_taps, const InklingKvSlot& slot, const int64_t* pos_dev,
                                 int n_tokens, const InklingAttnConfig& cfg, void* stream);

/// Split-K scratch size (in floats) required by `inkling_attn_forward` for `split_chunks` per `(token, head)`.
/// Note `split_chunks` is fixed at capture/launch time (e.g. `16` or `64`), making memory O(1) up to 1M context.
uint64_t inkling_attn_scratch_floats(int split_chunks, int n_tokens, const InklingAttnConfig& cfg);

/// Runs Inkling relative-position bias + per-query sink decode/small-batch attention (`n_tokens` in `1..8`, or
/// arbitrary positive `n_tokens`) against `slot`:
///   - `q`:        `[n_tokens, n_head, head_dim]` F32 (clipped, `tau`-scaled on full attn)
///   - `r`:        `[n_tokens, n_head, n_rel]` F32 (clipped, `tau`-scaled on full attn)
///   - `rel_bias`: `[rel_extent, n_rel]` F32 (`GGUF [16, 1024]`, bias at `d < rel_extent`, 0 at `d >= rel_extent`)
///   - `sinks`:    `[n_tokens, n_head]` F32 (`attn_sink_proj @ inp0`)
///   - `gate`:     nullable `[n_tokens, n_head, head_dim]` F32 (`attn_gate @ inp0`); if non-null, multiplies
///                 attention output by `sigmoid(gate)` before writing `out`
///   - `pos_dev`:  `[n_tokens]` device `int64_t` positions of the query tokens
///   - `scratch`:  device F32 buffer of at least `inkling_attn_scratch_floats(split_chunks, n_tokens, cfg)` floats
///   - `out`:      `[n_tokens, n_head, head_dim]` F32
void inkling_attn_forward(const float* q, const float* r, const float* rel_bias, const float* sinks,
                          const float* gate, const InklingKvSlot& slot, const int64_t* pos_dev,
                          float* scratch, int split_chunks, float* out, int n_tokens,
                          const InklingAttnConfig& cfg, void* stream);

}  // namespace strata::kernels
