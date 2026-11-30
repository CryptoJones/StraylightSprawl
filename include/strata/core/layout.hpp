// include/strata/core/layout.hpp - the pack's LAYOUT, resolved by name and checked against the kernels.
//
// `WeightTable` answers "where are the bytes".  This answers "is this the tensor I think it is", and it is
// the layer where a pack and a kernel disagree - which is the failure this project keeps paying for.  Two
// examples, both real:
//
//   * round 194 sized the indexer key store from `indexer.head_count = 4`, which counts QUERY heads.  The
//     cached key is ONE shared head of 128 (`indexer.k_proj` is [2560, 128]), so the term was 4x too big and
//     the error survived a round because it moved in the direction that TIGHTENS the budget.
//   * `docs/semantics.md` and the tensor manifest agree on every dimension here, but nothing CHECKED that a
//     named tensor had the shape the kernel reading it assumes.
//
// So this header does two things: it names the tensors per layer type, and it asserts every shape the
// kernels depend on.  A mismatch is reported with the tensor name, the shape found and the shape required,
// at LOAD time - not as a wrong number inside a GEMV at token 4000.
#pragma once

#include "strata/core/weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// The model's geometry, taken from `docs/semantics.md` and the artifact's own metadata.  Every field here
/// is a number a kernel depends on, so a change is a change to a kernel contract and not a tuning knob.
struct ModelGeometry {
    int64_t n_embd = 2560;
    int64_t n_layers = 48;
    int64_t qsa_interval = 4;      ///< every 4th layer is full attention: layers 3, 7, ... 47

    // GDN (36 layers)
    int64_t ssm_state_size = 128;
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 48;
    int64_t ssm_d_conv = 4;
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48
    int64_t ssm_value_dim = 6144;        ///< 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t idx_q_heads = 4;
    int64_t idx_key_dim = 128;

    // gated residual, on every layer
    int64_t hc = 4;
    int64_t hc_lr = 320;

    // MoE, on every layer
    int64_t n_expert = 512;
    int64_t n_ff = 640;

    // Inkling 2 Mini (`inkling2_loop`) parameterization; unused (false) for Qwen defaults.
    bool is_inkling = false;
    int64_t n_phys = 48;
    int64_t loop_start = 0;
    int64_t loop_end = 0;
    int64_t loop_count = 1;
    int64_t loop_gate_rank = 64;
    int64_t attn_res_block_size = 6;
    int64_t n_relative = 16;
    int64_t n_relative_extent = 1024;
    int64_t sliding_window = 1024;
    int64_t shortconv_l_cache = 4;
    int64_t expert_used_count = 10;
    int64_t vocab_padded = 201024;
    int64_t vocab_unpadded = 200058;
    float rms_eps = 1e-6f;
    float qk_clip = 22.627417f;
    float relative_clip = 8.0f;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    float expert_weights_scale = 8.0f;
    int64_t log_scale_floor = 8192;
    float log_scale_alpha = 0.1f;
    float final_logit_softcap = 30.0f;
    std::vector<uint8_t> sliding_pattern;

    int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }

    int64_t n_sconv_channels() const { return 2 * (n_head_kv * head_dim) + 2 * n_embd; }
    int64_t n_visits() const {
        if (!is_inkling || loop_end <= loop_start || loop_count <= 1) return n_layers;
        return n_phys + (loop_count - 1) * (loop_end - loop_start);
    }
    int64_t layer_phys(int64_t cache_slot) const {
        if (!is_inkling || cache_slot < n_phys) return cache_slot;
        const int64_t core = loop_end - loop_start;
        return core > 0 ? loop_start + (cache_slot - n_phys) % core : loop_start;
    }
    bool is_swa_phys(int64_t phys) const {
        if (phys >= 0 && (size_t) phys < sliding_pattern.size()) return sliding_pattern[(size_t) phys] != 0;
        return attn_res_block_size > 0 ? (phys % attn_res_block_size) != (attn_res_block_size - 1) : true;
    }

    static ModelGeometry inkling2_mini() {
        ModelGeometry g;
        g.is_inkling = true;
        g.n_embd = 2304;
        g.n_phys = 24;
        g.n_layers = 48;
        g.qsa_interval = 6;
        g.n_head = 24;
        g.n_head_kv = 8;
        g.head_dim = 128;
        g.n_expert = 128;
        g.n_ff = 1152;
        g.expert_used_count = 8;
        g.loop_start = 6;
        g.loop_end = 18;
        g.loop_count = 3;
        g.loop_gate_rank = 64;
        g.attn_res_block_size = 6;
        g.n_relative = 16;
        g.n_relative_extent = 1024;
        g.sliding_window = 1024;
        g.shortconv_l_cache = 4;
        return g;
    }
};

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and this is the first of the two.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

/// One layer's tensors, resolved by NAME.  `get("attn_qkv.weight")` looks up `blk.<layer>.attn_qkv.weight`
/// and returns null if the pack does not have it - a null is information, because a GDN layer has no
/// `attn_q` and a QSA layer has no `attn_qkv`.
///
/// Holds a reference to the table; the table must outlive it.
class LayerView {
public:
    LayerView(const WeightTable& table, int64_t layer) : table_(&table), layer_(layer) {}

    int64_t layer() const { return layer_; }
    std::string name(const char* suffix) const;
    const WeightRef* get(const char* suffix) const { return table_->find(name(suffix)); }

private:
    const WeightTable* table_;
    int64_t layer_;
};

/// Every shape the kernels depend on, asserted for ONE layer.  Returns false and fills `err` with the first
/// mismatch, naming the tensor, what it has and what is required.
///
/// This is deliberately a separate function from `LayerView`: a caller that only wants the pointers should
/// not pay for the checks, and a caller that wants the checks should get ALL of them rather than the ones
/// its own call site happens to touch.
bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err);

/// `check_layer` over every layer, plus the cross-layer properties: exactly 12 QSA layers at the right
/// indices, every GDN layer having the GDN set and no QSA tensor, and vice versa.  Returns the first failure.
bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err);

}  // namespace strata::core
