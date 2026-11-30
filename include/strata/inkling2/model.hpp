// include/strata/inkling2/model.hpp - CPU reference for an inkling2_loop GGUF.
//
// Layout and the loop schedule follow llama.cpp at e18d1b21505423004e48b85403e3c699407e97c1
// (src/models/inkling2.cpp, src/models/inkling2-loop.cpp). This is the contract a GPU or HIP
// expert helper implements next. forward() is the F32 one-token decode. It does not sample,
// run vision, batch a prefill, or decode a quantized expert.
//
// One token visits 24 physical blocks. Blocks [loop.start, loop.end) run loop.count times
// (Mini: [6, 18) x 3). Each visit has its own KV cache and short-conv state (`cache_slot`).
// Later passes share the physical block's weights and restart from the prelude output; pass 0
// and the prelude/coda do not read a cross-pass message.
//
// Expert tensors for physical block P, GGUF dimension 0 fastest:
//   blk.P.ffn_gate_inp.weight       {n_embd, n_expert}          router, F32
//   blk.P.exp_probs_b.bias          {n_expert}                  selection bias, F32, optional
//   blk.P.ffn_gate_up_exps.weight   {n_embd, 2*expert_ffn, n_expert}
//   blk.P.ffn_down_exps.weight      {expert_ffn, n_embd, n_expert}
// Quantized experts may also carry blk.P.ffn_gate_up_exps.scale and blk.P.ffn_down_exps.scale.
// Those are not required. route() reads an F32 router only.
//
// Router, matching llama.cpp build_moe_ffn for sigmoid gating (design 2.4):
//   logit[e] = dot(hidden, column e)                         // bias is not in the dot
//   prob[e]  = sigmoid(logit[e])
//   selection[e] = prob[e] + bias[e]                         // top-k uses this
//   weight = prob[selected] / (sum(prob[selected]) + 1e-20) * expert_weights_scale
// Equal selection scores keep the lower expert index. The weight uses the unbiased sigmoid.
//
// plan_forward routes one caller-supplied hidden at every visit. forward() is the one-token
// decode: embedding, all 48 visits, and the softcapped unpadded logits. Passes after the first
// restart from the prelude output and keep a separate KV and short-conv slot per visit.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata {
namespace inkling2 {

inline constexpr int LOOP_CTRL_Q = 0;
inline constexpr int LOOP_CTRL_K = 1;
inline constexpr int LOOP_CTRL_V = 2;
inline constexpr int LOOP_CTRL_FFN = 3;
inline constexpr int LOOP_CTRL_COUNT = 4;
inline constexpr float EXPERT_WEIGHT_NORM_EPS = 1e-20f;

// Published Inkling 2 Mini text hyperparameters. Widths shrink in a synthetic fixture; the loop
// (24 blocks, core [6, 18), 3 passes, 128 experts, top 8) is the Mini schedule either way.
struct HParams {
    uint32_t block_count = 24;
    uint32_t embedding_length = 2304;
    uint32_t head_count = 24;
    uint32_t head_count_kv = 8;
    uint32_t head_dim = 128;
    uint32_t expert_count = 128;
    uint32_t expert_used_count = 8;
    uint32_t expert_ffn = 1152;
    uint32_t loop_start = 6;
    uint32_t loop_end = 18;
    uint32_t loop_count = 3;
    uint32_t loop_gate_rank = 64;
    bool loop_varying = false;
    uint32_t attn_res_block_size = 6;
    uint32_t relative_length = 16;
    uint32_t relative_extent = 1024;
    uint32_t sliding_window = 1024;
    uint32_t shortconv = 4;
    uint32_t vocab_padded = 201024;
    uint32_t vocab_unpadded = 200058;
    uint32_t context_length = 1048576;
    float rms_eps = 1e-6f;
    float qk_clip = 22.627417f;
    float relative_clip = 8.f;
    float situ_beta = 4.f;
    float situ_linear_beta = 25.f;
    float expert_weights_scale = 8.f;
    float log_scale_floor = 8192.f;
    float log_scale_alpha = 0.1f;
    float final_logit_softcap = 30.f;
    // Empty: the last layer of each attention-residual block is full attention (Mini: 5, 11, 17, 23).
    // Otherwise one byte per physical block, non-zero when that block is sliding-window.
    std::vector<uint8_t> sliding_pattern;

    static HParams mini() { return HParams{}; }
};

inline bool is_swa(const HParams& hp, int layer) {
    if (hp.sliding_pattern.size() == hp.block_count) return hp.sliding_pattern[(size_t) layer] != 0;
    if (hp.attn_res_block_size == 0) return true;
    return (uint32_t) layer % hp.attn_res_block_size != hp.attn_res_block_size - 1;
}

// Cache slots at and above block_count are later passes of the core, folded back onto
// [loop_start, loop_end). Slots below block_count are the physical block of the same index.
inline int layer_phys(const HParams& hp, int cache_slot) {
    if (cache_slot < (int) hp.block_count) return cache_slot;
    const int core = (int) hp.loop_end - (int) hp.loop_start;
    if (core <= 0) return hp.loop_start;
    return (int) hp.loop_start + (cache_slot - (int) hp.block_count) % core;
}

inline int n_visits(const HParams& hp) {
    const int core = (int) hp.loop_end - (int) hp.loop_start;
    if (core < 0 || hp.loop_count == 0) return (int) hp.block_count;
    return (int) hp.block_count + ((int) hp.loop_count - 1) * core;
}

// One execution of one physical block. `pass` is -1 outside the core and 0 .. loop_count-1 inside.
// `message` is set only for core passes after the first.
struct Visit {
    int32_t index = 0;
    int32_t physical = 0;
    int32_t cache_slot = 0;
    int32_t pass = -1;
    int32_t core_index = -1;
    bool in_core = false;
    bool message = false;
    bool sliding_window = false;
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> shape; // GGUF order: dimension 0 varies fastest
};

struct ExpertRoute {
    int32_t expert = 0;
    float logit = 0.f;      // raw dot, before sigmoid and without the selection bias
    float selection = 0.f;  // sigmoid(logit) + bias, the score top-k sorts
    float weight = 0.f;     // normalized unbiased sigmoid, times expert_weights_scale
};

// Weights of one physical block. Pointers address the mapped GGUF and stay valid while Model does.
// A null pointer is a tensor this block does not have (no loop controllers outside the core, no
// attention-residual query on block 0, sliding vs full norms).
struct LayerWeights {
    int physical = 0;
    const TensorInfo* attn_q = nullptr;
    const TensorInfo* attn_k = nullptr;
    const TensorInfo* attn_v = nullptr;
    const TensorInfo* attn_output = nullptr;
    const TensorInfo* attn_gate = nullptr;
    const TensorInfo* attn_norm = nullptr;
    const TensorInfo* attn_q_inp_norm = nullptr;
    const TensorInfo* attn_k_inp_norm = nullptr;
    const TensorInfo* attn_v_inp_norm = nullptr;
    const TensorInfo* attn_q_clip = nullptr;
    const TensorInfo* attn_sink_proj = nullptr;
    const TensorInfo* attn_rel = nullptr;
    const TensorInfo* attn_rel_bias = nullptr;
    const TensorInfo* attn_rel_clip = nullptr;
    const TensorInfo* attn_k_conv = nullptr;
    const TensorInfo* attn_v_conv = nullptr;
    const TensorInfo* attn_k_conv_proj = nullptr;
    const TensorInfo* attn_v_conv_proj = nullptr;
    const TensorInfo* attn_post_conv = nullptr;
    const TensorInfo* attn_res_query = nullptr;
    const TensorInfo* ffn_res_query = nullptr;
    const TensorInfo* ffn_post_conv = nullptr;
    const TensorInfo* ffn_norm = nullptr;
    const TensorInfo* ffn_gate_inp = nullptr;
    const TensorInfo* exp_probs_b = nullptr;
    const TensorInfo* ffn_gate_up_exps = nullptr;
    const TensorInfo* ffn_down_exps = nullptr;
    const TensorInfo* ffn_gate_up_exps_scale = nullptr; // optional quant scale
    const TensorInfo* ffn_down_exps_scale = nullptr;
    const TensorInfo* loop_msg_query = nullptr;
    const TensorInfo* loop_ctrl_down[LOOP_CTRL_COUNT] = {};
    const TensorInfo* loop_ctrl_gain[LOOP_CTRL_COUNT] = {};
    const TensorInfo* loop_ctrl_forget[LOOP_CTRL_COUNT] = {};
};

struct ForwardStep {
    Visit visit;
    std::vector<ExpertRoute> experts;
};

// One sequence of KV cells and short-conv rings, one slot per visit (Mini: 48).
// conv is time-major, oldest frame first: slot * past_frames * conv_channels + frame * conv_channels.
// Channel layout inside a frame is [K | V | attn_post | ffn_post], widths kv_width, kv_width, n_embd, n_embd.
// K and V are appended per position as [head_dim, n_head_kv] with dimension 0 fastest.
// The reference keeps every position and applies the causal / sliding mask. It does not ring-evict.
struct DecodeState {
    int32_t n_slots = 0;
    int32_t past_frames = 0;
    int32_t conv_channels = 0;
    int32_t kv_width = 0;
    std::vector<float> conv;
    std::vector<std::vector<int32_t>> position;
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;

    static DecodeState create(const HParams& hp);
};

// Hidden vector that entered each visit, in execution order, plus the router's pick at that visit.
struct VisitResult {
    Visit visit;
    std::vector<float> input;
    std::vector<ExpertRoute> experts;
};

struct ForwardResult {
    std::vector<float> logits; // vocab_unpadded, after final_logit_softcapping
    std::vector<VisitResult> visits;
};

// Every tensor load_arch_tensors creates for these hyperparameters, in physical-block order.
std::vector<TensorSpec> tensor_catalogue(const HParams& hp);

// Prelude [0, loop_start), then loop_count passes of [loop_start, loop_end), then the coda.
std::vector<Visit> visit_schedule(const HParams& hp);

// `router` is {n_embd, n_expert} with dimension 0 fastest (column e begins at e * n_embd).
// `bias` may be null. `k` is the top-k count.
std::vector<ExpertRoute> route_experts(const float* router, const float* bias, int n_embd, int n_expert, int k,
                                       const float* hidden, float weight_scale);

// situ(g, u) = beta*tanh(g/beta)*sigmoid(g) * (linear_beta*tanh(u/linear_beta)).
// linear_beta <= 0 leaves the up projection unsquashed, as llama.cpp does.
void situ(const float* gate, const float* up, float* dst, int n, float beta, float linear_beta);

// tau = 1 + alpha * log(max(1, (position + 1) / log_scale_floor)). Full-attention Q and R only.
float position_tau(const HParams& hp, int32_t position);

// A parsed inkling2_loop file plus the schedule and F32 router. Throws std::runtime_error on a
// file that is not that architecture, whose loop core is illegal, or whose tensors disagree with
// tensor_catalogue. Quantized expert and attention payloads are accepted; route() still requires
// an F32 router.
class Model {
public:
    Model() = default;
    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    static Model open(const std::string& path);

    const HParams& hparams() const { return hp_; }
    const GgufFile& file() const { return *file_; }
    const std::vector<Visit>& visits() const { return visits_; }

    LayerWeights weights(int physical) const;
    std::vector<ExpertRoute> route(int physical, const float* hidden) const;
    std::vector<ForwardStep> plan_forward(const float* hidden) const;

    // One text token. `state` must come from DecodeState::create(hparams()) and is updated in place.
    // Requires F32 payloads. Quantized experts, vision, and prefill batches are out of this reference.
    ForwardResult forward(int32_t token, int32_t position, DecodeState& state) const;

private:
    std::unique_ptr<GgufFile> file_;
    HParams hp_;
    std::vector<Visit> visits_;
};

} // namespace inkling2
} // namespace strata
