// src/core/inkling2_model.cpp - metadata, tensor catalogue, loop schedule, F32 one-token decode.
#include "strata/inkling2/model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace strata {
namespace inkling2 {
namespace {

std::string blk(int layer, const char* stem, const char* suffix) {
    return "blk." + std::to_string(layer) + "." + stem + "." + suffix;
}

void add_tensor(std::vector<TensorSpec>& out, std::string name, std::vector<uint64_t> shape) {
    out.push_back(TensorSpec{std::move(name), std::move(shape)});
}

const char* ctrl_name(int ctrl) {
    switch (ctrl) {
    case LOOP_CTRL_Q:
        return "q";
    case LOOP_CTRL_K:
        return "k";
    case LOOP_CTRL_V:
        return "v";
    case LOOP_CTRL_FFN:
        return "ffn";
    default:
        return "?";
    }
}

std::string shape_text(const std::vector<uint64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

uint32_t req_u32(const GgufFile& g, const std::string& key) {
    const MetaValue* v = g.get(key);
    if (!v || !v->is_num()) throw std::runtime_error("inkling2_loop: missing " + key);
    return (uint32_t) v->u;
}

float opt_f32(const GgufFile& g, const std::string& key, float fallback) {
    const MetaValue* v = g.get(key);
    if (!v) return fallback;
    if (!v->is_num()) throw std::runtime_error("inkling2_loop: " + key + " is not a number");
    return (float) v->num();
}

HParams read_hparams(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) throw std::runtime_error("inkling2_loop: missing general.architecture");
    if (arch->s != "inkling2_loop")
        throw std::runtime_error("inkling2_loop: architecture is '" + arch->s + "', expected 'inkling2_loop'");

    const std::string p = "inkling2_loop.";
    HParams hp;
    hp.block_count = req_u32(g, p + "block_count");
    hp.embedding_length = req_u32(g, p + "embedding_length");
    hp.head_count = req_u32(g, p + "attention.head_count");
    hp.head_count_kv = req_u32(g, p + "attention.head_count_kv");
    hp.head_dim = req_u32(g, p + "attention.key_length");
    const uint32_t value_length = req_u32(g, p + "attention.value_length");
    hp.expert_count = req_u32(g, p + "expert_count");
    hp.expert_used_count = req_u32(g, p + "expert_used_count");
    hp.expert_ffn = req_u32(g, p + "expert_feed_forward_length");
    hp.loop_start = req_u32(g, p + "loop.start");
    hp.loop_end = req_u32(g, p + "loop.end");
    hp.loop_count = req_u32(g, p + "loop.count");
    hp.loop_gate_rank = req_u32(g, p + "loop.gate_rank");
    hp.attn_res_block_size = req_u32(g, p + "attn_res.block_size");
    hp.relative_length = req_u32(g, p + "attention.relative_length");
    hp.relative_extent = req_u32(g, p + "attention.relative_extent");
    hp.sliding_window = req_u32(g, p + "attention.sliding_window");
    hp.shortconv = req_u32(g, p + "shortconv.l_cache");
    hp.vocab_padded = req_u32(g, p + "vocab_size");
    hp.vocab_unpadded = req_u32(g, p + "vocab_size_unpadded");
    if (const MetaValue* ctx = g.get(p + "context_length")) {
        if (!ctx->is_num()) throw std::runtime_error("inkling2_loop: context_length is not a number");
        hp.context_length = (uint32_t) ctx->u;
    }
    if (const MetaValue* varying = g.get(p + "loop.varying")) {
        if (!varying->is_num()) throw std::runtime_error("inkling2_loop: loop.varying is not a bool");
        hp.loop_varying = varying->u != 0;
    }

    hp.rms_eps = opt_f32(g, p + "attention.layer_norm_rms_epsilon", hp.rms_eps);
    hp.qk_clip = opt_f32(g, p + "attention.qk_clip", hp.qk_clip);
    hp.relative_clip = opt_f32(g, p + "attention.relative_clip", hp.relative_clip);
    hp.situ_beta = opt_f32(g, p + "activation.situ_beta", hp.situ_beta);
    hp.situ_linear_beta = opt_f32(g, p + "activation.situ_linear_beta", hp.situ_linear_beta);
    hp.expert_weights_scale = opt_f32(g, p + "expert_weights_scale", hp.expert_weights_scale);
    hp.log_scale_floor = opt_f32(g, p + "attention.log_scale_floor", hp.log_scale_floor);
    hp.log_scale_alpha = opt_f32(g, p + "attention.log_scale_alpha", hp.log_scale_alpha);
    hp.final_logit_softcap = opt_f32(g, p + "final_logit_softcapping", hp.final_logit_softcap);

    if (const MetaValue* pattern = g.get(p + "attention.sliding_window_pattern")) {
        if (pattern->type != MetaType::ARRAY || pattern->count != hp.block_count ||
            pattern->items.size() != pattern->count)
            throw std::runtime_error("inkling2_loop: attention.sliding_window_pattern must be one bool per block");
        hp.sliding_pattern.resize((size_t) pattern->count);
        for (size_t i = 0; i < pattern->items.size(); ++i) hp.sliding_pattern[i] = pattern->items[i].u ? 1 : 0;
    }

    const uint32_t min_passes = hp.loop_varying ? 1u : 2u;
    if (value_length != hp.head_dim || hp.head_count_kv == 0 || hp.head_count % hp.head_count_kv || hp.head_dim == 0 ||
        hp.expert_count == 0 || hp.expert_used_count == 0 || hp.expert_used_count > hp.expert_count || hp.expert_ffn == 0 ||
        hp.shortconv < 2 || hp.shortconv > 64 || hp.relative_length == 0 || hp.relative_extent == 0 ||
        hp.sliding_window == 0 || hp.attn_res_block_size == 0 || hp.embedding_length == 0 || hp.vocab_padded == 0 ||
        hp.vocab_unpadded == 0 || hp.vocab_unpadded > hp.vocab_padded || hp.loop_count < min_passes ||
        hp.loop_gate_rank == 0 || hp.loop_start == 0 || hp.loop_start >= hp.loop_end || hp.loop_end > hp.block_count ||
        hp.loop_start % hp.attn_res_block_size || hp.loop_end % hp.attn_res_block_size) {
        throw std::runtime_error("inkling2_loop: invalid loop core, attention, or expert dimensions");
    }
    return hp;
}

const TensorInfo* need_f32(const GgufFile& g, const std::string& name, uint64_t n_float) {
    const TensorInfo* t = g.find(name);
    if (!t) throw std::runtime_error("inkling2_loop: missing tensor " + name);
    if (t->type != 0) throw std::runtime_error("inkling2_loop: " + name + " is not F32");
    if (t->elements() != n_float) throw std::runtime_error("inkling2_loop: " + name + " has the wrong length");
    const uint64_t bytes = tensor_payload_bytes(*t);
    const uint64_t payload = g.file_size() - g.data_start();
    if (bytes == 0 || t->offset > payload || bytes > payload - t->offset)
        throw std::runtime_error("inkling2_loop: " + name + " is outside the file");
    return t;
}

} // namespace

std::vector<TensorSpec> tensor_catalogue(const HParams& hp) {
    std::vector<TensorSpec> out;
    const uint64_t d = hp.embedding_length;
    const uint64_t n_head = hp.head_count;
    const uint64_t n_kv = hp.head_count_kv;
    const uint64_t head = hp.head_dim;
    const uint64_t q = head * n_head;
    const uint64_t kv = head * n_kv;
    const uint64_t rel = hp.relative_length;
    const uint64_t conv = hp.shortconv;
    const uint64_t experts = hp.expert_count;
    const uint64_t ffn = hp.expert_ffn;
    const uint64_t rank = hp.loop_gate_rank;
    const uint64_t vocab = hp.vocab_padded;

    add_tensor(out, "token_embd.weight", {d, vocab});
    add_tensor(out, "token_embd_norm.weight", {d});
    add_tensor(out, "output.weight", {d, vocab});
    add_tensor(out, "output_norm.weight", {d});
    add_tensor(out, "output_res_query.weight", {d});

    for (uint32_t i = 0; i < hp.block_count; ++i) {
        const bool swa = is_swa(hp, (int) i);
        const uint64_t extent = swa ? hp.sliding_window : hp.relative_extent;
        add_tensor(out, blk(i, "attn_q", "weight"), {d, q});
        add_tensor(out, blk(i, "attn_k", "weight"), {d, kv});
        add_tensor(out, blk(i, "attn_v", "weight"), {d, kv});
        add_tensor(out, blk(i, "attn_output", "weight"), {q, d});
        add_tensor(out, blk(i, "attn_gate", "weight"), {d, q});
        add_tensor(out, blk(i, "attn_q_clip", "weight"), {head, n_head});
        add_tensor(out, blk(i, "attn_sink_proj", "weight"), {d, n_head});
        add_tensor(out, blk(i, "attn_rel", "weight"), {d, rel * n_head});
        add_tensor(out, blk(i, "attn_rel_bias", "weight"), {rel, extent});
        add_tensor(out, blk(i, "attn_rel_clip", "weight"), {rel, n_head});
        add_tensor(out, blk(i, "attn_k_conv", "weight"), {conv, kv});
        add_tensor(out, blk(i, "attn_v_conv", "weight"), {conv, kv});
        add_tensor(out, blk(i, "attn_post_conv", "weight"), {conv, d});
        add_tensor(out, blk(i, "ffn_post_conv", "weight"), {conv, d});
        if (swa) {
            add_tensor(out, blk(i, "attn_norm", "weight"), {d});
        } else {
            add_tensor(out, blk(i, "attn_q_inp_norm", "weight"), {d});
            add_tensor(out, blk(i, "attn_k_inp_norm", "weight"), {d});
            add_tensor(out, blk(i, "attn_v_inp_norm", "weight"), {d});
            add_tensor(out, blk(i, "attn_k_conv_proj", "weight"), {d, conv * n_kv});
            add_tensor(out, blk(i, "attn_v_conv_proj", "weight"), {d, conv * n_kv});
        }
        if (i > 0) add_tensor(out, blk(i, "attn_res_query", "weight"), {d, swa ? 1ull : 3ull});
        add_tensor(out, blk(i, "ffn_res_query", "weight"), {d});
        add_tensor(out, blk(i, "ffn_norm", "weight"), {d});
        add_tensor(out, blk(i, "ffn_gate_inp", "weight"), {d, experts});
        add_tensor(out, blk(i, "exp_probs_b", "bias"), {experts});
        add_tensor(out, blk(i, "ffn_gate_up_exps", "weight"), {d, 2 * ffn, experts});
        add_tensor(out, blk(i, "ffn_down_exps", "weight"), {ffn, d, experts});
        if (i >= hp.loop_start && i < hp.loop_end) {
            add_tensor(out, blk(i, "loop_msg_query", "weight"), {d, (uint64_t) LOOP_CTRL_COUNT});
            for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
                const std::string stem = std::string("loop_") + ctrl_name(c) + "_ctrl_";
                add_tensor(out, blk(i, (stem + "down").c_str(), "weight"), {2 * d, rank});
                add_tensor(out, blk(i, (stem + "gain").c_str(), "weight"), {rank, d});
                add_tensor(out, blk(i, (stem + "forget").c_str(), "weight"), {rank, d});
            }
        }
    }
    return out;
}

std::vector<Visit> visit_schedule(const HParams& hp) {
    std::vector<Visit> out;
    out.reserve((size_t) n_visits(hp));
    const int core = (int) hp.loop_end - (int) hp.loop_start;
    auto push = [&](int physical, int cache_slot, int pass, bool in_core, bool message) {
        Visit v;
        v.index = (int32_t) out.size();
        v.physical = physical;
        v.cache_slot = cache_slot;
        v.pass = pass;
        v.core_index = in_core ? physical - (int) hp.loop_start : -1;
        v.in_core = in_core;
        v.message = message;
        v.sliding_window = is_swa(hp, physical);
        out.push_back(v);
    };
    for (int il = 0; il < (int) hp.loop_start; ++il) push(il, il, -1, false, false);
    for (int pass = 0; pass < (int) hp.loop_count; ++pass) {
        for (int ip = (int) hp.loop_start; ip < (int) hp.loop_end; ++ip) {
            const int slot = pass == 0 ? ip : (int) hp.block_count + (pass - 1) * core + (ip - (int) hp.loop_start);
            push(ip, slot, pass, true, pass > 0);
        }
    }
    for (int il = (int) hp.loop_end; il < (int) hp.block_count; ++il) push(il, il, -1, false, false);
    return out;
}

namespace {
float sigmoid(float x) {
    if (x >= 0.f) {
        const float z = std::exp(-x);
        return 1.f / (1.f + z);
    }
    const float z = std::exp(x);
    return z / (1.f + z);
}
} // namespace

std::vector<ExpertRoute> route_experts(const float* router, const float* bias, int n_embd, int n_expert, int k,
                                       const float* hidden, float weight_scale) {
    if (!router || !hidden || n_embd <= 0 || n_expert <= 0 || k <= 0 || k > n_expert)
        throw std::runtime_error("inkling2_loop: route_experts needs a router, a hidden vector, and 0 < k <= experts");
    std::vector<float> logit((size_t) n_expert);
    std::vector<float> selection((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        const float* col = router + (size_t) e * (size_t) n_embd;
        float dot = 0.f;
        for (int d = 0; d < n_embd; ++d) dot += hidden[d] * col[d];
        logit[(size_t) e] = dot;
        selection[(size_t) e] = sigmoid(dot) + (bias ? bias[e] : 0.f);
    }
    std::vector<int> order((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) order[(size_t) e] = e;
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
        const float xa = selection[(size_t) a];
        const float xb = selection[(size_t) b];
        if (xa != xb) return xa > xb;
        return a < b;
    });

    std::vector<float> sig((size_t) k);
    float sum = 0.f;
    for (int i = 0; i < k; ++i) {
        sig[(size_t) i] = sigmoid(logit[(size_t) order[(size_t) i]]);
        sum += sig[(size_t) i];
    }
    const float denom = sum + EXPERT_WEIGHT_NORM_EPS;
    std::vector<ExpertRoute> picked((size_t) k);
    for (int i = 0; i < k; ++i) {
        const int e = order[(size_t) i];
        picked[(size_t) i].expert = e;
        picked[(size_t) i].logit = logit[(size_t) e];
        picked[(size_t) i].selection = selection[(size_t) e];
        picked[(size_t) i].weight = sig[(size_t) i] / denom * weight_scale;
    }
    return picked;
}

void situ(const float* gate, const float* up, float* dst, int n, float beta, float linear_beta) {
    if (!gate || !up || !dst || n <= 0 || !(beta > 0.f))
        throw std::runtime_error("inkling2_loop: situ needs a positive beta and n elements");
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        float u = up[i];
        const float act = beta * std::tanh(g / beta) * sigmoid(g);
        if (linear_beta > 0.f) u = linear_beta * std::tanh(u / linear_beta);
        dst[i] = act * u;
    }
}

float position_tau(const HParams& hp, int32_t position) {
    if (position < 0 || !(hp.log_scale_floor > 0.f))
        throw std::runtime_error("inkling2_loop: tau needs a non-negative position and a positive log-scale floor");
    const float ratio = ((float) position + 1.f) / hp.log_scale_floor;
    const float clipped = ratio > 1.f ? ratio : 1.f;
    return 1.f + hp.log_scale_alpha * std::log(clipped);
}

Model Model::open(const std::string& path) {
    Model m;
    m.file_ = std::make_unique<GgufFile>(path);
    m.hp_ = read_hparams(*m.file_);
    const std::vector<TensorSpec> catalogue = tensor_catalogue(m.hp_);
    for (const TensorSpec& spec : catalogue) {
        const TensorInfo* t = m.file_->find(spec.name);
        if (!t) throw std::runtime_error("inkling2_loop: missing tensor " + spec.name);
        if (t->shape != spec.shape)
            throw std::runtime_error("inkling2_loop: " + spec.name + " shape is " + shape_text(t->shape) +
                                     ", expected " + shape_text(spec.shape));
    }
    m.visits_ = visit_schedule(m.hp_);
    return m;
}

LayerWeights Model::weights(int physical) const {
    if (physical < 0 || physical >= (int) hp_.block_count)
        throw std::runtime_error("inkling2_loop: physical block out of range");
    const GgufFile& g = *file_;
    LayerWeights w;
    w.physical = physical;
    auto take = [&](const char* stem, const char* suffix) -> const TensorInfo* {
        return g.find(blk(physical, stem, suffix));
    };
    w.attn_q = take("attn_q", "weight");
    w.attn_k = take("attn_k", "weight");
    w.attn_v = take("attn_v", "weight");
    w.attn_output = take("attn_output", "weight");
    w.attn_gate = take("attn_gate", "weight");
    w.attn_norm = take("attn_norm", "weight");
    w.attn_q_inp_norm = take("attn_q_inp_norm", "weight");
    w.attn_k_inp_norm = take("attn_k_inp_norm", "weight");
    w.attn_v_inp_norm = take("attn_v_inp_norm", "weight");
    w.attn_q_clip = take("attn_q_clip", "weight");
    w.attn_sink_proj = take("attn_sink_proj", "weight");
    w.attn_rel = take("attn_rel", "weight");
    w.attn_rel_bias = take("attn_rel_bias", "weight");
    w.attn_rel_clip = take("attn_rel_clip", "weight");
    w.attn_k_conv = take("attn_k_conv", "weight");
    w.attn_v_conv = take("attn_v_conv", "weight");
    w.attn_k_conv_proj = take("attn_k_conv_proj", "weight");
    w.attn_v_conv_proj = take("attn_v_conv_proj", "weight");
    w.attn_post_conv = take("attn_post_conv", "weight");
    w.attn_res_query = take("attn_res_query", "weight");
    w.ffn_res_query = take("ffn_res_query", "weight");
    w.ffn_post_conv = take("ffn_post_conv", "weight");
    w.ffn_norm = take("ffn_norm", "weight");
    w.ffn_gate_inp = take("ffn_gate_inp", "weight");
    w.exp_probs_b = take("exp_probs_b", "bias");
    w.ffn_gate_up_exps = take("ffn_gate_up_exps", "weight");
    w.ffn_down_exps = take("ffn_down_exps", "weight");
    w.ffn_gate_up_exps_scale = g.find(blk(physical, "ffn_gate_up_exps", "scale"));
    w.ffn_down_exps_scale = g.find(blk(physical, "ffn_down_exps", "scale"));
    if (physical >= (int) hp_.loop_start && physical < (int) hp_.loop_end) {
        w.loop_msg_query = take("loop_msg_query", "weight");
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            const std::string stem = std::string("loop_") + ctrl_name(c) + "_ctrl_";
            w.loop_ctrl_down[c] = g.find(blk(physical, (stem + "down").c_str(), "weight"));
            w.loop_ctrl_gain[c] = g.find(blk(physical, (stem + "gain").c_str(), "weight"));
            w.loop_ctrl_forget[c] = g.find(blk(physical, (stem + "forget").c_str(), "weight"));
        }
    }
    return w;
}

std::vector<ExpertRoute> Model::route(int physical, const float* hidden) const {
    if (!hidden) throw std::runtime_error("inkling2_loop: route needs a hidden vector");
    const std::string router_name = blk(physical, "ffn_gate_inp", "weight");
    const TensorInfo* router = need_f32(*file_, router_name, (uint64_t) hp_.embedding_length * hp_.expert_count);
    const float* bias = nullptr;
    const std::string bias_name = blk(physical, "exp_probs_b", "bias");
    if (const TensorInfo* b = file_->find(bias_name)) {
        need_f32(*file_, bias_name, hp_.expert_count);
        bias = reinterpret_cast<const float*>(file_->tensor_data(*b));
    }
    return route_experts(reinterpret_cast<const float*>(file_->tensor_data(*router)), bias, (int) hp_.embedding_length,
                         (int) hp_.expert_count, (int) hp_.expert_used_count, hidden, hp_.expert_weights_scale);
}

std::vector<ForwardStep> Model::plan_forward(const float* hidden) const {
    std::vector<ForwardStep> steps;
    steps.reserve(visits_.size());
    for (const Visit& visit : visits_) {
        ForwardStep step;
        step.visit = visit;
        step.experts = route(visit.physical, hidden);
        steps.push_back(std::move(step));
    }
    return steps;
}

namespace {

void gemv(const float* w, const float* x, float* y, int in, int out) {
    for (int o = 0; o < out; ++o) {
        const float* col = w + (size_t) o * (size_t) in;
        float sum = 0.f;
        for (int i = 0; i < in; ++i) sum += x[i] * col[i];
        y[o] = sum;
    }
}

void rms_inplace(float* x, const float* gamma, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) x[i] * (double) x[i];
    const float scale = 1.f / std::sqrt((float) (sum / (double) n) + eps);
    for (int i = 0; i < n; ++i) x[i] *= scale * (gamma ? gamma[i] : 1.f);
}

const float* f32_of(const GgufFile& g, const TensorInfo* t, const std::string& name, uint64_t n_float) {
    if (!t) throw std::runtime_error("inkling2_loop: missing tensor " + name);
    if (t->type != 0) throw std::runtime_error("inkling2_loop: " + name + " is not F32");
    if (t->elements() != n_float) throw std::runtime_error("inkling2_loop: " + name + " has the wrong length");
    const uint64_t bytes = tensor_payload_bytes(*t);
    const uint64_t payload = g.file_size() - g.data_start();
    if (bytes == 0 || t->offset > payload || bytes > payload - t->offset)
        throw std::runtime_error("inkling2_loop: " + name + " is outside the file");
    return reinterpret_cast<const float*>(g.tensor_data(*t));
}

void clip_heads(float* x, const float* scale, int n_head, int dim, float threshold) {
    for (int h = 0; h < n_head; ++h) {
        float* row = x + (size_t) h * (size_t) dim;
        const float* sc = scale ? scale + (size_t) h * (size_t) dim : nullptr;
        double ss = 0.0;
        for (int d = 0; d < dim; ++d) {
            const float v = row[d] * (sc ? sc[d] : 1.f);
            row[d] = v;
            ss += (double) v * (double) v;
        }
        const float norm = std::sqrt((float) ss);
        const float factor = norm > threshold ? threshold / norm : 1.f;
        for (int d = 0; d < dim; ++d) row[d] *= factor;
    }
}

std::vector<std::vector<float>> mix_depth(const std::vector<std::vector<float>>& blocks, const std::vector<float>& cur,
                                          const float* query, int n_queries, int n, float eps) {
    std::vector<std::vector<float>> states;
    states.reserve(blocks.size() + 1);
    for (int i = (int) blocks.size() - 1; i >= 0; --i) {
        std::vector<float> s = blocks[(size_t) i];
        rms_inplace(s.data(), nullptr, n, eps);
        states.push_back(std::move(s));
    }
    std::vector<float> now = cur;
    rms_inplace(now.data(), nullptr, n, eps);
    states.push_back(std::move(now));

    const int n_states = (int) states.size();
    const float inv_sqrt = 1.f / std::sqrt((float) n);
    std::vector<std::vector<float>> out((size_t) n_queries, std::vector<float>((size_t) n, 0.f));
    for (int q = 0; q < n_queries; ++q) {
        const float* qq = query + (size_t) q * (size_t) n;
        std::vector<float> score((size_t) n_states);
        float m = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < n_states; ++s) {
            float dot = 0.f;
            for (int d = 0; d < n; ++d) dot += states[(size_t) s][(size_t) d] * qq[d];
            score[(size_t) s] = dot * inv_sqrt;
            m = std::max(m, score[(size_t) s]);
        }
        float sum = 0.f;
        for (int s = 0; s < n_states; ++s) {
            score[(size_t) s] = std::exp(score[(size_t) s] - m);
            sum += score[(size_t) s];
        }
        for (int d = 0; d < n; ++d) {
            float acc = 0.f;
            for (int s = 0; s < n_states; ++s) acc += score[(size_t) s] / sum * states[(size_t) s][(size_t) d];
            out[(size_t) q][(size_t) d] = acc;
        }
    }
    return out;
}

std::vector<float> control_mix(const std::vector<float>& cur, const std::vector<float>& message, const float* down,
                               const float* gain_w, const float* forget_w, int n, int rank, float eps) {
    std::vector<float> norm_cur = cur;
    std::vector<float> norm_msg = message;
    rms_inplace(norm_cur.data(), nullptr, n, eps);
    rms_inplace(norm_msg.data(), nullptr, n, eps);
    std::vector<float> gate_in((size_t) 2 * n);
    std::copy(norm_cur.begin(), norm_cur.end(), gate_in.begin());
    std::copy(norm_msg.begin(), norm_msg.end(), gate_in.begin() + n);
    std::vector<float> g((size_t) rank), gain((size_t) n), forget((size_t) n), out((size_t) n);
    gemv(down, gate_in.data(), g.data(), 2 * n, rank);
    gemv(gain_w, g.data(), gain.data(), rank, n);
    gemv(forget_w, g.data(), forget.data(), rank, n);
    for (int i = 0; i < n; ++i) {
        const float gv = std::tanh(gain[(size_t) i]);
        const float fv = std::tanh(forget[(size_t) i]);
        out[(size_t) i] = (1.f - fv) * cur[(size_t) i] + gv * message[(size_t) i];
    }
    return out;
}

std::vector<float> convolve(const std::vector<float>& cur, const float* weight, const float* dynamic, DecodeState& state,
                            int slot, int offset, int channels, int n_conv, int n_heads) {
    const int past = state.past_frames;
    if (past != n_conv - 1 || channels <= 0 || (int) cur.size() != channels)
        throw std::runtime_error("inkling2_loop: short-conv width does not match the decode state");
    const size_t frame = (size_t) state.conv_channels;
    float* hist = state.conv.data() + ((size_t) slot * (size_t) past) * frame;

    std::vector<float> window((size_t) n_conv * (size_t) channels);
    for (int t = 0; t < past; ++t) {
        const float* src = hist + (size_t) t * frame + (size_t) offset;
        std::copy(src, src + channels, window.begin() + (size_t) t * (size_t) channels);
    }
    std::copy(cur.begin(), cur.end(), window.begin() + (size_t) past * (size_t) channels);

    std::vector<float> conv((size_t) channels, 0.f);
    for (int c = 0; c < channels; ++c) {
        const float* taps = weight + (size_t) c * (size_t) n_conv;
        float sum = 0.f;
        for (int lag = 0; lag < n_conv; ++lag) sum += window[(size_t) lag * (size_t) channels + (size_t) c] * taps[lag];
        conv[(size_t) c] = sum;
    }
    if (dynamic) {
        if (n_heads <= 0 || channels % n_heads != 0)
            throw std::runtime_error("inkling2_loop: dynamic short-conv heads do not divide the channels");
        const int head = channels / n_heads;
        for (int lag = 0; lag < n_conv; ++lag) {
            const int frame_i = n_conv - 1 - lag;
            for (int h = 0; h < n_heads; ++h) {
                const float tap = dynamic[(size_t) lag + (size_t) h * (size_t) n_conv];
                for (int d = 0; d < head; ++d) {
                    const int c = h * head + d;
                    conv[(size_t) c] += tap * window[(size_t) frame_i * (size_t) channels + (size_t) c];
                }
            }
        }
    }
    const float denom = std::sqrt(((dynamic ? 2.f : 1.f) * (float) n_conv) + 1.f);
    std::vector<float> out((size_t) channels);
    for (int c = 0; c < channels; ++c) out[(size_t) c] = (cur[(size_t) c] + conv[(size_t) c]) / denom;

    for (int t = 0; t < past - 1; ++t) {
        float* dst = hist + (size_t) t * frame + (size_t) offset;
        const float* src = hist + (size_t) (t + 1) * frame + (size_t) offset;
        std::copy(src, src + channels, dst);
    }
    if (past > 0) {
        float* dst = hist + (size_t) (past - 1) * frame + (size_t) offset;
        std::copy(cur.begin(), cur.end(), dst);
    }
    return out;
}

struct LayerDone {
    std::vector<float> hidden;
    std::vector<ExpertRoute> experts;
};

LayerDone eval_layer(const GgufFile& file, const HParams& hp, const LayerWeights& w, const Visit& visit,
                     std::vector<float> cur, std::vector<std::vector<float>>& blocks,
                     const std::vector<std::vector<float>>* bank, const std::vector<float>* bank_out, DecodeState& state,
                     int32_t position, float tau) {
    const int n = (int) hp.embedding_length;
    const int n_head = (int) hp.head_count;
    const int n_kv = (int) hp.head_count_kv;
    const int head = (int) hp.head_dim;
    const int q_dim = head * n_head;
    const int kv_dim = head * n_kv;
    const int n_rel = (int) hp.relative_length;
    const int n_conv = (int) hp.shortconv;
    const int ffn = (int) hp.expert_ffn;
    const int n_expert = (int) hp.expert_count;
    const int rank = (int) hp.loop_gate_rank;
    const float eps = hp.rms_eps;
    const bool swa = visit.sliding_window;
    const int slot = visit.cache_slot;
    const int phys = visit.physical;
    if ((int) cur.size() != n || slot < 0 || slot >= state.n_slots || n_kv == 0 || n_head % n_kv)
        throw std::runtime_error("inkling2_loop: layer width or cache slot is invalid");

    auto coeff = [&](const TensorInfo* t, const char* stem, const char* suffix, uint64_t count) {
        return f32_of(file, t, blk(phys, stem, suffix), count);
    };

    const std::vector<float> inp_sa = cur;
    std::vector<float> in[3] = {cur, cur, cur};
    if (w.attn_res_query) {
        const int nq = swa ? 1 : 3;
        const auto mixed = mix_depth(blocks, cur, coeff(w.attn_res_query, "attn_res_query", "weight", (uint64_t) n * (uint64_t) nq),
                                     nq, n, eps);
        for (int j = 0; j < 3; ++j) in[j] = mixed[(size_t) (swa ? 0 : j)];
    }

    std::vector<std::vector<float>> messages;
    if (visit.message) {
        if (!bank || !bank_out || !w.loop_msg_query)
            throw std::runtime_error("inkling2_loop: a later loop pass has no message bank");
        messages = mix_depth(*bank, *bank_out,
                             coeff(w.loop_msg_query, "loop_msg_query", "weight", (uint64_t) n * (uint64_t) LOOP_CTRL_COUNT),
                             LOOP_CTRL_COUNT, n, eps);
        for (int j = 0; j < 3; ++j) {
            const std::string stem = std::string("loop_") + ctrl_name(j) + "_ctrl_";
            in[j] = control_mix(in[j], messages[(size_t) j],
                                coeff(w.loop_ctrl_down[j], (stem + "down").c_str(), "weight", (uint64_t) 2 * n * (uint64_t) rank),
                                coeff(w.loop_ctrl_gain[j], (stem + "gain").c_str(), "weight", (uint64_t) rank * (uint64_t) n),
                                coeff(w.loop_ctrl_forget[j], (stem + "forget").c_str(), "weight", (uint64_t) rank * (uint64_t) n),
                                n, rank, eps);
        }
    }

    if (swa && visit.message) {
        const float* gamma = coeff(w.attn_norm, "attn_norm", "weight", (uint64_t) n);
        for (int j = 0; j < 3; ++j) rms_inplace(in[j].data(), gamma, n, eps);
    } else if (swa) {
        rms_inplace(in[0].data(), coeff(w.attn_norm, "attn_norm", "weight", (uint64_t) n), n, eps);
        in[1] = in[2] = in[0];
    } else {
        rms_inplace(in[0].data(), coeff(w.attn_q_inp_norm, "attn_q_inp_norm", "weight", (uint64_t) n), n, eps);
        rms_inplace(in[1].data(), coeff(w.attn_k_inp_norm, "attn_k_inp_norm", "weight", (uint64_t) n), n, eps);
        rms_inplace(in[2].data(), coeff(w.attn_v_inp_norm, "attn_v_inp_norm", "weight", (uint64_t) n), n, eps);
    }

    std::vector<float> Q((size_t) q_dim), K((size_t) kv_dim), V((size_t) kv_dim), R((size_t) n_rel * (size_t) n_head);
    gemv(coeff(w.attn_q, "attn_q", "weight", (uint64_t) n * (uint64_t) q_dim), in[0].data(), Q.data(), n, q_dim);
    gemv(coeff(w.attn_k, "attn_k", "weight", (uint64_t) n * (uint64_t) kv_dim), in[1].data(), K.data(), n, kv_dim);
    gemv(coeff(w.attn_v, "attn_v", "weight", (uint64_t) n * (uint64_t) kv_dim), in[2].data(), V.data(), n, kv_dim);
    gemv(coeff(w.attn_rel, "attn_rel", "weight", (uint64_t) n * (uint64_t) n_rel * (uint64_t) n_head), in[0].data(), R.data(), n,
         n_rel * n_head);

    const float* dyn_k = nullptr;
    const float* dyn_v = nullptr;
    std::vector<float> dyn_k_buf, dyn_v_buf;
    if (!swa) {
        const int n_tap = n_conv * n_kv;
        dyn_k_buf.resize((size_t) n_tap);
        dyn_v_buf.resize((size_t) n_tap);
        gemv(coeff(w.attn_k_conv_proj, "attn_k_conv_proj", "weight", (uint64_t) n * (uint64_t) n_tap), in[1].data(),
             dyn_k_buf.data(), n, n_tap);
        gemv(coeff(w.attn_v_conv_proj, "attn_v_conv_proj", "weight", (uint64_t) n * (uint64_t) n_tap), in[2].data(),
             dyn_v_buf.data(), n, n_tap);
        dyn_k = dyn_k_buf.data();
        dyn_v = dyn_v_buf.data();
    }
    K = convolve(K, coeff(w.attn_k_conv, "attn_k_conv", "weight", (uint64_t) n_conv * (uint64_t) kv_dim), dyn_k, state, slot, 0,
                 kv_dim, n_conv, swa ? 0 : n_kv);
    V = convolve(V, coeff(w.attn_v_conv, "attn_v_conv", "weight", (uint64_t) n_conv * (uint64_t) kv_dim), dyn_v, state, slot,
                 kv_dim, kv_dim, n_conv, swa ? 0 : n_kv);

    clip_heads(Q.data(), coeff(w.attn_q_clip, "attn_q_clip", "weight", (uint64_t) head * (uint64_t) n_head), n_head, head,
               hp.qk_clip);
    clip_heads(K.data(), nullptr, n_kv, head, hp.qk_clip);
    for (int h = 0; h < n_kv; ++h) rms_inplace(V.data() + (size_t) h * (size_t) head, nullptr, head, eps);
    clip_heads(R.data(), coeff(w.attn_rel_clip, "attn_rel_clip", "weight", (uint64_t) n_rel * (uint64_t) n_head), n_head, n_rel,
               hp.relative_clip);
    if (!swa) {
        for (float& v : Q) v *= tau;
        for (float& v : R) v *= tau;
    }

    std::vector<float> sinks((size_t) n_head);
    gemv(coeff(w.attn_sink_proj, "attn_sink_proj", "weight", (uint64_t) n * (uint64_t) n_head), in[0].data(), sinks.data(), n,
         n_head);

    state.k[(size_t) slot].insert(state.k[(size_t) slot].end(), K.begin(), K.end());
    state.v[(size_t) slot].insert(state.v[(size_t) slot].end(), V.begin(), V.end());
    state.position[(size_t) slot].push_back(position);

    if (!w.attn_rel_bias || w.attn_rel_bias->shape.size() != 2)
        throw std::runtime_error("inkling2_loop: attn_rel_bias is missing");
    const int extent = (int) w.attn_rel_bias->shape[1];
    const float* bias = coeff(w.attn_rel_bias, "attn_rel_bias", "weight", (uint64_t) n_rel * (uint64_t) extent);
    const int group = n_head / n_kv;
    const float kq_scale = 1.f / std::sqrt((float) head);
    const int n_past = (int) state.position[(size_t) slot].size();
    std::vector<float> attn((size_t) q_dim, 0.f);
    for (int h = 0; h < n_head; ++h) {
        const int kv_h = h / group;
        const float* qh = Q.data() + (size_t) h * (size_t) head;
        std::vector<float> logits;
        std::vector<int> which;
        float m = 0.f;
        for (int j = 0; j < n_past; ++j) {
            const int32_t key_pos = state.position[(size_t) slot][(size_t) j];
            if (key_pos > position) continue;
            if (swa && position - key_pos >= (int32_t) hp.sliding_window) continue;
            const float* kh = state.k[(size_t) slot].data() + (size_t) j * (size_t) kv_dim + (size_t) kv_h * (size_t) head;
            float dot = 0.f;
            for (int d = 0; d < head; ++d) dot += qh[d] * kh[d];
            const int dist = (int) (position - key_pos);
            const int col = dist < extent ? dist : extent;
            float rel = 0.f;
            if (col < extent) {
                const float* column = bias + (size_t) col * (size_t) n_rel;
                const float* rh = R.data() + (size_t) h * (size_t) n_rel;
                for (int i = 0; i < n_rel; ++i) rel += column[i] * rh[i];
            }
            const float logit = dot * kq_scale + rel - sinks[(size_t) h];
            logits.push_back(logit);
            which.push_back(j);
            m = std::max(m, logit);
        }
        float denom = std::exp(0.f - m);
        std::vector<float> ez(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            ez[i] = std::exp(logits[i] - m);
            denom += ez[i];
        }
        float* ah = attn.data() + (size_t) h * (size_t) head;
        for (size_t i = 0; i < which.size(); ++i) {
            const float p = ez[i] / denom;
            const float* vh = state.v[(size_t) slot].data() + (size_t) which[(size_t) i] * (size_t) kv_dim +
                              (size_t) kv_h * (size_t) head;
            for (int d = 0; d < head; ++d) ah[d] += p * vh[d];
        }
    }

    std::vector<float> gate((size_t) q_dim);
    gemv(coeff(w.attn_gate, "attn_gate", "weight", (uint64_t) n * (uint64_t) q_dim), in[0].data(), gate.data(), n, q_dim);
    for (int i = 0; i < q_dim; ++i) attn[(size_t) i] *= sigmoid(gate[(size_t) i]);
    std::vector<float> projected((size_t) n);
    gemv(coeff(w.attn_output, "attn_output", "weight", (uint64_t) q_dim * (uint64_t) n), attn.data(), projected.data(), q_dim, n);
    projected = convolve(projected, coeff(w.attn_post_conv, "attn_post_conv", "weight", (uint64_t) n_conv * (uint64_t) n), nullptr,
                         state, slot, 2 * kv_dim, n, n_conv, 0);

    if (phys % (int) hp.attn_res_block_size == 0) {
        blocks.push_back(inp_sa);
        cur = projected;
    } else {
        for (int i = 0; i < n; ++i) cur[(size_t) i] = inp_sa[(size_t) i] + projected[(size_t) i];
    }

    const std::vector<float> ffn_inp = cur;
    std::vector<float> ffn_h = mix_depth(blocks, cur, coeff(w.ffn_res_query, "ffn_res_query", "weight", (uint64_t) n), 1, n, eps)[0];
    if (visit.message) {
        const std::string stem = std::string("loop_") + ctrl_name(LOOP_CTRL_FFN) + "_ctrl_";
        ffn_h = control_mix(ffn_h, messages[(size_t) LOOP_CTRL_FFN],
                            coeff(w.loop_ctrl_down[LOOP_CTRL_FFN], (stem + "down").c_str(), "weight", (uint64_t) 2 * n * (uint64_t) rank),
                            coeff(w.loop_ctrl_gain[LOOP_CTRL_FFN], (stem + "gain").c_str(), "weight", (uint64_t) rank * (uint64_t) n),
                            coeff(w.loop_ctrl_forget[LOOP_CTRL_FFN], (stem + "forget").c_str(), "weight", (uint64_t) rank * (uint64_t) n),
                            n, rank, eps);
    }
    rms_inplace(ffn_h.data(), coeff(w.ffn_norm, "ffn_norm", "weight", (uint64_t) n), n, eps);

    const float* bias_e = w.exp_probs_b ? coeff(w.exp_probs_b, "exp_probs_b", "bias", (uint64_t) n_expert) : nullptr;
    LayerDone done;
    done.experts = route_experts(coeff(w.ffn_gate_inp, "ffn_gate_inp", "weight", (uint64_t) n * (uint64_t) n_expert), bias_e, n,
                                 n_expert, (int) hp.expert_used_count, ffn_h.data(), hp.expert_weights_scale);
    const float* gate_up = coeff(w.ffn_gate_up_exps, "ffn_gate_up_exps", "weight",
                                 (uint64_t) n * (uint64_t) (2 * ffn) * (uint64_t) n_expert);
    const float* down = coeff(w.ffn_down_exps, "ffn_down_exps", "weight", (uint64_t) ffn * (uint64_t) n * (uint64_t) n_expert);
    auto scale_of = [&](const TensorInfo* t, const char* stem, int expert) {
        if (!t) return 1.f;
        const float* s = f32_of(file, t, blk(phys, stem, "scale"), (uint64_t) n_expert);
        return s[expert];
    };
    std::vector<float> moe((size_t) n, 0.f);
    for (const ExpertRoute& r : done.experts) {
        std::vector<float> both((size_t) 2 * ffn);
        gemv(gate_up + (size_t) r.expert * (size_t) n * (size_t) (2 * ffn), ffn_h.data(), both.data(), n, 2 * ffn);
        const float up_scale = scale_of(w.ffn_gate_up_exps_scale, "ffn_gate_up_exps", r.expert);
        for (float& v : both) v *= up_scale;
        std::vector<float> activated((size_t) ffn);
        situ(both.data(), both.data() + ffn, activated.data(), ffn, hp.situ_beta, hp.situ_linear_beta);
        std::vector<float> y((size_t) n);
        gemv(down + (size_t) r.expert * (size_t) ffn * (size_t) n, activated.data(), y.data(), ffn, n);
        const float down_scale = scale_of(w.ffn_down_exps_scale, "ffn_down_exps", r.expert);
        for (int i = 0; i < n; ++i) moe[(size_t) i] += r.weight * y[(size_t) i] * down_scale;
    }
    moe = convolve(moe, coeff(w.ffn_post_conv, "ffn_post_conv", "weight", (uint64_t) n_conv * (uint64_t) n), nullptr, state, slot,
                   2 * kv_dim + n, n, n_conv, 0);
    for (int i = 0; i < n; ++i) cur[(size_t) i] = ffn_inp[(size_t) i] + moe[(size_t) i];
    done.hidden = std::move(cur);
    return done;
}

} // namespace

DecodeState DecodeState::create(const HParams& hp) {
    if (hp.shortconv < 2 || hp.embedding_length == 0 || hp.head_count_kv == 0 || hp.head_dim == 0 || hp.block_count == 0)
        throw std::runtime_error("inkling2_loop: DecodeState needs the short-conv and attention widths");
    DecodeState s;
    s.n_slots = n_visits(hp);
    s.past_frames = (int) hp.shortconv - 1;
    s.kv_width = (int) hp.head_count_kv * (int) hp.head_dim;
    s.conv_channels = 2 * s.kv_width + 2 * (int) hp.embedding_length;
    if (s.n_slots <= 0 || s.past_frames <= 0 || s.conv_channels <= 0)
        throw std::runtime_error("inkling2_loop: DecodeState has no slots");
    s.conv.assign((size_t) s.n_slots * (size_t) s.past_frames * (size_t) s.conv_channels, 0.f);
    s.position.resize((size_t) s.n_slots);
    s.k.resize((size_t) s.n_slots);
    s.v.resize((size_t) s.n_slots);
    return s;
}

ForwardResult Model::forward(int32_t token, int32_t position, DecodeState& state) const {
    if (token < 0 || (uint32_t) token >= hp_.vocab_padded)
        throw std::runtime_error("inkling2_loop: token is outside the padded vocabulary");
    if (position < 0 || (hp_.context_length && (uint32_t) position >= hp_.context_length))
        throw std::runtime_error("inkling2_loop: position is outside the context");
    const int kv_width = (int) hp_.head_count_kv * (int) hp_.head_dim;
    if (state.n_slots != (int) visits_.size() || state.kv_width != kv_width || state.past_frames != (int) hp_.shortconv - 1 ||
        state.conv_channels != 2 * kv_width + 2 * (int) hp_.embedding_length)
        throw std::runtime_error("inkling2_loop: decode state was not created for this model");

    const int n = (int) hp_.embedding_length;
    const GgufFile& file = *file_;
    std::vector<float> cur((size_t) n);
    const float* emb = f32_of(file, file.find("token_embd.weight"), "token_embd.weight", (uint64_t) n * hp_.vocab_padded);
    std::copy(emb + (size_t) token * (size_t) n, emb + ((size_t) token + 1) * (size_t) n, cur.begin());
    rms_inplace(cur.data(), f32_of(file, file.find("token_embd_norm.weight"), "token_embd_norm.weight", (uint64_t) n), n,
                hp_.rms_eps);

    const float tau = position_tau(hp_, position);
    std::vector<std::vector<float>> blocks;
    std::vector<float> prelude;
    std::vector<std::vector<float>> prelude_blocks;
    std::vector<std::vector<float>> bank;
    std::vector<float> bank_out;
    int seen_pass = -999;
    ForwardResult result;
    result.visits.reserve(visits_.size());

    for (const Visit& visit : visits_) {
        const std::vector<std::vector<float>>* use_bank = nullptr;
        const std::vector<float>* use_out = nullptr;
        if (visit.in_core && seen_pass == -999) {
            prelude = cur;
            prelude_blocks = blocks;
        }
        if (visit.in_core && visit.pass != seen_pass) {
            if (visit.pass > 0) {
                const size_t begin = prelude_blocks.size() + 1;
                bank.clear();
                if (begin < blocks.size()) bank.assign(blocks.begin() + (std::ptrdiff_t) begin, blocks.end());
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks;
            }
            seen_pass = visit.pass;
            if (visit.pass > 0) {
                use_bank = &bank;
                use_out = &bank_out;
            }
        } else if (visit.in_core && visit.pass > 0) {
            use_bank = &bank;
            use_out = &bank_out;
        }

        VisitResult step;
        step.visit = visit;
        step.input = cur;
        LayerDone done = eval_layer(file, hp_, weights(visit.physical), visit, cur, blocks, use_bank, use_out, state, position, tau);
        step.experts = std::move(done.experts);
        cur = std::move(done.hidden);
        result.visits.push_back(std::move(step));
    }

    std::vector<float> mixed =
        mix_depth(blocks, cur, f32_of(file, file.find("output_res_query.weight"), "output_res_query.weight", (uint64_t) n), 1, n,
                  hp_.rms_eps)[0];
    rms_inplace(mixed.data(), f32_of(file, file.find("output_norm.weight"), "output_norm.weight", (uint64_t) n), n, hp_.rms_eps);
    result.logits.assign((size_t) hp_.vocab_padded, 0.f);
    gemv(f32_of(file, file.find("output.weight"), "output.weight", (uint64_t) n * hp_.vocab_padded), mixed.data(),
         result.logits.data(), n, (int) hp_.vocab_padded);
    if (hp_.final_logit_softcap > 0.f) {
        const float cap = hp_.final_logit_softcap;
        for (float& logit : result.logits) logit = cap * std::tanh(logit / cap);
    }
    result.logits.resize((size_t) hp_.vocab_unpadded);
    return result;
}

} // namespace inkling2
} // namespace strata
