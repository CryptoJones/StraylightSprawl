// tests/core/inkling2_model_test.cpp - inkling2_loop on a synthetic GGUF: no model weights, no GPU.
//
// Proves the default qwen guard is unchanged, the opt-in guard accepts Mini metadata, the visit list
// runs blocks 6-17 three times, tensor shapes match the upstream catalogue, and F32 top-8 routing
// (selection is sigmoid(dot)+bias, weights use the unbiased sigmoid, lower index wins a tie).
#include "gguf_fixture.hpp"
#include "strata/inkling2/model.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace ink = strata::inkling2;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-inkling2-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

const ink::TensorSpec* find_spec(const std::vector<ink::TensorSpec>& cat, const std::string& name) {
    for (const auto& spec : cat)
        if (spec.name == name) return &spec;
    return nullptr;
}

bool shape_is(const ink::TensorSpec* spec, std::initializer_list<unsigned long long> want) {
    if (!spec || spec->shape.size() != want.size()) return false;
    size_t i = 0;
    for (unsigned long long dim : want)
        if (spec->shape[i++] != dim) return false;
    return true;
}

ink::HParams short_hp() {
    ink::HParams h = ink::HParams::mini();
    h.embedding_length = 4;
    h.head_count = 2;
    h.head_count_kv = 2;
    h.head_dim = 4;
    h.expert_ffn = 4;
    h.loop_gate_rank = 2;
    h.relative_length = 4;
    h.relative_extent = 8;
    h.sliding_window = 4;
    h.shortconv = 4;
    h.vocab_padded = 8;
    h.vocab_unpadded = 8;
    h.context_length = 32;
    h.expert_weights_scale = 4.f;
    h.rms_eps = 1e-5f;
    h.sliding_pattern.assign(24, 1);
    for (int layer : {5, 11, 17, 23}) h.sliding_pattern[(size_t) layer] = 0;
    return h;
}

std::vector<fixture::Kv> inkling_keys(const ink::HParams& h) {
    const std::string p = "inkling2_loop.";
    std::vector<fixture::Kv> kv;
    kv.push_back(fixture::str("general.architecture", "inkling2_loop"));
    auto u = [&](const char* key, uint64_t v) { kv.push_back(fixture::u32(p + key, v)); };
    u("block_count", h.block_count);
    u("embedding_length", h.embedding_length);
    u("attention.head_count", h.head_count);
    u("attention.head_count_kv", h.head_count_kv);
    u("attention.key_length", h.head_dim);
    u("attention.value_length", h.head_dim);
    u("expert_count", h.expert_count);
    u("expert_used_count", h.expert_used_count);
    u("expert_feed_forward_length", h.expert_ffn);
    u("loop.start", h.loop_start);
    u("loop.end", h.loop_end);
    u("loop.count", h.loop_count);
    u("loop.gate_rank", h.loop_gate_rank);
    u("attn_res.block_size", h.attn_res_block_size);
    u("attention.relative_length", h.relative_length);
    u("attention.relative_extent", h.relative_extent);
    u("attention.sliding_window", h.sliding_window);
    u("shortconv.l_cache", h.shortconv);
    u("vocab_size", h.vocab_padded);
    u("vocab_size_unpadded", h.vocab_unpadded);
    u("context_length", h.context_length);
    kv.push_back(fixture::f32(p + "expert_weights_scale", h.expert_weights_scale));
    kv.push_back(fixture::f32(p + "attention.layer_norm_rms_epsilon", h.rms_eps));
    if (!h.sliding_pattern.empty()) kv.push_back(fixture::bools(p + "attention.sliding_window_pattern", h.sliding_pattern));
    return kv;
}

std::vector<fixture::Kv> qwen_keys(uint64_t hidden) {
    return {fixture::str("general.architecture", "qwen4exp"),
            fixture::u32("qwen4exp.block_count", 48),
            fixture::u32("qwen4exp.embedding_length", hidden),
            fixture::u32("qwen4exp.expert_count", 512),
            fixture::u32("qwen4exp.expert_used_count", 10),
            fixture::u32("qwen4exp.attention.head_count", 24),
            fixture::u32("qwen4exp.attention.head_count_kv", 2)};
}

// Layer 0's router. Hidden {1,0,0,0} reads column 0. Selection is sigmoid(dot) + bias, so expert 5's
// bias of 3 lifts sigmoid(-2) above every unbiased sigmoid. Weights still use the unbiased sigmoid.
void craft_router(std::vector<float>& router, std::vector<float>& bias) {
    router.assign(4ull * 128ull, 0.f);
    bias.assign(128, 0.f);
    for (int e = 0; e < 128; ++e) router[(size_t) e * 4] = -100.f;
    router[0 * 4] = 0.f;
    router[1 * 4] = 1.f;
    router[2 * 4] = -1.f;
    router[3 * 4] = 0.5f;
    router[4 * 4] = 2.f;
    router[5 * 4] = -2.f;
    router[6 * 4] = 0.25f;
    router[7 * 4] = 1.5f;
    router[8 * 4] = 0.1f;
    bias[5] = 3.f;
}

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
} // namespace

int main() {
    std::printf("inkling2_model_test\n");
    TempDir dir;

    {
        const auto qwen = dir.path / "qwen.gguf";
        const auto bad = dir.path / "qwen-narrow.gguf";
        const auto ink = dir.path / "mini-meta.gguf";
        const auto other = dir.path / "other.gguf";
        const auto plain = dir.path / "plain.gguf";
        fixture::write(qwen, qwen_keys(2560), {});
        fixture::write(bad, qwen_keys(1), {});
        fixture::write(ink, inkling_keys(ink::HParams::mini()), {});
        fixture::write(other, {fixture::str("general.architecture", "inkling2")}, {});
        fixture::write(plain, {}, {});

        strata::GgufFile q(qwen.string());
        strata::GgufFile n(bad.string());
        strata::GgufFile i(ink.string());
        strata::GgufFile o(other.string());
        strata::GgufFile p(plain.string());

        const std::string qwen_ok = strata::check_architecture(q);
        const std::string qwen_bad = strata::check_architecture(n);
        const std::string ink_on_qwen = strata::check_architecture(q, strata::Inkling2Guard{});
        const std::string qwen_on_ink = strata::check_architecture(i);
        const std::string ink_ok = strata::check_architecture(i, strata::Inkling2Guard{});
        const std::string ink_other = strata::check_architecture(o, strata::Inkling2Guard{});
        const std::string missing = strata::check_architecture(p, strata::Inkling2Guard{});
        check(qwen_ok.empty(), "default guard accepts a qwen4exp file");
        check(qwen_bad.empty(), "default guard accepts a qwen4exp width other than 2560");
        strata::Qwen4ExpGuard pinned;
        pinned.block_count = 48;
        pinned.hidden = 2560;
        const std::string pinned_bad = strata::check_architecture(n, pinned);
        check(pinned_bad.find("expected 2560") != std::string::npos,
              "an explicit 2560 guard still rejects a wrong width");
        check(ink_on_qwen.find("inkling2_loop") != std::string::npos, "inkling guard rejects qwen4exp");
        check(qwen_on_ink.find("qwen4exp") != std::string::npos && qwen_on_ink.find("inkling2_loop") != std::string::npos,
              "default guard still rejects inkling2_loop");
        check(ink_ok.empty(), "inkling guard accepts Mini metadata");
        check(ink_other.find("inkling2_loop") != std::string::npos, "inkling guard rejects the non-loop architecture");
        check(missing.find("missing general.architecture") != std::string::npos, "a file with no architecture is refused");

        auto wrong = inkling_keys(ink::HParams::mini());
        for (auto& key : wrong)
            if (key.key == "inkling2_loop.block_count") key.u = 23;
        const auto shifted = dir.path / "shifted.gguf";
        fixture::write(shifted, wrong, {});
        strata::GgufFile s(shifted.string());
        const std::string blocks = strata::check_architecture(s, strata::Inkling2Guard{});
        check(blocks.find("block_count") != std::string::npos && blocks.find("expected 24") != std::string::npos,
              "inkling guard rejects a block_count other than 24");
    }

    {
        const ink::HParams mini = ink::HParams::mini();
        const auto cat = ink::tensor_catalogue(mini);
        const auto visits = ink::visit_schedule(mini);
        check(cat.size() == 704, "Mini catalogue has the 704 text tensors");
        check(shape_is(find_spec(cat, "token_embd.weight"), {2304, 201024}), "token_embd.weight is {2304, 201024}");
        check(shape_is(find_spec(cat, "output.weight"), {2304, 201024}), "output.weight is {2304, 201024}");
        check(shape_is(find_spec(cat, "blk.0.attn_q.weight"), {2304, 3072}), "blk.0 attn_q is {2304, 3072}");
        check(shape_is(find_spec(cat, "blk.0.attn_k.weight"), {2304, 1024}), "blk.0 attn_k is {2304, 1024}");
        check(shape_is(find_spec(cat, "blk.0.attn_norm.weight"), {2304}), "sliding block 0 has attn_norm");
        check(find_spec(cat, "blk.0.attn_q_inp_norm.weight") == nullptr, "sliding block 0 has no q input norm");
        check(find_spec(cat, "blk.0.attn_res_query.weight") == nullptr, "block 0 has no attention-residual query");
        check(find_spec(cat, "blk.0.loop_msg_query.weight") == nullptr, "block 0 is outside the loop core");
        check(shape_is(find_spec(cat, "blk.1.attn_res_query.weight"), {2304, 1}), "sliding residual query is one row");
        check(find_spec(cat, "blk.5.attn_norm.weight") == nullptr, "full block 5 has no attn_norm");
        check(shape_is(find_spec(cat, "blk.5.attn_q_inp_norm.weight"), {2304}), "full block 5 has a q input norm");
        check(shape_is(find_spec(cat, "blk.5.attn_k_conv_proj.weight"), {2304, 32}), "full block conv proj is {2304, 32}");
        check(shape_is(find_spec(cat, "blk.5.attn_res_query.weight"), {2304, 3}), "full residual query is three rows");
        check(find_spec(cat, "blk.5.loop_msg_query.weight") == nullptr, "block 5 is the last prelude block");
        check(shape_is(find_spec(cat, "blk.6.ffn_gate_inp.weight"), {2304, 128}), "router is {2304, 128}");
        check(shape_is(find_spec(cat, "blk.6.ffn_gate_up_exps.weight"), {2304, 2304, 128}),
              "gate_up experts are {2304, 2304, 128}");
        check(shape_is(find_spec(cat, "blk.6.ffn_down_exps.weight"), {1152, 2304, 128}),
              "down experts are {1152, 2304, 128}");
        check(shape_is(find_spec(cat, "blk.6.loop_msg_query.weight"), {2304, 4}), "loop query is {2304, 4}");
        check(shape_is(find_spec(cat, "blk.6.loop_q_ctrl_down.weight"), {4608, 64}), "q controller down is {4608, 64}");
        check(shape_is(find_spec(cat, "blk.6.loop_v_ctrl_gain.weight"), {64, 2304}), "v controller gain is {64, 2304}");
        check(shape_is(find_spec(cat, "blk.6.loop_ffn_ctrl_forget.weight"), {64, 2304}),
              "ffn controller forget is {64, 2304}");
        check(find_spec(cat, "blk.18.loop_msg_query.weight") == nullptr, "block 18 is the first coda block");
        check(shape_is(find_spec(cat, "blk.0.attn_rel_bias.weight"), {16, 1024}), "sliding relative bias extent is 1024");
        check(shape_is(find_spec(cat, "blk.11.attn_rel_bias.weight"), {16, 1024}), "full relative bias extent is 1024");
        check(find_spec(cat, "blk.24.attn_q.weight") == nullptr, "there is no physical block 24");

        check(visits.size() == 48, "one token makes 48 visits");
        check(ink::n_visits(mini) == 48, "n_visits agrees");
        bool sched = visits.size() == 48;
        for (int i = 0; sched && i < 48; ++i) {
            int physical = i;
            int slot = i;
            int pass = -1;
            bool in_core = false;
            bool message = false;
            if (i < 6) {
                physical = i;
                slot = i;
            } else if (i < 42) {
                const int at = i - 6;
                const int which = at / 12;
                physical = 6 + at % 12;
                pass = which;
                in_core = true;
                message = which > 0;
                slot = which == 0 ? physical : 24 + (which - 1) * 12 + (physical - 6);
            } else {
                physical = 18 + (i - 42);
                slot = physical;
            }
            const ink::Visit& v = visits[(size_t) i];
            const bool full = physical == 5 || physical == 11 || physical == 17 || physical == 23;
            if (v.physical != physical || v.cache_slot != slot || v.pass != pass || v.in_core != in_core ||
                v.message != message || v.index != i || v.sliding_window == full ||
                ink::layer_phys(mini, slot) != physical)
                sched = false;
        }
        check(sched, "schedule is prelude, three passes of 6-17, then coda");
        int core6 = 0;
        bool slots_unique = true;
        std::vector<int> seen(48, 0);
        for (const auto& v : visits) {
            if (v.physical == 6) ++core6;
            if (v.cache_slot < 0 || v.cache_slot >= 48 || seen[(size_t) v.cache_slot]++) slots_unique = false;
        }
        check(core6 == 3 && slots_unique, "blocks 6-17 run three times and cache slots are unique");
        check(ink::layer_phys(mini, 24) == 6 && ink::layer_phys(mini, 35) == 17 && ink::layer_phys(mini, 36) == 6 &&
                  ink::layer_phys(mini, 47) == 17,
              "later cache slots fold back onto physical 6-17");

        std::string missing;
        try {
            ink::Model::open((dir.path / "mini-meta.gguf").string());
        } catch (const std::exception& e) {
            missing = e.what();
        }
        check(missing.find("missing tensor") != std::string::npos, "metadata alone is not a loadable model");
    }

    {
        const float hidden[1] = {1.f};
        const float router[4] = {1.f, 2.f, 0.f, 2.f}; // experts 1 and 3 tie at 2; lower index first
        const auto tied = ink::route_experts(router, nullptr, 1, 4, 2, hidden, 8.f);
        check(tied.size() == 2 && tied[0].expert == 1 && tied[1].expert == 3, "a tied logit keeps the lower expert index");
    }

    {
        const ink::HParams hp = short_hp();
        const auto cat = ink::tensor_catalogue(hp);
        check(shape_is(find_spec(cat, "blk.0.attn_rel_bias.weight"), {4, 4}), "short sliding bias uses the window");
        check(shape_is(find_spec(cat, "blk.5.attn_rel_bias.weight"), {4, 8}), "short full bias uses relative_extent");

        std::vector<float> router, bias;
        craft_router(router, bias);
        std::vector<fixture::Tensor> tensors;
        tensors.reserve(cat.size());
        for (size_t i = 0; i < cat.size(); ++i) {
            fixture::Tensor t;
            t.name = cat[i].name;
            t.shape = cat[i].shape;
            t.type = 0;
            t.seed = (uint8_t) ((i % 250) + 1);
            if (t.name == "blk.0.ffn_gate_inp.weight") t.f32 = router;
            if (t.name == "blk.0.exp_probs_b.bias") t.f32 = bias;
            tensors.push_back(std::move(t));
        }
        const auto path = dir.path / "short.gguf";
        fixture::write(path, inkling_keys(hp), tensors);

        strata::GgufFile raw(path.string());
        strata::Inkling2Guard relaxed;
        relaxed.hidden = hp.embedding_length;
        relaxed.head_count = hp.head_count;
        relaxed.head_count_kv = hp.head_count_kv;
        const std::string relaxed_ok = strata::check_architecture(raw, relaxed);
        const std::string strict = strata::check_architecture(raw, strata::Inkling2Guard{});
        check(relaxed_ok.empty(), "inkling guard accepts the short fixture when its widths are requested");
        check(strict.find("embedding_length") != std::string::npos, "the Mini guard rejects the short hidden size");

        std::string err;
        std::vector<ink::ForwardStep> plan;
        ink::LayerWeights core;
        ink::LayerWeights coda;
        try {
            ink::Model model = ink::Model::open(path.string());
            const ink::HParams& got = model.hparams();
            check(got.loop_start == 6 && got.loop_end == 18 && got.loop_count == 3 && got.expert_count == 128 &&
                      got.expert_used_count == 8 && got.expert_weights_scale == 4.f && got.rms_eps == 1e-5f,
                  "open reads the loop, the top-8, and the float metadata");
            bool pattern = got.sliding_pattern.size() == 24;
            for (int layer = 0; pattern && layer < 24; ++layer) {
                const bool swa = layer % 6 != 5;
                if ((got.sliding_pattern[(size_t) layer] != 0) != swa || ink::is_swa(got, layer) != swa) pattern = false;
            }
            check(pattern, "the sliding-window pattern marks blocks 5, 11, 17 and 23 as full attention");
            check(model.visits().size() == 48, "the loaded model schedules 48 visits");
            int messages = 0;
            int pass2 = 0;
            for (const auto& v : model.visits()) {
                if (v.message) ++messages;
                if (v.pass == 2) ++pass2;
            }
            check(messages == 24 && pass2 == 12, "passes 2 and 3 of the core are the 24 message visits");
            const float x[4] = {1.f, 0.f, 0.f, 0.f};
            plan = model.plan_forward(x);
            core = model.weights(6);
            coda = model.weights(18);
            const ink::LayerWeights again = model.weights(6);
            const ink::LayerWeights prelude = model.weights(0);
            check(core.ffn_gate_up_exps && again.ffn_gate_up_exps == core.ffn_gate_up_exps,
                  "every pass of block 6 names the same expert tensor");
            check(prelude.loop_msg_query == nullptr && coda.loop_msg_query == nullptr && core.loop_msg_query &&
                      core.loop_ctrl_down[ink::LOOP_CTRL_Q] && core.loop_ctrl_gain[ink::LOOP_CTRL_FFN] &&
                      core.loop_ctrl_forget[ink::LOOP_CTRL_V],
                  "loop controllers exist only on the core blocks");
            check(core.ffn_gate_up_exps && core.ffn_down_exps && core.ffn_gate_up_exps->shape.size() == 3 &&
                      core.ffn_gate_up_exps->shape[0] == 4 && core.ffn_gate_up_exps->shape[1] == 8 &&
                      core.ffn_gate_up_exps->shape[2] == 128 && core.ffn_down_exps->shape.size() == 3 &&
                      core.ffn_down_exps->shape[0] == 4 && core.ffn_down_exps->shape[1] == 4 &&
                      core.ffn_down_exps->shape[2] == 128,
                  "short expert tensors keep the upstream axis order");
        } catch (const std::exception& e) {
            err = e.what();
        }
        check(err.empty(), "the short fixture opens" + (err.empty() ? std::string() : ": " + err));

        const int expect_id[8] = {5, 4, 7, 1, 3, 6, 8, 0};
        const float expect_logit[8] = {-2.f, 2.f, 1.5f, 1.f, 0.5f, 0.25f, 0.1f, 0.f};
        const float expect_bias[8] = {3.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        bool ids = plan.size() == 48;
        float weight_sum = 0.f;
        if (ids) {
            const auto& top = plan[0].experts;
            ids = top.size() == 8 && plan[0].visit.physical == 0;
            float sig_sum = 0.f;
            for (int i = 0; ids && i < 8; ++i) {
                ids = top[(size_t) i].expert == expect_id[i] && top[(size_t) i].logit == expect_logit[i];
                const float sel = sigmoid(expect_logit[i]) + expect_bias[i];
                if (std::fabs(top[(size_t) i].selection - sel) > 1e-5f) ids = false;
                sig_sum += sigmoid(expect_logit[i]);
                weight_sum += top[(size_t) i].weight;
            }
            for (int i = 0; ids && i < 8; ++i) {
                const float want = sigmoid(expect_logit[i]) / (sig_sum + ink::EXPERT_WEIGHT_NORM_EPS) * 4.f;
                if (std::fabs(top[(size_t) i].weight - want) > 1e-5f) ids = false;
            }
        }
        check(ids, "block 0 selects sigmoid(dot)+bias and weights the unbiased sigmoid");
        check(std::fabs(weight_sum - 4.f) < 1e-4f, "selected weights sum to expert_weights_scale");

        std::vector<const ink::ForwardStep*> core6;
        for (const auto& step : plan)
            if (step.visit.physical == 6) core6.push_back(&step);
        bool same_route = core6.size() == 3 && core6[0]->experts.size() == 8;
        for (int p = 1; same_route && p < 3; ++p)
            for (int i = 0; i < 8; ++i)
                if (core6[(size_t) p]->experts[(size_t) i].expert != core6[0]->experts[(size_t) i].expert)
                    same_route = false;
        const bool slot_ok = core6.size() == 3 && core6[0]->visit.cache_slot == 6 && core6[1]->visit.cache_slot == 24 &&
                             core6[2]->visit.cache_slot == 36 && !core6[0]->visit.message && core6[1]->visit.message &&
                             core6[2]->visit.message && core6[0]->visit.pass == 0 && core6[2]->visit.pass == 2;
        check(same_route && slot_ok, "three passes of block 6 share the route and keep distinct cache slots");
    }

    {
        const float router[2] = {0.f, 2.f};
        const float hidden = 1.f;
        const auto tied = ink::route_experts(router, nullptr, 1, 2, 2, &hidden, 8.f);
        check(tied.size() == 2 && tied[0].expert == 1 && tied[1].expert == 0, "sigmoid(2) outranks sigmoid(0)");
        check(std::fabs(tied[0].weight - 5.1031225f) < 1e-5f && std::fabs(tied[1].weight - 2.8968775f) < 1e-5f,
              "hand-checked top-2 weights at scale 8");
        const float gate[2] = {4.f, 0.f};
        const float up[2] = {25.f, 0.f};
        float activated[2] = {1.f, 1.f};
        ink::situ(gate, up, activated, 2, 4.f, 25.f);
        check(std::fabs(activated[0] - 56.9593195f) < 1e-4f && activated[1] == 0.f,
              "hand-checked SITU at (4, 25) and (0, 0)");
    }

    {
        const ink::HParams hp = short_hp();
        const auto cat = ink::tensor_catalogue(hp);
        std::vector<fixture::Tensor> tensors;
        tensors.reserve(cat.size());
        for (size_t i = 0; i < cat.size(); ++i) {
            fixture::Tensor t;
            t.name = cat[i].name;
            t.shape = cat[i].shape;
            uint64_t n = 1;
            for (uint64_t d : t.shape) n *= d;
            t.f32.assign((size_t) n, 0.f);
            tensors.push_back(std::move(t));
        }
        auto find = [&](const std::string& name) -> fixture::Tensor* {
            for (auto& t : tensors)
                if (t.name == name) return &t;
            return nullptr;
        };
        auto set0 = [&](const char* name, std::initializer_list<float> values) {
            fixture::Tensor* t = find(name);
            if (!t) return;
            size_t i = 0;
            for (float v : values) t->f32[i++] = v;
        };
        set0("token_embd.weight", {1.f, 0.f, 0.f, 0.f});
        set0("token_embd_norm.weight", {1.f, 1.f, 1.f, 1.f});
        set0("output_norm.weight", {1.f, 1.f, 1.f, 1.f});
        set0("output.weight", {1.f, 0.f, 0.f, 0.f});
        set0("blk.0.attn_norm.weight", {1.f, 1.f, 1.f, 1.f});
        set0("blk.0.attn_q.weight", {1.f});
        set0("blk.0.attn_k.weight", {1.f});
        set0("blk.0.attn_v.weight", {1.f});
        set0("blk.0.attn_q_clip.weight", {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f});
        set0("blk.0.attn_rel_clip.weight", {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f});
        set0("blk.0.attn_output.weight", {1.f});
        set0("blk.0.attn_gate.weight", {10.f});
        find("blk.0.attn_k_conv.weight")->f32[3] = 1.f;
        find("blk.0.attn_v_conv.weight")->f32[3] = 1.f;
        find("blk.0.attn_post_conv.weight")->f32[3] = 1.f;

        const auto path = dir.path / "forward.gguf";
        fixture::write(path, inkling_keys(hp), tensors);
        std::string err;
        bool finite = false;
        bool restarted = false;
        bool slots = false;
        bool grew = false;
        bool head = false;
        try {
            ink::Model model = ink::Model::open(path.string());
            ink::DecodeState state = ink::DecodeState::create(model.hparams());
            const ink::ForwardResult first = model.forward(0, 0, state);
            finite = first.logits.size() == 8 && first.visits.size() == 48;
            for (float logit : first.logits)
                if (!std::isfinite(logit)) finite = false;
            std::vector<std::vector<float>> in6;
            const std::vector<float>* in7 = nullptr;
            for (const auto& step : first.visits) {
                if (step.experts.size() != 8) finite = false;
                if (step.visit.physical == 6) in6.push_back(step.input);
                if (step.visit.physical == 7 && step.visit.pass == 0) in7 = &step.input;
            }
            restarted = in6.size() == 3 && in7 && std::fabs(in6[0][0]) > 1e-3f;
            for (int p = 1; restarted && p < 3; ++p)
                for (int d = 0; d < 4; ++d)
                    if (in6[(size_t) p][(size_t) d] != in6[0][(size_t) d]) restarted = false;
            if (restarted)
                for (float v : *in7)
                    if (v != 0.f) restarted = false;
            const bool slot_ids = in6.size() == 3 && first.visits.size() == 48;
            int seen6 = 0;
            bool slot_order = true;
            const int want_slot[3] = {6, 24, 36};
            for (const auto& step : first.visits) {
                if (step.visit.physical != 6) continue;
                if (seen6 < 3 && step.visit.cache_slot != want_slot[seen6]) slot_order = false;
                ++seen6;
            }
            slots = slot_ids && slot_order && state.k.size() == 48 && state.k[6].size() == (size_t) state.kv_width &&
                    state.k[24].size() == (size_t) state.kv_width && state.k[36].size() == (size_t) state.kv_width &&
                    state.position[6].size() == 1 && state.position[24].size() == 1 && state.position[36].size() == 1;
            const bool nonzero_logit = std::fabs(first.logits[0]) > 0.f;
            const ink::ForwardResult second = model.forward(1, 1, state);
            grew = state.position[6].size() == 2 && state.position[6][0] == 0 && state.position[6][1] == 1 &&
                   state.k[6].size() == (size_t) state.kv_width * 2 && second.logits.size() == 8;
            for (float logit : second.logits)
                if (!std::isfinite(logit)) grew = false;
            head = nonzero_logit && first.visits[0].experts.size() == 8 && first.visits[0].experts[0].expert == 0 &&
                   first.visits[0].experts[7].expert == 7;
            const float tau0 = ink::position_tau(model.hparams(), 0);
            head = head && tau0 == 1.f;
        } catch (const std::exception& e) {
            err = e.what();
        }
        check(err.empty(), "one-token forward runs" + (err.empty() ? std::string() : ": " + err));
        check(finite, "48 visits return 8 finite logits");
        check(restarted, "three passes of block 6 restart from the prelude, and block 7 sees the cleared stream");
        check(slots, "each pass of block 6 writes its own KV slot");
        check(grew, "a second token appends KV in the same slots");
        check(head, "the output head is live and a zero router keeps experts 0..7");
    }

    std::printf(g_fail ? "inkling2_model_test: %d FAILED\n" : "inkling2_model_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
