// tests/core/inkling2_gguf_fixture.hpp - synthetic `inkling2_loop` GGUF v3 fixture generator (< 5 MB, no GPU).
//
// Builds the complete `inkling2_loop` metadata directory (matching unsloth/Inkling-2-Mini-GGUF) and all 744
// tensor headers with tiny block-aligned payloads so GgufFile / GgufModel bounds checks pass cleanly.
#pragma once

#include "gguf_fixture.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace fixture::inkling2 {

inline constexpr uint32_t kF32 = 0;
inline constexpr uint32_t kQ8_0 = 8;
inline constexpr uint32_t kIQ1_S = 19;
inline constexpr uint32_t kBF16 = 30;
inline constexpr uint32_t kMXFP4 = 39;
inline constexpr uint32_t kNVFP4 = 40;
inline constexpr uint32_t kQ2_0 = 42;

inline std::vector<Kv> default_kv(bool array_heads = true) {
    std::vector<bool> swa(24, true);
    for (size_t i = 5; i < 24; i += 6) swa[i] = false;

    std::vector<Kv> kv;
    kv.push_back(str("general.architecture", "inkling2_loop"));
    kv.push_back(str("general.type", "model"));
    kv.push_back(str("general.name", "Inkling-2-Mini-Synthetic"));
    kv.push_back(u32("inkling2_loop.block_count", 24));
    kv.push_back(u32("inkling2_loop.context_length", 1048576));
    kv.push_back(u32("inkling2_loop.embedding_length", 2304));
    kv.push_back(u32("inkling2_loop.feed_forward_length", 1152));
    kv.push_back(u32("inkling2_loop.expert_feed_forward_length", 1152));
    kv.push_back(u32("inkling2_loop.expert_count", 128));
    kv.push_back(u32("inkling2_loop.expert_used_count", 8));
    if (array_heads) {
        kv.push_back(arr_i32("inkling2_loop.attention.head_count", std::vector<int32_t>(24, 24)));
        kv.push_back(arr_i32("inkling2_loop.attention.head_count_kv", std::vector<int32_t>(24, 8)));
    } else {
        kv.push_back(u32("inkling2_loop.attention.head_count", 24));
        kv.push_back(u32("inkling2_loop.attention.head_count_kv", 8));
    }
    kv.push_back(u32("inkling2_loop.attention.key_length", 128));
    kv.push_back(u32("inkling2_loop.attention.value_length", 128));
    kv.push_back(u32("inkling2_loop.attention.key_length_swa", 128));
    kv.push_back(u32("inkling2_loop.attention.value_length_swa", 128));
    kv.push_back(f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f));
    kv.push_back(u32("inkling2_loop.rope.dimension_count", 0));
    kv.push_back(u32("inkling2_loop.attention.sliding_window", 1024));
    kv.push_back(arr_bool("inkling2_loop.attention.sliding_window_pattern", swa));
    kv.push_back(u32("inkling2_loop.shortconv.l_cache", 4));
    kv.push_back(f32("inkling2_loop.expert_weights_scale", 8.0f));
    kv.push_back(f32("inkling2_loop.activation.situ_beta", 4.0f));
    kv.push_back(f32("inkling2_loop.activation.situ_linear_beta", 25.0f));
    kv.push_back(u32("inkling2_loop.attn_res.block_size", 6));
    kv.push_back(f32("inkling2_loop.final_logit_softcapping", 30.0f));
    kv.push_back(u32("inkling2_loop.attention.relative_length", 16));
    kv.push_back(u32("inkling2_loop.attention.relative_extent", 1024));
    kv.push_back(f32("inkling2_loop.attention.qk_clip", 22.627417f));
    kv.push_back(f32("inkling2_loop.attention.relative_clip", 8.0f));
    kv.push_back(u32("inkling2_loop.attention.log_scale_floor", 8192));
    kv.push_back(f32("inkling2_loop.attention.log_scale_alpha", 0.1f));
    kv.push_back(u32("inkling2_loop.vocab_size", 201024));
    kv.push_back(u32("inkling2_loop.vocab_size_unpadded", 200058));
    kv.push_back(u32("inkling2_loop.loop.start", 6));
    kv.push_back(u32("inkling2_loop.loop.end", 18));
    kv.push_back(u32("inkling2_loop.loop.count", 3));
    kv.push_back(u32("inkling2_loop.loop.gate_rank", 64));
    kv.push_back(b8("inkling2_loop.loop.varying", false));
    return kv;
}

/// Returns all 744 tensors of Inkling-2-Mini-UD-Q4_K_XL with miniature valid block-aligned payloads.
inline std::vector<Tensor> default_tensors() {
    std::vector<Tensor> ts;
    ts.reserve(744);
    uint8_t seed = 1;
    auto push = [&](const std::string& name, std::vector<uint64_t> shape, uint32_t type) {
        ts.push_back(Tensor{name, std::move(shape), type, seed++});
        if (seed == 0) seed = 1;
    };

    // 5 root tensors
    push("token_embd.weight", {64, 4}, kQ8_0);
    push("token_embd_norm.weight", {16}, kF32);
    push("output.weight", {64, 4}, kQ8_0);
    push("output_norm.weight", {16}, kF32);
    push("output_res_query.weight", {16}, kF32);

    for (uint32_t b = 0; b < 24; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        const bool is_swa = (b % 6u) != 5u;
        const bool nvfp4 = b < 20;

        push(p + "attn_q.weight", {64, 4}, kQ8_0);
        push(p + "attn_k.weight", {64, 2}, kQ8_0);
        push(p + "attn_v.weight", {64, 2}, kQ8_0);
        push(p + "attn_output.weight", {64, 4}, kQ8_0);
        push(p + "attn_gate.weight", {64, 4}, kQ8_0);
        push(p + "attn_q_clip.weight", {16, 4}, kF32);
        push(p + "attn_sink_proj.weight", {16, 4}, kBF16);
        push(p + "attn_rel.weight", {64, 2}, kQ8_0);
        push(p + "attn_rel_bias.weight", {16, 4}, kF32);
        push(p + "attn_rel_clip.weight", {16, 4}, kF32);
        push(p + "attn_k_conv.weight", {4, 4}, kF32);
        push(p + "attn_v_conv.weight", {4, 4}, kF32);
        push(p + "attn_post_conv.weight", {4, 4}, kF32);
        push(p + "ffn_post_conv.weight", {4, 4}, kF32);
        push(p + "ffn_res_query.weight", {16}, kF32);
        push(p + "ffn_norm.weight", {16}, kF32);
        push(p + "ffn_gate_inp.weight", {16, 4}, kF32);
        push(p + "exp_probs_b.bias", {16}, kF32);

        if (nvfp4) {
            push(p + "ffn_gate_up_exps.weight", {64, 2, 2}, kNVFP4);
            push(p + "ffn_gate_up_exps.scale", {128}, kF32);
            push(p + "ffn_down_exps.weight", {64, 2, 2}, kNVFP4);
            push(p + "ffn_down_exps.scale", {128}, kF32);
        } else {
            push(p + "ffn_gate_up_exps.weight", {64, 2, 2}, kQ8_0);
            push(p + "ffn_down_exps.weight", {64, 2, 2}, kQ8_0);
        }

        if (is_swa) {
            push(p + "attn_norm.weight", {16}, kF32);
        } else {
            push(p + "attn_q_inp_norm.weight", {16}, kF32);
            push(p + "attn_k_inp_norm.weight", {16}, kF32);
            push(p + "attn_v_inp_norm.weight", {16}, kF32);
            push(p + "attn_k_conv_proj.weight", {16, 4}, kBF16);
            push(p + "attn_v_conv_proj.weight", {16, 4}, kBF16);
        }
        if (b > 0) {
            push(p + "attn_res_query.weight", is_swa ? std::vector<uint64_t>{16} : std::vector<uint64_t>{16, 3}, kF32);
        }
        if (b >= 6 && b < 18) {
            push(p + "loop_msg_query.weight", {16, 4}, kF32);
            for (const char* c : {"q", "k", "v", "ffn"}) {
                push(p + "loop_" + c + "_ctrl_down.weight", {16, 2}, kF32);
                push(p + "loop_" + c + "_ctrl_gain.weight", {2, 16}, kF32);
                push(p + "loop_" + c + "_ctrl_forget.weight", {2, 16}, kF32);
            }
        }
    }
    return ts;
}

inline Written write_synthetic(const std::filesystem::path& path, const std::vector<Kv>& kv,
                               const std::vector<Tensor>& ts) {
    return fixture::write(path, kv, ts);
}

}  // namespace fixture::inkling2
