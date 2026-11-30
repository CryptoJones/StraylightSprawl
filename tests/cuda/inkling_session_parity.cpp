// tests/cuda/inkling_session_parity.cpp - End-to-end CUDA0 decode parity test for S5 (`InklingSession`).
//
// Builds a shape-consistent 24-physical-block, 48-logical-visit runnable `inkling2_loop` synthetic GGUF
// using `tests/core/inkling2_gguf_fixture.hpp`, runs `InklingSession::open()`, `forward_tokens()`, and
// `reset()` on CUDA0 (RTX 4060), and compares output logits against a standalone FP64 CPU oracle across:
//   - all 48 visits (`0..5`, pass 0 `6..17`, pass 1 `24..35`, pass 2 `36..47`, postlude `18..23`),
//   - SWA (`pos % cap`) and Full-attention (`blk.5, 11, 17, 23`) layers with relative bias & sinks,
//   - loop message mixing (`bank` / `bank_out`) and rank-`gate_rank` `loop_control` on passes 1 & 2,
//   - mixed `Q8_0`, `BF16`, `F32` dense projections + `NVFP4` (with `.scale`) and `Q8_0` MoE experts,
//   - final logit softcap (`30.0`) and unpadded vocab truncation (`60` of `64`),
//   - sequential 1-token decode vs 2-token micro-batch decode after `reset()`.
//
// Also checks that Qwen defaults in `ModelGeometry` and `strata::plan::Geometry` remain intact.
// Exit 77 when no CUDA device is available.
#include "strata/core/inkling_session.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/core/layout.hpp"
#include "strata/plan/plan.hpp"

#include "../core/inkling2_gguf_fixture.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifndef STRATA_INKLING2_MOCK_HELPER_PATH
#define STRATA_INKLING2_MOCK_HELPER_PATH ""
#endif

#ifndef STRATA_BINARY_PATH
#define STRATA_BINARY_PATH ""
#endif

namespace fs = std::filesystem;

namespace {

constexpr int kEmbd = 128;
constexpr int kFf = 64;
constexpr int kExperts = 16;
constexpr int kExpertsUsed = 4;
constexpr int kHeads = 3;
constexpr int kHeadsKv = 1;
constexpr int kHeadDim = 128;
constexpr int kRel = 16;
constexpr int kRelExtent = 32;
constexpr int kSwa = 16;
constexpr int kGateRank = 16;
constexpr int kVocabPad = 64;
constexpr int kVocabUnpad = 60;

struct TempDir {
    fs::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("strata-inkling-sess-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void set_kv_u32(std::vector<fixture::Kv>& kv, const std::string& key, uint64_t val) {
    for (auto& x : kv) {
        if (x.key == key) {
            if (x.type == 9) {
                for (auto& a : x.arr) a = val;
            } else {
                x.u = val;
            }
            return;
        }
    }
    throw std::runtime_error("missing kv key: " + key);
}

float det_val(uint64_t key, size_t idx, float amp) {
    uint64_t s = key * 0x9e3779b97f4a7c15ull + (uint64_t) idx * 0xbf58476d1ce4e5b9ull + 13ull;
    s ^= s >> 30;
    s *= 0xbf58476d1ce4e5b9ull;
    s ^= s >> 27;
    s *= 0x94d049bb133111ebull;
    s ^= s >> 31;
    const float u = (float) ((uint32_t) (s >> 40)) / (float) (1u << 23) - 1.0f;
    return u * amp;
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    u += rounding_bias;
    return (uint16_t) (u >> 16);
}

uint16_t f32_to_f16_bits(float v) {
    // IEEE-754 float32 -> float16 (normal finite range)
    uint32_t x = 0;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

void write_finite_payload(std::vector<uint8_t>& out, uint32_t type, size_t elems, uint64_t seed, float amp) {
    if (type == fixture::inkling2::kF32) {
        out.resize(elems * 4);
        float* p = reinterpret_cast<float*>(out.data());
        for (size_t i = 0; i < elems; ++i) p[i] = det_val(seed, i, amp);
        return;
    }
    if (type == fixture::inkling2::kBF16) {
        out.resize(elems * 2);
        for (size_t i = 0; i < elems; ++i) {
            const uint16_t b = f32_to_bf16_bits(det_val(seed, i, amp));
            out[2 * i + 0] = (uint8_t) (b & 0xffu);
            out[2 * i + 1] = (uint8_t) (b >> 8);
        }
        return;
    }
    if (type == fixture::inkling2::kQ8_0) {
        const size_t nb = elems / 32;
        out.resize(nb * 34);
        const uint16_t d = f32_to_f16_bits(amp / 16.0f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = out.data() + b * 34;
            blk[0] = (uint8_t) (d & 0xffu);
            blk[1] = (uint8_t) (d >> 8);
            for (int j = 0; j < 32; ++j) {
                const int q = (int) std::lrintf(det_val(seed, b * 32 + (size_t) j, 15.0f));
                blk[2 + j] = (uint8_t) (int8_t) std::clamp(q, -127, 127);
            }
        }
        return;
    }
    if (type == fixture::inkling2::kNVFP4) {
        const size_t nb = elems / 64;
        out.resize(nb * 36);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = out.data() + b * 36;
            for (int s = 0; s < 4; ++s) blk[s] = 0x38u;   // UE4M3 = 1.0 -> 0.5x kFp4
            for (int j = 0; j < 32; ++j) {
                const uint8_t n0 = (uint8_t) (((seed + b * 31 + (size_t) j * 7) % 15u));
                const uint8_t n1 = (uint8_t) (((seed * 3 + b * 19 + (size_t) j * 11) % 15u));
                blk[4 + j] = (uint8_t) ((n0 & 0xfu) | ((n1 & 0xfu) << 4));
            }
        }
        return;
    }
    throw std::runtime_error("unsupported payload type in test");
}

void build_runnable_gguf(const fs::path& path, bool quantized_dense) {
    auto kv = fixture::inkling2::default_kv(true);
    set_kv_u32(kv, "inkling2_loop.embedding_length", kEmbd);
    set_kv_u32(kv, "inkling2_loop.feed_forward_length", kFf);
    set_kv_u32(kv, "inkling2_loop.expert_feed_forward_length", kFf);
    set_kv_u32(kv, "inkling2_loop.expert_count", kExperts);
    set_kv_u32(kv, "inkling2_loop.expert_used_count", kExpertsUsed);
    set_kv_u32(kv, "inkling2_loop.attention.head_count", kHeads);
    set_kv_u32(kv, "inkling2_loop.attention.head_count_kv", kHeadsKv);
    set_kv_u32(kv, "inkling2_loop.attention.key_length", kHeadDim);
    set_kv_u32(kv, "inkling2_loop.attention.value_length", kHeadDim);
    set_kv_u32(kv, "inkling2_loop.attention.key_length_swa", kHeadDim);
    set_kv_u32(kv, "inkling2_loop.attention.value_length_swa", kHeadDim);
    set_kv_u32(kv, "inkling2_loop.loop.gate_rank", kGateRank);
    set_kv_u32(kv, "inkling2_loop.attention.relative_length", kRel);
    set_kv_u32(kv, "inkling2_loop.attention.relative_extent", kRelExtent);
    set_kv_u32(kv, "inkling2_loop.attention.sliding_window", kSwa);
    set_kv_u32(kv, "inkling2_loop.vocab_size", kVocabPad);
    set_kv_u32(kv, "inkling2_loop.vocab_size_unpadded", kVocabUnpad);

    std::vector<fixture::Tensor> ts;
    ts.reserve(744);
    auto push = [&](const std::string& name, std::vector<uint64_t> shape, uint32_t type) {
        ts.push_back(fixture::Tensor{name, std::move(shape), type, 1});
    };
    const uint64_t q_dim = kHeads * kHeadDim;
    const uint64_t kv_dim = kHeadsKv * kHeadDim;
    const uint64_t rel_dim = kHeads * kRel;
    const uint64_t dyn_dim = 4 * kHeadsKv;
    const uint32_t q_dense = quantized_dense ? fixture::inkling2::kQ8_0 : fixture::inkling2::kF32;
    const uint32_t bf_dense = quantized_dense ? fixture::inkling2::kBF16 : fixture::inkling2::kF32;

    push("token_embd.weight", {kEmbd, kVocabPad}, q_dense);
    push("token_embd_norm.weight", {kEmbd}, fixture::inkling2::kF32);
    push("output.weight", {kEmbd, kVocabPad}, q_dense);
    push("output_norm.weight", {kEmbd}, fixture::inkling2::kF32);
    push("output_res_query.weight", {kEmbd}, fixture::inkling2::kF32);

    for (uint32_t b = 0; b < 24; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        const bool is_swa = (b % 6u) != 5u;
        const bool nvfp4 = b < 20;

        push(p + "attn_q.weight", {kEmbd, q_dim}, q_dense);
        push(p + "attn_k.weight", {kEmbd, kv_dim}, q_dense);
        push(p + "attn_v.weight", {kEmbd, kv_dim}, q_dense);
        push(p + "attn_output.weight", {q_dim, kEmbd}, q_dense);
        push(p + "attn_gate.weight", {kEmbd, q_dim}, q_dense);
        push(p + "attn_q_clip.weight", {kHeadDim, kHeads}, fixture::inkling2::kF32);
        push(p + "attn_sink_proj.weight", {kEmbd, kHeads}, bf_dense);
        push(p + "attn_rel.weight", {kEmbd, rel_dim}, q_dense);
        push(p + "attn_rel_bias.weight", {kRel, kRelExtent}, fixture::inkling2::kF32);
        push(p + "attn_rel_clip.weight", {kRel, kHeads}, fixture::inkling2::kF32);
        push(p + "attn_k_conv.weight", {4, kv_dim}, fixture::inkling2::kF32);
        push(p + "attn_v_conv.weight", {4, kv_dim}, fixture::inkling2::kF32);
        push(p + "attn_post_conv.weight", {4, kEmbd}, fixture::inkling2::kF32);
        push(p + "ffn_post_conv.weight", {4, kEmbd}, fixture::inkling2::kF32);
        push(p + "ffn_res_query.weight", {kEmbd}, fixture::inkling2::kF32);
        push(p + "ffn_norm.weight", {kEmbd}, fixture::inkling2::kF32);
        push(p + "ffn_gate_inp.weight", {kEmbd, kExperts}, fixture::inkling2::kF32);
        push(p + "exp_probs_b.bias", {kExperts}, fixture::inkling2::kF32);

        if (nvfp4) {
            push(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFf, kExperts}, fixture::inkling2::kNVFP4);
            push(p + "ffn_gate_up_exps.scale", {kExperts}, fixture::inkling2::kF32);
            push(p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts}, fixture::inkling2::kNVFP4);
            push(p + "ffn_down_exps.scale", {kExperts}, fixture::inkling2::kF32);
        } else {
            push(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFf, kExperts}, fixture::inkling2::kQ8_0);
            push(p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts}, fixture::inkling2::kQ8_0);
        }

        if (is_swa) {
            push(p + "attn_norm.weight", {kEmbd}, fixture::inkling2::kF32);
        } else {
            push(p + "attn_q_inp_norm.weight", {kEmbd}, fixture::inkling2::kF32);
            push(p + "attn_k_inp_norm.weight", {kEmbd}, fixture::inkling2::kF32);
            push(p + "attn_v_inp_norm.weight", {kEmbd}, fixture::inkling2::kF32);
            push(p + "attn_k_conv_proj.weight", {kEmbd, dyn_dim}, bf_dense);
            push(p + "attn_v_conv_proj.weight", {kEmbd, dyn_dim}, bf_dense);
        }
        if (b > 0) {
            push(p + "attn_res_query.weight",
                 is_swa ? std::vector<uint64_t>{kEmbd} : std::vector<uint64_t>{kEmbd, 3}, fixture::inkling2::kF32);
        }
        if (b >= 6 && b < 18) {
            push(p + "loop_msg_query.weight", {kEmbd, 4}, fixture::inkling2::kF32);
            for (const char* c : {"q", "k", "v", "ffn"}) {
                push(p + "loop_" + c + "_ctrl_down.weight", {2 * kEmbd, kGateRank}, fixture::inkling2::kF32);
                push(p + "loop_" + c + "_ctrl_gain.weight", {kGateRank, kEmbd}, fixture::inkling2::kF32);
                push(p + "loop_" + c + "_ctrl_forget.weight", {kGateRank, kEmbd}, fixture::inkling2::kF32);
            }
        }
    }

    const fixture::Written wr = fixture::inkling2::write_synthetic(path, kv, ts);
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    require((bool) f, "could not open synthetic gguf to populate finite payloads");
    std::vector<uint8_t> buf;
    for (size_t i = 0; i < ts.size(); ++i) {
        size_t elems = 1;
        for (uint64_t d : ts[i].shape) elems *= (size_t) d;
        float amp = 0.08f;
        if (ts[i].name.find("norm.weight") != std::string::npos ||
            ts[i].name.find("_clip.weight") != std::string::npos) {
            amp = 1.0f;
        } else if (ts[i].name.find(".scale") != std::string::npos) {
            amp = 0.25f;
        } else if (ts[i].name == "token_embd.weight") {
            amp = 0.5f;
        }
        write_finite_payload(buf, ts[i].type, elems, (uint64_t) (i + 1), amp);
        // Ensure norm / scale weights stay strictly positive and router biases avoid discrete top-k ties under Q8_1.
        if (ts[i].name.find("norm.weight") != std::string::npos || ts[i].name.find(".scale") != std::string::npos) {
            float* fp = reinterpret_cast<float*>(buf.data());
            for (size_t k = 0; k < elems; ++k) fp[k] = 0.5f + std::fabs(fp[k]);
        } else if (ts[i].name.find("exp_probs_b.bias") != std::string::npos) {
            float* fp = reinterpret_cast<float*>(buf.data());
            for (size_t k = 0; k < elems; ++k) {
                const size_t perm = (k * 7u + i * 5u) % elems;
                fp[k] = ((float) perm - 0.5f * (float) elems) * 0.25f;
            }
        }
        f.seekp((std::streamoff) (wr.data_start + wr.offsets[i]));
        f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size());
    }
    require((bool) f, "failed writing finite payloads to synthetic gguf");
}

// Build a GGUF with mixed low-bit expert types (IQ1_S, IQ2_S, Q2_0, MXFP4) across different blocks
void build_mixed_lowbit_gguf(const fs::path& path) {
    // IQ1_S/IQ2_* blocks are 256 elements: this fixture needs wider dims than the Q8_0 fixture.
    constexpr int kEmbd = 256;
    constexpr int kFf = 256;
    auto kv = fixture::inkling2::default_kv(true);
    set_kv_u32(kv, "inkling2_loop.embedding_length", kEmbd);
    set_kv_u32(kv, "inkling2_loop.feed_forward_length", kFf);
    set_kv_u32(kv, "inkling2_loop.expert_feed_forward_length", kFf);
    set_kv_u32(kv, "inkling2_loop.expert_count", kExperts);
    set_kv_u32(kv, "inkling2_loop.expert_used_count", kExpertsUsed);
    set_kv_u32(kv, "inkling2_loop.attention.head_count", kHeads);
    set_kv_u32(kv, "inkling2_loop.attention.head_count_kv", kHeadsKv);
    set_kv_u32(kv, "inkling2_loop.attention.key_length", kHeadDim);
    set_kv_u32(kv, "inkling2_loop.attention.value_length", kHeadDim);
    set_kv_u32(kv, "inkling2_loop.attention.key_length_swa", kHeadDim);
    set_kv_u32(kv, "inkling2_loop.attention.value_length_swa", kHeadDim);
    set_kv_u32(kv, "inkling2_loop.loop.gate_rank", kGateRank);
    set_kv_u32(kv, "inkling2_loop.attention.relative_length", kRel);
    set_kv_u32(kv, "inkling2_loop.attention.relative_extent", kRelExtent);
    set_kv_u32(kv, "inkling2_loop.attention.sliding_window", kSwa);
    set_kv_u32(kv, "inkling2_loop.vocab_size", kVocabPad);
    set_kv_u32(kv, "inkling2_loop.vocab_size_unpadded", kVocabUnpad);

    std::vector<fixture::Tensor> ts;
    ts.reserve(744);
    auto push = [&](const std::string& name, std::vector<uint64_t> shape, uint32_t type) {
        ts.push_back(fixture::Tensor{name, std::move(shape), type, 1});
    };
    const uint64_t q_dim = kHeads * kHeadDim;
    const uint64_t kv_dim = kHeadsKv * kHeadDim;
    const uint64_t rel_dim = kHeads * kRel;
    const uint64_t dyn_dim = 4 * kHeadsKv;
    const uint32_t q_dense = fixture::inkling2::kQ8_0;
    const uint32_t bf_dense = fixture::inkling2::kBF16;

    push("token_embd.weight", {kEmbd, kVocabPad}, q_dense);
    push("token_embd_norm.weight", {kEmbd}, fixture::inkling2::kF32);
    push("output.weight", {kEmbd, kVocabPad}, q_dense);
    push("output_norm.weight", {kEmbd}, fixture::inkling2::kF32);
    push("output_res_query.weight", {kEmbd}, fixture::inkling2::kF32);

    // Mix of low-bit expert types across blocks:
    // blocks 0-5: IQ1_S (type 19)
    // blocks 6-11: IQ2_S (type 22)
    // blocks 12-17: Q2_0 (type 42)
    // blocks 18-23: MXFP4 (type 39)
    for (uint32_t b = 0; b < 24; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        const bool is_swa = (b % 6u) != 5u;

        push(p + "attn_q.weight", {kEmbd, q_dim}, q_dense);
        push(p + "attn_k.weight", {kEmbd, kv_dim}, q_dense);
        push(p + "attn_v.weight", {kEmbd, kv_dim}, q_dense);
        push(p + "attn_output.weight", {q_dim, kEmbd}, q_dense);
        push(p + "attn_gate.weight", {kEmbd, q_dim}, q_dense);
        push(p + "attn_q_clip.weight", {kHeadDim, kHeads}, fixture::inkling2::kF32);
        push(p + "attn_sink_proj.weight", {kEmbd, kHeads}, bf_dense);
        push(p + "attn_rel.weight", {kEmbd, rel_dim}, q_dense);
        push(p + "attn_rel_bias.weight", {kRel, kRelExtent}, fixture::inkling2::kF32);
        push(p + "attn_rel_clip.weight", {kRel, kHeads}, fixture::inkling2::kF32);
        push(p + "attn_k_conv.weight", {4, kv_dim}, fixture::inkling2::kF32);
        push(p + "attn_v_conv.weight", {4, kv_dim}, fixture::inkling2::kF32);
        push(p + "attn_post_conv.weight", {4, kEmbd}, fixture::inkling2::kF32);
        push(p + "ffn_post_conv.weight", {4, kEmbd}, fixture::inkling2::kF32);
        push(p + "ffn_res_query.weight", {kEmbd}, fixture::inkling2::kF32);
        push(p + "ffn_norm.weight", {kEmbd}, fixture::inkling2::kF32);
        push(p + "ffn_gate_inp.weight", {kEmbd, kExperts}, fixture::inkling2::kF32);
        push(p + "exp_probs_b.bias", {kExperts}, fixture::inkling2::kF32);

        // Select expert type based on block range
        uint32_t exp_type = 0;
        if (b < 6) exp_type = 19;       // IQ1_S
        else if (b < 12) exp_type = 22; // IQ2_S
        else if (b < 18) exp_type = 42; // Q2_0
        else exp_type = 39;             // MXFP4

        push(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFf, kExperts}, exp_type);
        push(p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts}, exp_type);
        // Note: only NVFP4 has .scale tensors; these low-bit types do not

        if (is_swa) {
            push(p + "attn_norm.weight", {kEmbd}, fixture::inkling2::kF32);
        } else {
            push(p + "attn_q_inp_norm.weight", {kEmbd}, fixture::inkling2::kF32);
            push(p + "attn_k_inp_norm.weight", {kEmbd}, fixture::inkling2::kF32);
            push(p + "attn_v_inp_norm.weight", {kEmbd}, fixture::inkling2::kF32);
            push(p + "attn_k_conv_proj.weight", {kEmbd, dyn_dim}, bf_dense);
            push(p + "attn_v_conv_proj.weight", {kEmbd, dyn_dim}, bf_dense);
        }
        if (b > 0) {
            push(p + "attn_res_query.weight",
                 is_swa ? std::vector<uint64_t>{kEmbd} : std::vector<uint64_t>{kEmbd, 3}, fixture::inkling2::kF32);
        }
        if (b >= 6 && b < 18) {
            push(p + "loop_msg_query.weight", {kEmbd, 4}, fixture::inkling2::kF32);
            for (const char* c : {"q", "k", "v", "ffn"}) {
                push(p + "loop_" + c + "_ctrl_down.weight", {2 * kEmbd, kGateRank}, fixture::inkling2::kF32);
                push(p + "loop_" + c + "_ctrl_gain.weight", {kGateRank, kEmbd}, fixture::inkling2::kF32);
                push(p + "loop_" + c + "_ctrl_forget.weight", {kGateRank, kEmbd}, fixture::inkling2::kF32);
            }
        }
    }

    const fixture::Written wr = fixture::inkling2::write_synthetic(path, kv, ts);
    // Write minimal zero payloads for all tensors
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    require((bool) f, "could not open synthetic gguf to populate payloads");
    for (size_t i = 0; i < ts.size(); ++i) {
        size_t elems = 1;
        for (uint64_t d : ts[i].shape) elems *= (size_t) d;
        int el = 0, by = 0;
        if (!strata::block_geometry(ts[i].type, el, by)) {
            throw std::runtime_error("block_geometry failed for type " + std::to_string(ts[i].type));
        }
        size_t tensor_bytes = (elems / (size_t)el) * (size_t)by;
        std::vector<uint8_t> zeros(tensor_bytes, 0);
        f.seekp((std::streamoff) (wr.data_start + wr.offsets[i]));
        f.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize) zeros.size());
    }
    require((bool) f, "failed writing payloads to mixed lowbit gguf");
}

// ---- Standalone FP64 CPU oracle matching `inkling2.cpp` + `inkling2-loop.cpp`
float ue4m3_cpu(uint8_t x) {
    if (x == 0 || x == 0x7Fu) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = (exp == 0) ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}

std::vector<float> decode_tensor_f32(const strata::GgufFile& g, const strata::TensorInfo& ti) {
    size_t elems = 1;
    for (uint64_t d : ti.shape) elems *= (size_t) d;
    std::vector<float> out(elems);
    const uint8_t* p = g.tensor_data(ti);
    if (ti.type == 0) {
        std::memcpy(out.data(), p, elems * 4);
    } else if (ti.type == 30) {
        for (size_t i = 0; i < elems; ++i) out[i] = strata::bf16_to_fp32(strata::read_u16(p + 2 * i));
    } else if (ti.type == 8) {
        for (size_t i = 0; i < elems; i += 32) strata::dequantize_q8_0(p + (i / 32) * 34, out.data() + i);
    } else if (ti.type == 40) {
        static constexpr int8_t kFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        for (size_t b = 0; b < elems / 64; ++b) {
            const uint8_t* blk = p + b * 36;
            for (int s = 0; s < 4; ++s) {
                const float d = ue4m3_cpu(blk[s]);
                const uint8_t* sq = blk + 4 + s * 8;
                for (int j = 0; j < 8; ++j) {
                    out[b * 64 + s * 16 + j] = (float) kFp4[sq[j] & 0xfu] * d;
                    out[b * 64 + s * 16 + j + 8] = (float) kFp4[sq[j] >> 4] * d;
                }
            }
        }
    } else {
        throw std::runtime_error("oracle unsupported type " + std::to_string(ti.type));
    }
    return out;
}

std::vector<float> cpu_oracle_sequence(const strata::GgufFile& g, const std::vector<int32_t>& tokens,
                                       const strata::core::ModelGeometry& geom) {
    const auto visits = strata::core::InklingSession::build_visit_schedule(geom);
    const size_t n_slots = visits.size();
    const int n_embd = (int) geom.n_embd;
    const int n_head = (int) geom.n_head;
    const int n_head_kv = (int) geom.n_head_kv;
    const int head_dim = (int) geom.head_dim;
    const int kv_dim = n_head_kv * head_dim;
    const int n_rel = (int) geom.n_relative;
    const int ring_ch = (int) geom.n_sconv_channels();
    const float eps = geom.rms_eps;

    std::vector<std::vector<float>> rings(n_slots, std::vector<float>((size_t) 3 * ring_ch, 0.0f));
    std::vector<std::vector<std::vector<float>>> k_hist(n_slots), v_hist(n_slots);

    auto rms_norm = [&](const std::vector<float>& x, const std::vector<float>* w) {
        double sq = 0.0;
        for (float v : x) sq += (double) v * v;
        const double inv = 1.0 / std::sqrt(sq / (double) x.size() + eps);
        std::vector<float> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = (float) ((double) x[i] * inv * (w ? (double) (*w)[i] : 1.0));
        return y;
    };
    auto matvec = [](const std::vector<float>& W, const std::vector<float>& x, int n_in, int n_out) {
        std::vector<float> y((size_t) n_out, 0.0f);
        for (int o = 0; o < n_out; ++o) {
            double acc = 0.0;
            for (int i = 0; i < n_in; ++i) acc += (double) W[(size_t) o * n_in + i] * (double) x[(size_t) i];
            y[(size_t) o] = (float) acc;
        }
        return y;
    };
    auto mix = [&](const std::vector<std::vector<float>>& blks, const std::vector<float>& cur,
                   const std::vector<float>& query, int nq) {
        const size_t S = blks.size() + 1;
        std::vector<std::vector<float>> norms(S);
        for (size_t i = 0; i < blks.size(); ++i) norms[i] = rms_norm(blks[i], nullptr);
        norms[blks.size()] = rms_norm(cur, nullptr);
        const double scale = 1.0 / std::sqrt((double) n_embd);
        std::vector<std::vector<float>> out((size_t) nq, std::vector<float>((size_t) n_embd, 0.0f));
        for (int q = 0; q < nq; ++q) {
            std::vector<double> lg(S);
            double ml = -1e300;
            for (size_t s = 0; s < S; ++s) {
                double d = 0.0;
                for (int c = 0; c < n_embd; ++c) d += (double) norms[s][c] * query[(size_t) q * n_embd + c];
                lg[s] = d * scale;
                ml = std::max(ml, lg[s]);
            }
            double wsum = 0.0;
            std::vector<double> w(S);
            for (size_t s = 0; s < S; ++s) { w[s] = std::exp(lg[s] - ml); wsum += w[s]; }
            for (size_t s = 0; s < S; ++s)
                for (int c = 0; c < n_embd; ++c) out[q][c] += (float) ((w[s] / wsum) * norms[s][c]);
        }
        return out;
    };
    auto control = [&](const std::vector<float>& inp, const std::vector<float>& msg, int p, int c) {
        const char* cn[4] = {"q", "k", "v", "ffn"};
        const std::string base = "blk." + std::to_string(p) + ".loop_" + cn[c] + "_ctrl_";
        const auto wd = decode_tensor_f32(g, *g.find(base + "down.weight"));
        const auto wg = decode_tensor_f32(g, *g.find(base + "gain.weight"));
        const auto wf = decode_tensor_f32(g, *g.find(base + "forget.weight"));
        auto ni = rms_norm(inp, nullptr), nm = rms_norm(msg, nullptr);
        std::vector<float> cat((size_t) 2 * n_embd);
        std::copy(ni.begin(), ni.end(), cat.begin());
        std::copy(nm.begin(), nm.end(), cat.begin() + n_embd);
        auto gv = matvec(wd, cat, 2 * n_embd, (int) geom.loop_gate_rank);
        auto gn = matvec(wg, gv, (int) geom.loop_gate_rank, n_embd);
        auto fg = matvec(wf, gv, (int) geom.loop_gate_rank, n_embd);
        std::vector<float> out((size_t) n_embd);
        for (int i = 0; i < n_embd; ++i)
            out[i] = (1.0f - std::tanh(fg[i])) * inp[i] + std::tanh(gn[i]) * msg[i];
        return out;
    };
    auto convolve = [&](std::vector<float>& ring, int off, int ch, const std::vector<float>& x,
                        const std::vector<float>& sw, const std::vector<float>* dyn) {
        const double scale = 1.0 / std::sqrt(dyn ? 9.0 : 5.0);
        std::vector<float> out((size_t) ch);
        for (int c = 0; c < ch; ++c) {
            const float h0 = ring[0 * ring_ch + off + c], h1 = ring[1 * ring_ch + off + c],
                        h2 = ring[2 * ring_ch + off + c];
            double s = (double) h0 * sw[c * 4 + 0] + (double) h1 * sw[c * 4 + 1] +
                       (double) h2 * sw[c * 4 + 2] + (double) x[c] * sw[c * 4 + 3];
            if (dyn != nullptr) {
                const int h = c / head_dim;
                s += (double) (*dyn)[h * 4 + 0] * x[c] + (double) (*dyn)[h * 4 + 1] * h2 +
                     (double) (*dyn)[h * 4 + 2] * h1 + (double) (*dyn)[h * 4 + 3] * h0;
            }
            out[c] = (float) (((double) x[c] + s) * scale);
            ring[0 * ring_ch + off + c] = h1;
            ring[1 * ring_ch + off + c] = h2;
            ring[2 * ring_ch + off + c] = x[c];
        }
        return out;
    };
    auto clip = [&](std::vector<float> x, const std::vector<float>* sc, int nh, int hd, float thr) {
        for (int h = 0; h < nh; ++h) {
            double sq = 0.0;
            for (int c = 0; c < hd; ++c) {
                if (sc) x[h * hd + c] *= (*sc)[h * hd + c];
                sq += (double) x[h * hd + c] * x[h * hd + c];
            }
            const double norm = std::sqrt(sq);
            if (norm > thr)
                for (int c = 0; c < hd; ++c) x[h * hd + c] = (float) (x[h * hd + c] * thr / norm);
        }
        return x;
    };

    const auto tok_embd_all = decode_tensor_f32(g, *g.find("token_embd.weight"));
    const auto tok_norm = decode_tensor_f32(g, *g.find("token_embd_norm.weight"));
    const auto out_w = decode_tensor_f32(g, *g.find("output.weight"));
    const auto out_norm = decode_tensor_f32(g, *g.find("output_norm.weight"));
    const auto out_rq = decode_tensor_f32(g, *g.find("output_res_query.weight"));

    std::vector<float> final_logits;
    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const int pos = (int) ti;
        std::vector<float> cur(tok_embd_all.begin() + (ptrdiff_t) tokens[ti] * n_embd,
                               tok_embd_all.begin() + (ptrdiff_t) (tokens[ti] + 1) * n_embd);
        cur = rms_norm(cur, &tok_norm);

        std::vector<std::vector<float>> blks, bank;
        std::vector<float> prelude, bank_out;
        size_t prelude_blk_cnt = 0;
        bool saved_pre = false;

        for (const auto& v : visits) {
            const std::string pre = "blk." + std::to_string(v.physical) + ".";
            if (v.in_core && v.core_index == 0) {
                if (!saved_pre) { prelude = cur; prelude_blk_cnt = blks.size(); saved_pre = true; }
                if (v.pass > 0) {
                    bank.assign(blks.begin() + (ptrdiff_t) (prelude_blk_cnt + 1), blks.end());
                    bank_out = cur;
                    cur = prelude;
                    blks.resize(prelude_blk_cnt);
                }
            }
            const auto inpSA = cur;
            std::vector<std::vector<float>> msgs;
            if (v.message) msgs = mix(bank, bank_out, decode_tensor_f32(g, *g.find(pre + "loop_msg_query.weight")), 4);

            std::vector<std::vector<float>> ins(3, inpSA);
            if (v.physical > 0) {
                const auto rq = decode_tensor_f32(g, *g.find(pre + "attn_res_query.weight"));
                auto mx = mix(blks, inpSA, rq, v.is_swa ? 1 : 3);
                if (v.is_swa) ins = {mx[0], mx[0], mx[0]};
                else ins = std::move(mx);
            }
            if (v.message) for (int j = 0; j < 3; ++j) ins[j] = control(ins[j], msgs[j], v.physical, j);
            if (v.is_swa) {
                const auto nw = decode_tensor_f32(g, *g.find(pre + "attn_norm.weight"));
                for (int j = 0; j < 3; ++j) ins[j] = rms_norm(ins[j], &nw);
            } else {
                const auto nq = decode_tensor_f32(g, *g.find(pre + "attn_q_inp_norm.weight"));
                const auto nk = decode_tensor_f32(g, *g.find(pre + "attn_k_inp_norm.weight"));
                const auto nv = decode_tensor_f32(g, *g.find(pre + "attn_v_inp_norm.weight"));
                ins[0] = rms_norm(ins[0], &nq);
                ins[1] = rms_norm(ins[1], &nk);
                ins[2] = rms_norm(ins[2], &nv);
            }

            auto Q = matvec(decode_tensor_f32(g, *g.find(pre + "attn_q.weight")), ins[0], n_embd, n_head * head_dim);
            auto K = matvec(decode_tensor_f32(g, *g.find(pre + "attn_k.weight")), ins[1], n_embd, kv_dim);
            auto V = matvec(decode_tensor_f32(g, *g.find(pre + "attn_v.weight")), ins[2], n_embd, kv_dim);
            auto R = matvec(decode_tensor_f32(g, *g.find(pre + "attn_rel.weight")), ins[0], n_embd, n_head * n_rel);

            std::vector<float> kd, vd;
            if (!v.is_swa) {
                kd = matvec(decode_tensor_f32(g, *g.find(pre + "attn_k_conv_proj.weight")), ins[1], n_embd, 4 * n_head_kv);
                vd = matvec(decode_tensor_f32(g, *g.find(pre + "attn_v_conv_proj.weight")), ins[2], n_embd, 4 * n_head_kv);
            }
            K = convolve(rings[v.cache_slot], 0, kv_dim, K, decode_tensor_f32(g, *g.find(pre + "attn_k_conv.weight")),
                         v.is_swa ? nullptr : &kd);
            V = convolve(rings[v.cache_slot], kv_dim, kv_dim, V,
                         decode_tensor_f32(g, *g.find(pre + "attn_v_conv.weight")), v.is_swa ? nullptr : &vd);

            const auto qc = decode_tensor_f32(g, *g.find(pre + "attn_q_clip.weight"));
            const auto rc = decode_tensor_f32(g, *g.find(pre + "attn_rel_clip.weight"));
            Q = clip(Q, &qc, n_head, head_dim, geom.qk_clip);
            K = clip(K, nullptr, n_head_kv, head_dim, geom.qk_clip);
            for (int h = 0; h < n_head_kv; ++h) {
                const std::vector<float> vh(V.begin() + h * head_dim, V.begin() + (h + 1) * head_dim);
                const std::vector<float> vr = rms_norm(vh, nullptr);
                std::copy(vr.begin(), vr.end(), V.begin() + h * head_dim);
            }
            R = clip(R, &rc, n_head, n_rel, geom.relative_clip);
            if (!v.is_swa) {
                const float tau = 1.0f + geom.log_scale_alpha *
                                             std::log(std::max(1.0f, (float) (pos + 1) / (float) geom.log_scale_floor));
                for (float& f : Q) f *= tau;
                for (float& f : R) f *= tau;
            }
            k_hist[v.cache_slot].push_back(K);
            v_hist[v.cache_slot].push_back(V);

            const auto sinks = matvec(decode_tensor_f32(g, *g.find(pre + "attn_sink_proj.weight")), ins[0], n_embd, n_head);
            const auto gate = matvec(decode_tensor_f32(g, *g.find(pre + "attn_gate.weight")), ins[0], n_embd, n_head * head_dim);
            const auto rb = decode_tensor_f32(g, *g.find(pre + "attn_rel_bias.weight"));

            const int ws = v.is_swa ? std::max(0, pos - kSwa + 1) : 0;
            std::vector<float> attn_out((size_t) n_head * head_dim, 0.0f);
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / (n_head / n_head_kv);
                std::vector<double> lg;
                double ml = 0.0;
                for (int pk = ws; pk <= pos; ++pk) {
                    double dqk = 0.0;
                    for (int d = 0; d < head_dim; ++d)
                        dqk += (double) Q[h * head_dim + d] * k_hist[v.cache_slot][pk][kvh * head_dim + d];
                    const int dist = pos - pk;
                    double b = 0.0;
                    if (dist < kRelExtent)
                        for (int rl = 0; rl < n_rel; ++rl) b += (double) rb[dist * n_rel + rl] * R[h * n_rel + rl];
                    const double s = dqk / std::sqrt((double) head_dim) + b - sinks[h];
                    lg.push_back(s);
                    ml = std::max(ml, s);
                }
                double denom = std::exp(-ml);
                std::vector<double> pr(lg.size());
                for (size_t j = 0; j < lg.size(); ++j) { pr[j] = std::exp(lg[j] - ml); denom += pr[j]; }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (size_t j = 0; j < lg.size(); ++j)
                        acc += (pr[j] / denom) * v_hist[v.cache_slot][ws + j][kvh * head_dim + d];
                    const double gval = 1.0 / (1.0 + std::exp(-(double) gate[h * head_dim + d]));
                    attn_out[h * head_dim + d] = (float) (acc * gval);
                }
            }
            cur = matvec(decode_tensor_f32(g, *g.find(pre + "attn_output.weight")), attn_out, n_head * head_dim, n_embd);
            cur = convolve(rings[v.cache_slot], 2 * kv_dim, n_embd, cur,
                           decode_tensor_f32(g, *g.find(pre + "attn_post_conv.weight")), nullptr);

            if ((v.physical % geom.attn_res_block_size) == 0) blks.push_back(inpSA);
            else for (int i = 0; i < n_embd; ++i) cur[i] += inpSA[i];

            const auto ffn_inp = cur;
            cur = mix(blks, ffn_inp, decode_tensor_f32(g, *g.find(pre + "ffn_res_query.weight")), 1)[0];
            if (v.message) cur = control(cur, msgs[3], v.physical, 3);
            const auto fn = decode_tensor_f32(g, *g.find(pre + "ffn_norm.weight"));
            cur = rms_norm(cur, &fn);

            const auto rl = matvec(decode_tensor_f32(g, *g.find(pre + "ffn_gate_inp.weight")), cur, n_embd, kExperts);
            const auto eb = decode_tensor_f32(g, *g.find(pre + "exp_probs_b.bias"));
            std::vector<float> pr(kExperts), sel(kExperts);
            for (int e = 0; e < kExperts; ++e) {
                pr[e] = 1.0f / (1.0f + std::exp(-rl[e]));
                sel[e] = pr[e] + eb[e];
            }
            std::vector<int> ord(kExperts);
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + kExpertsUsed, ord.end(), [&](int a, int b) {
                return sel[a] != sel[b] ? sel[a] > sel[b] : a < b;
            });
            double ps = 0.0;
            for (int r = 0; r < kExpertsUsed; ++r) ps += pr[ord[r]];
            const auto gu_all = decode_tensor_f32(g, *g.find(pre + "ffn_gate_up_exps.weight"));
            const auto dn_all = decode_tensor_f32(g, *g.find(pre + "ffn_down_exps.weight"));
            const auto* gs_t = g.find(pre + "ffn_gate_up_exps.scale");
            const auto* ds_t = g.find(pre + "ffn_down_exps.scale");
            const auto gs_v = gs_t ? decode_tensor_f32(g, *gs_t) : std::vector<float>(kExperts, 1.0f);
            const auto ds_v = ds_t ? decode_tensor_f32(g, *ds_t) : std::vector<float>(kExperts, 1.0f);

            std::vector<float> moe_out((size_t) n_embd, 0.0f);
            for (int r = 0; r < kExpertsUsed; ++r) {
                const int e = ord[r];
                const float w = (float) (pr[e] / (ps + 1e-20) * geom.expert_weights_scale);
                std::vector<float> hid(kFf);
                for (int f = 0; f < kFf; ++f) {
                    double dg = 0.0, du = 0.0;
                    for (int c = 0; c < n_embd; ++c) {
                        dg += (double) cur[c] * gu_all[(size_t) (e * 2 * kFf + f) * n_embd + c];
                        du += (double) cur[c] * gu_all[(size_t) (e * 2 * kFf + kFf + f) * n_embd + c];
                    }
                    const double gf = dg * gs_v[e], uf = du * gs_v[e];
                    const double sig = 1.0 / (1.0 + std::exp(-gf));
                    hid[f] = (float) ((4.0 * std::tanh(gf / 4.0) * sig) * (25.0 * std::tanh(uf / 25.0)));
                }
                for (int o = 0; o < n_embd; ++o) {
                    double dd = 0.0;
                    for (int f = 0; f < kFf; ++f) dd += (double) hid[f] * dn_all[(size_t) (e * n_embd + o) * kFf + f];
                    moe_out[o] += w * (float) (dd * ds_v[e]);
                }
            }
            cur = convolve(rings[v.cache_slot], 2 * kv_dim + n_embd, n_embd, moe_out,
                           decode_tensor_f32(g, *g.find(pre + "ffn_post_conv.weight")), nullptr);
            for (int i = 0; i < n_embd; ++i) cur[i] += ffn_inp[i];
        }

        auto out_m = rms_norm(mix(blks, cur, out_rq, 1)[0], &out_norm);
        auto lgt = matvec(out_w, out_m, n_embd, kVocabPad);
        for (int i = 0; i < kVocabUnpad; ++i) final_logits.push_back(30.0f * std::tanh(lgt[i] / 30.0f));
    }
    return final_logits;
}

void assert_close(const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol,
                  const char* label) {
    require(got.size() == ref.size(), std::string(label) + ": logit count mismatch");
    double max_abs = 0.0, max_rel = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]), std::string(label) + ": non-finite logit");
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        const double r = d / std::max(1.0, std::fabs((double) ref[i]));
        if (d > max_abs) {
            max_abs = d;
            max_rel = r;
            worst_i = i;
        }
    }
    if (max_abs > (double) atol + (double) rtol * std::fabs((double) ref[worst_i])) {
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s: max_abs=%.3e max_rel=%.3e at %zu (got %.7g ref %.7g)", label, max_abs,
                      max_rel, worst_i, got[worst_i], ref[worst_i]);
        throw std::runtime_error(msg);
    }
    std::printf("  ok %-34s max_abs=%.3e max_rel=%.3e (idx=%zu)\n", label, max_abs, max_rel, worst_i);
}

struct ProcessResult {
    int exit_code = -1;
    std::string output;
};

ProcessResult run_process_with_stdin(const std::string& exe, const std::vector<std::string>& args,
                                       const std::string* stdin_data) {
    int outpipe[2];
    int inpipe[2] = {-1, -1};
    require(::pipe(outpipe) == 0, "pipe() failed");
    if (stdin_data != nullptr) require(::pipe(inpipe) == 0, "stdin pipe() failed");
    const pid_t pid = ::fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        ::close(outpipe[0]);
        ::dup2(outpipe[1], STDOUT_FILENO);
        ::dup2(outpipe[1], STDERR_FILENO);
        ::close(outpipe[1]);
        if (stdin_data != nullptr) {
            ::close(inpipe[1]);
            ::dup2(inpipe[0], STDIN_FILENO);
            ::close(inpipe[0]);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char*>(exe.c_str()));
        for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(exe.c_str(), argv.data());
        ::_exit(127);
    }
    ::close(outpipe[1]);
    if (stdin_data != nullptr) {
        ::close(inpipe[0]);
        size_t off = 0;
        while (off < stdin_data->size()) {
            const ssize_t w = ::write(inpipe[1], stdin_data->data() + off, stdin_data->size() - off);
            if (w <= 0) break;
            off += (size_t) w;
        }
        ::close(inpipe[1]);
    }
    ProcessResult res;
    char buf[1024];
    for (;;) {
        const ssize_t n = ::read(outpipe[0], buf, sizeof buf);
        if (n <= 0) break;
        res.output.append(buf, (size_t) n);
    }
    ::close(outpipe[0]);
    int status = 0;
    require(::waitpid(pid, &status, 0) == pid, "waitpid() failed");
    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return res;
}

ProcessResult run_process(const std::string& exe, const std::vector<std::string>& args) {
    return run_process_with_stdin(exe, args, nullptr);
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(start, nl - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
        start = nl + 1;
    }
    return lines;
}

void assert_all_finite(const std::vector<float>& vals, size_t expected_size, const char* label) {
    require(vals.size() == expected_size, std::string(label) + ": unexpected logit count");
    for (float v : vals) require(std::isfinite(v), std::string(label) + ": non-finite logit");
    std::printf("  ok %-34s all %zu logits finite\n", label, vals.size());
}

}  // namespace

int main() {
    // Verify Qwen defaults are untouched while Inkling Mini presets match design doc.
    {
        const strata::core::ModelGeometry qw;
        require(!qw.is_inkling && qw.n_embd == 2560 && qw.n_layers == 48 && qw.qsa_interval == 4,
                "ModelGeometry Qwen defaults changed");
        const auto ink = strata::core::ModelGeometry::inkling2_mini();
        require(ink.is_inkling && ink.n_phys == 24 && ink.n_visits() == 48 && ink.n_sconv_channels() == 6656,
                "ModelGeometry::inkling2_mini mismatch");

        const strata::plan::Geometry pq;
        require(!pq.is_inkling && pq.n_layers == 48 && pq.head_dim == 256 && pq.n_kv_heads == 2,
                "plan::Geometry Qwen defaults changed");
        const auto pink = strata::plan::Geometry::inkling2_mini();
        require(pink.is_inkling && pink.n_swa_slots == 40 && pink.n_full_slots == 8 &&
                    strata::plan::state_bytes(pq) > 0 && strata::plan::kv_bytes_per_token(pink) > 0,
                "plan::Geometry::inkling2_mini mismatch");
        std::printf("  ok %-34s geometry + plan defaults intact\n", "geometry_and_plan");
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("inkling_session_parity: skipped (no CUDA device available)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;
    std::printf("inkling_session_parity: running on GPU 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    try {
        TempDir dir;
        const std::vector<int32_t> tokens{1, 17, 42};
        const fs::path f32_gguf = dir.path / "inkling2-f32_dense.gguf";
        const fs::path q8_gguf = dir.path / "inkling2-q8_bf16_dense.gguf";
        build_runnable_gguf(f32_gguf, false);
        build_runnable_gguf(q8_gguf, true);

        auto run_case = [&](const char* tag, const fs::path& gguf_path,
                            const strata::core::InklingHelperConfig* helper_cfg, float tok0_tol, float seq_tol,
                            std::vector<float>* out_seq = nullptr) {
            strata::core::InklingSession session;
            std::string err;
            require(session.open(gguf_path.string(), /*max_context=*/64, /*swa_kv_cap=*/32, /*kv_q8=*/false, err, 8,
                                 helper_cfg),
                    err);
            require(session.visits().size() == 48, "expected 48 visits");
            require(session.visits()[6].cache_slot == 6 && session.visits()[18].cache_slot == 24 &&
                        session.visits()[30].cache_slot == 36 && session.visits()[42].cache_slot == 18,
                    "unexpected loop cache slot schedule");

            const std::vector<float> ref_all = cpu_oracle_sequence(*session.gguf(), tokens, session.geometry());

            // 1. Sequential 1-token decode over 3 positions (all 48 visits per token).
            std::vector<float> seq_logits;
            for (size_t i = 0; i < tokens.size(); ++i) {
                std::vector<float> step_logits;
                require(session.forward_tokens(&tokens[i], 1, (int64_t) i, step_logits, err), err);
                require((int) step_logits.size() == kVocabUnpad, "unexpected unpadded logit count");
                seq_logits.insert(seq_logits.end(), step_logits.begin(), step_logits.end());
            }
            assert_close(std::vector<float>(seq_logits.begin(), seq_logits.begin() + kVocabUnpad),
                         std::vector<float>(ref_all.begin(), ref_all.begin() + kVocabUnpad), tok0_tol, tok0_tol,
                         (std::string(tag) + "_tok0").c_str());
            assert_close(seq_logits, ref_all, seq_tol, seq_tol, (std::string(tag) + "_seq3").c_str());

            // 2. Small-batch (n_tokens = 2) parity after reset(), both vs oracle and vs sequential decode.
            require(session.reset(err), err);
            std::vector<float> batch_logits;
            require(session.forward_tokens(tokens.data(), 2, 0, batch_logits, err), err);
            const std::vector<float> ref_first2(ref_all.begin(), ref_all.begin() + 2 * kVocabUnpad);
            const std::vector<float> seq_first2(seq_logits.begin(), seq_logits.begin() + 2 * kVocabUnpad);
            assert_close(batch_logits, ref_first2, seq_tol, seq_tol, (std::string(tag) + "_batch2").c_str());
            assert_close(batch_logits, seq_first2, 1e-4f, 1e-4f, (std::string(tag) + "_batch2_vs_seq").c_str());

            if (helper_cfg != nullptr) {
                require(session.foreign_experts() != nullptr, "expected active ForeignExperts helper");
                require(session.moe_helper_evals() > 0, "expected helper worker evaluations > 0");
                if (helper_cfg->max_slots == 0)
                    require(session.moe_cpu_fallback_evals() == 0, "expected no CPU fallback: helper owns all experts");
                else
                    require(session.moe_cpu_fallback_evals() > 0, "expected CPU fallback for helper misses");
            } else {
                require(session.foreign_experts() == nullptr && session.moe_helper_evals() == 0 &&
                            session.moe_cpu_fallback_evals() > 0,
                        "expected pure CPU MoE fallback when no helper is set");
            }
            if (out_seq) *out_seq = std::move(seq_logits);
        };

        // S5 parity without helper worker (CPU MoE fallback).
        std::vector<float> q8_no_helper_seq;
        run_case("f32_dense", f32_gguf, nullptr, 1e-4f, 2e-3f);
        run_case("q8_bf16_dense", q8_gguf, nullptr, 6e-3f, 2e-2f, &q8_no_helper_seq);

        // S6 ForeignExperts offload parity + deterministic mock helper test.
        const std::string mock_path = STRATA_INKLING2_MOCK_HELPER_PATH;
        require(!mock_path.empty(), "STRATA_INKLING2_MOCK_HELPER_PATH not defined");
        std::string herr;
        std::shared_ptr<strata::core::HelperWorkerLibrary> helper_lib =
            strata::core::HelperWorkerLibrary::load(mock_path, herr);
        require((bool) helper_lib, herr);

        strata::core::InklingHelperConfig full_hcfg;
        full_hcfg.library = helper_lib;
        full_hcfg.device = 0;
        full_hcfg.max_slots = 0;
        full_hcfg.label = "MOCK0";
        run_case("f32_helper_full", f32_gguf, &full_hcfg, 1e-4f, 2e-3f);

        strata::core::InklingHelperConfig part_hcfg = full_hcfg;
        part_hcfg.max_slots = 40;
        run_case("f32_helper_partial40", f32_gguf, &part_hcfg, 1e-4f, 2e-3f);

        // Direct helper vs non-helper parity across 8-token batch + 10-token (8+2) chunked forward and reset().
        {
            const std::vector<int32_t> long_prompt{1, 17, 42, 5, 9, 13, 21, 33, 44, 55};
            auto run_chunked = [&](const fs::path& gguf_path, const strata::core::InklingHelperConfig* hcfg,
                                   bool kv_q8) -> std::vector<float> {
                strata::core::InklingSession sess;
                require(sess.open(gguf_path.string(), 64, 32, kv_q8, herr, 8, hcfg), herr);
                std::vector<float> l8, l2, l8_again;
                require(sess.forward_tokens(long_prompt.data(), 8, 0, l8, herr), herr);
                require(sess.forward_tokens(long_prompt.data() + 8, 2, 8, l2, herr), herr);
                require(sess.reset(herr), herr);
                require(sess.forward_tokens(long_prompt.data(), 8, 0, l8_again, herr), herr);
                assert_close(l8_again, l8, 1e-5f, 1e-5f, "reset_repeat_batch8");
                std::vector<float> all = std::move(l8);
                all.insert(all.end(), l2.begin(), l2.end());
                return all;
            };
            const auto q8_cpu_10 = run_chunked(q8_gguf, nullptr, true);
            const auto q8_hlp_full_10 = run_chunked(q8_gguf, &full_hcfg, true);
            const auto q8_hlp_part_10 = run_chunked(q8_gguf, &part_hcfg, true);
            assert_close(q8_hlp_full_10, q8_cpu_10, 1e-4f, 1e-4f, "q8_kvq8_helper_full_vs_cpu_10");
            assert_close(q8_hlp_part_10, q8_cpu_10, 1e-4f, 1e-4f, "q8_kvq8_helper_part40_vs_cpu_10");
        }

        {
            setenv("INKLING2_MOCK_DETERMINISTIC", "1", 1);
            strata::core::InklingSession det_sess;
            require(det_sess.open(q8_gguf.string(), 64, 32, false, herr, 8, &full_hcfg), herr);
            unsetenv("INKLING2_MOCK_DETERMINISTIC");
            std::vector<float> det_logits;
            require(det_sess.forward_tokens(tokens.data(), 2, 0, det_logits, herr), herr);
            assert_all_finite(det_logits, (size_t) (2 * kVocabUnpad), "q8_helper_deterministic_finite");
            // With Q8_0 support in the helper, all blocks (0-23) should be handled by the helper.
            // No CPU fallback should occur for Q8_0 blocks anymore.
            require(det_sess.moe_helper_evals() > 0 && det_sess.moe_cpu_fallback_evals() == 0,
                    "expected all helper evals with zero CPU fallback (Q8_0 now supported)");
            double max_diff_from_cpu = 0.0;
            for (size_t i = 0; i < det_logits.size(); ++i) {
                max_diff_from_cpu = std::max(max_diff_from_cpu, std::fabs((double) det_logits[i] - q8_no_helper_seq[i]));
            }
            require(max_diff_from_cpu > 1e-3, "deterministic mock helper outputs did not affect session logits");
            std::printf("  ok %-34s helper_evals=%lld cpu_fallback_evals=%lld diff_vs_no_helper=%.3e\n", "q8_helper_consumed",
                        (long long) det_sess.moe_helper_evals(), (long long) det_sess.moe_cpu_fallback_evals(), max_diff_from_cpu);
        }

        // S7: Mixed low-bit expert types (IQ1_S, IQ2_S, Q2_0, MXFP4) with helper worker
        {
            const fs::path mixed_gguf = dir.path / "inkling2-mixed_lowbit_experts.gguf";
            build_mixed_lowbit_gguf(mixed_gguf);

            // The mock helper only evaluates NVFP4/Q8_0 exactly; use its deterministic path here
            // (this test checks slot admission and finite logits, not mathematical parity).
            setenv("INKLING2_MOCK_DETERMINISTIC", "1", 1);
            strata::core::InklingSession mixed_sess;
            require(mixed_sess.open(mixed_gguf.string(), 64, 32, false, herr, 8, &full_hcfg), herr);

            // Verify all expert blocks were accepted by the helper (zero CPU fallback)
            require(mixed_sess.foreign_experts() != nullptr, "expected active ForeignExperts helper for mixed lowbit");

            std::vector<float> mixed_logits;
            require(mixed_sess.forward_tokens(tokens.data(), (int) tokens.size(), 0, mixed_logits, herr), herr);
            require(mixed_sess.moe_helper_evals() > 0, "expected helper worker evaluations for mixed lowbit");
            require(mixed_sess.moe_cpu_fallback_evals() == 0,
                    "expected zero CPU fallback: helper owns all low-bit experts (IQ1_S, IQ2_S, Q2_0, MXFP4)");
            assert_all_finite(mixed_logits, (size_t) ((int) tokens.size() * kVocabUnpad), "mixed_lowbit_logits_finite");

            std::printf("  ok %-34s helper_evals=%lld cpu_fallback_evals=%lld (IQ1_S/IQ2_S/Q2_0/MXFP4 all admitted)\n",
                        "mixed_lowbit_helper",
                        (long long) mixed_sess.moe_helper_evals(), (long long) mixed_sess.moe_cpu_fallback_evals());
            unsetenv("INKLING2_MOCK_DETERMINISTIC");
        }

        // S6 minimal engine CLI checks via strata binary.
        const std::string strata_bin = STRATA_BINARY_PATH;
        require(!strata_bin.empty(), "STRATA_BINARY_PATH not defined");
        {
            const ProcessResult r_cpu =
                run_process(strata_bin, {"--inkling2", q8_gguf.string(), "--tokens", "1,17", "--max-new", "2",
                                         "--max-context", "64", "--greedy"});
            require(r_cpu.exit_code == 0 && r_cpu.output.find("inkling2: visits=48") != std::string::npos &&
                        r_cpu.output.find("helper_evals=0") != std::string::npos,
                    "CLI --inkling2 CPU fallback failed: " + r_cpu.output);
            std::printf("  ok %-34s %s", "cli_inkling2_cpu", r_cpu.output.c_str());

            const ProcessResult r_hlp =
                run_process(strata_bin, {"--inkling2", q8_gguf.string(), "--tokens", "1,17", "--max-new", "2",
                                         "--max-context", "64", "--greedy", "--helper-worker", mock_path,
                                         "--helper-device", "0", "--resident-experts"});
            require(r_hlp.exit_code == 0 && r_hlp.output.find("inkling2: visits=48") != std::string::npos &&
                        r_hlp.output.find("helper_evals=0 ") == std::string::npos,
                    "CLI --inkling2 --helper-worker --resident-experts failed: " + r_hlp.output);
            std::printf("  ok %-34s %s", "cli_inkling2_helper_resident", r_hlp.output.c_str());

            const ProcessResult r_bad =
                run_process(strata_bin, {"--inkling2", q8_gguf.string(), "--expert-cache-device1", "4",
                                         "--resident-experts"});
            require(r_bad.exit_code != 0, "expected --resident-experts + --expert-cache-device1 refusal");
            std::printf("  ok %-34s rejected CUDA remote cache with --resident-experts (rc=%d)\n",
                        "cli_inkling2_s2_refusal", r_bad.exit_code);

            // --serve protocol parity: prompt chunking (10 = 8 + 2), ERR without stray DONE, reset() between
            // requests, prefill-only GEN 0, clean QUIT, and helper vs non-helper token parity.
            const std::string serve_script =
                "GEN 3 temperature=1.0 seed=12345 1,17,42,5,9,13,21,33,44,55\n"
                "GEN 3 not_an_id\n"
                "GEN 3 temperature=1.0 seed=12345 1,17,42,5,9,13,21,33,44,55\n"
                "GEN 0 1,17\n"
                "QUIT\n";
            const ProcessResult s_cpu = run_process_with_stdin(
                strata_bin, {"--serve", "--inkling2", q8_gguf.string(), "--max-context", "64", "--kv", "int8"},
                &serve_script);
            const ProcessResult s_hlp = run_process_with_stdin(
                strata_bin,
                {"--serve", "--inkling2", q8_gguf.string(), "--max-context", "64", "--kv", "int8",
                 "--helper-worker", mock_path, "--helper-device", "0", "--resident-experts"},
                &serve_script);
            require(s_cpu.exit_code == 0, "serve CPU exit != 0: " + s_cpu.output);
            require(s_hlp.exit_code == 0, "serve helper exit != 0: " + s_hlp.output);

            auto extract_serve_protocol = [](const std::string& out) -> std::vector<std::string> {
                std::vector<std::string> proto;
                for (const std::string& l : split_lines(out)) {
                    if (l.rfind("READY ", 0) == 0 || l.rfind("T ", 0) == 0 || l.rfind("DONE ", 0) == 0 ||
                        l.rfind("ERR ", 0) == 0) {
                        // Normalize timing fields in DONE so CPU vs helper compare identically.
                        if (l.rfind("DONE ", 0) == 0) {
                            std::vector<std::string> parts;
                            size_t pos = 0;
                            while (pos < l.size()) {
                                size_t sp = l.find(' ', pos);
                                if (sp == std::string::npos) sp = l.size();
                                if (sp > pos) parts.push_back(l.substr(pos, sp - pos));
                                pos = sp + 1;
                            }
                            require(parts.size() == 6, "unexpected DONE field count: " + l);
                            proto.push_back(parts[0] + " " + parts[1] + " " + parts[2] + " " + parts[5]);
                        } else {
                            proto.push_back(l);
                        }
                    }
                }
                return proto;
            };

            const auto p_cpu = extract_serve_protocol(s_cpu.output);
            const auto p_hlp = extract_serve_protocol(s_hlp.output);
            require(p_cpu.size() == 11, "unexpected serve protocol line count: " + s_cpu.output);
            require(p_cpu[0] == "READY 64", "missing READY 64");
            require(p_cpu[4] == "DONE 3 10 length", "unexpected first DONE: " + p_cpu[4]);
            require(p_cpu[5] == "ERR bad token ids", "expected ERR on bad token ids: " + p_cpu[5]);
            require(p_cpu[6] == p_cpu[1] && p_cpu[7] == p_cpu[2] && p_cpu[8] == p_cpu[3],
                    "serve reset() repeat request diverged");
            require(p_cpu[9] == "DONE 3 10 length", "unexpected second DONE: " + p_cpu[9]);
            require(p_cpu[10] == "DONE 0 2 length", "unexpected GEN 0 DONE: " + p_cpu[10]);
            require(p_cpu == p_hlp, "serve CPU vs helper protocol/token mismatch:\nCPU:\n" + s_cpu.output +
                                        "\nHLP:\n" + s_hlp.output);
            std::printf("  ok %-34s tokens=[%s, %s, %s] (CPU == helper)\n", "serve_inkling2_parity",
                        p_cpu[1].c_str(), p_cpu[2].c_str(), p_cpu[3].c_str());
        }

        // CUDA0 primary cache versus CPU MoE. Token 0 is bitwise. An 8-token batch stays inside the
        // existing q8 sequence tolerance (2e-2). Later greedy ids on this fixture are not compared: the
        // top-2 margin is smaller than the accumulated expert error, so a token id can flip with no
        // reset bug. reset() is checked by requiring the second GEN to repeat the first.
        {
            strata::core::InklingPrimaryConfig pcfg;
            pcfg.max_slots = -1;
            pcfg.adapt_every = 0;
            pcfg.reserve_mib = 128;
            const std::vector<int32_t> prompt{1, 17, 42, 5, 9, 13, 21, 33, 44, 55};

            strata::core::InklingSession cpu0;
            strata::core::InklingSession gpu0;
            require(cpu0.open(q8_gguf.string(), 64, 32, true, herr, 8), herr);
            require(gpu0.open(q8_gguf.string(), 64, 32, true, herr, 8, nullptr, &pcfg), herr);
            require(gpu0.primary_capacity() >= 384, "auto cache should hold the synthetic expert set");
            std::vector<float> a0, b0;
            require(cpu0.forward_tokens(prompt.data(), 1, 0, a0, herr), herr);
            require(gpu0.forward_tokens(prompt.data(), 1, 0, b0, herr), herr);
            assert_close(b0, a0, 1e-5f, 1e-5f, "primary_tok0");
            require(gpu0.moe_primary_evals() > 0 && gpu0.moe_cpu_fallback_evals() == 0,
                    "full primary cache should take every routed expert");

            strata::core::InklingSession cpu8;
            strata::core::InklingSession gpu8;
            require(cpu8.open(q8_gguf.string(), 64, 32, true, herr, 8), herr);
            require(gpu8.open(q8_gguf.string(), 64, 32, true, herr, 8, nullptr, &pcfg), herr);
            std::vector<float> a8, b8;
            require(cpu8.forward_tokens(prompt.data(), 8, 0, a8, herr), herr);
            require(gpu8.forward_tokens(prompt.data(), 8, 0, b8, herr), herr);
            assert_close(b8, a8, 2e-2f, 2e-2f, "primary_batch8");

            const std::string serve_script =
                "GEN 3 1,17,42,5,9,13,21,33,44,55\n"
                "GEN 3 1,17,42,5,9,13,21,33,44,55\n"
                "QUIT\n";
            const ProcessResult s_no_cache = run_process_with_stdin(
                strata_bin, {"--serve", "--inkling2", q8_gguf.string(), "--max-context", "64", "--kv", "int8"},
                &serve_script);
            const ProcessResult s_primary = run_process_with_stdin(
                strata_bin, {"--serve", "--inkling2", q8_gguf.string(), "--max-context", "64", "--kv", "int8",
                             "--expert-cache", "auto"},
                &serve_script);
            require(s_no_cache.exit_code == 0, "serve no-cache exit != 0: " + s_no_cache.output);
            require(s_primary.exit_code == 0, "serve primary exit != 0: " + s_primary.output);

            auto extract_tokens = [](const std::string& out) -> std::vector<std::string> {
                std::vector<std::string> tokens;
                for (const std::string& l : split_lines(out)) {
                    if (l.rfind("T ", 0) == 0) tokens.push_back(l);
                }
                return tokens;
            };
            const auto t_no_cache = extract_tokens(s_no_cache.output);
            const auto t_primary = extract_tokens(s_primary.output);
            require(t_no_cache.size() == 6, "expected 6 tokens (3 per GEN x 2 GEN): " + s_no_cache.output);
            require(t_primary.size() == 6, "expected 6 tokens with primary cache: " + s_primary.output);
            require(t_no_cache[0] == t_primary[0] && t_no_cache[3] == t_primary[3],
                    "prefill argmax diverged between no-cache and primary cache");
            require(t_no_cache[0] == t_no_cache[3] && t_no_cache[1] == t_no_cache[4] &&
                        t_no_cache[2] == t_no_cache[5],
                    "no-cache second GEN diverged from the first");
            require(t_primary[0] == t_primary[3] && t_primary[1] == t_primary[4] && t_primary[2] == t_primary[5],
                    "primary second GEN diverged from the first (reset bug)");
            std::printf("  ok %-34s first=%s primary_gen=%s,%s,%s\n", "serve_primary_cache_reset",
                        t_primary[0].c_str(), t_primary[0].c_str(), t_primary[1].c_str(), t_primary[2].c_str());
        }

        // Primary CUDA0 cache and the helper split one forward: loop slots stay on CUDA0, early NVFP4
        // blocks stay on the helper, Q8_0 blocks stay on the CPU. Logits must match the CPU-only session.
        {
            strata::core::InklingPrimaryConfig pcfg;
            pcfg.max_slots = 24;
            pcfg.adapt_every = 0;
            pcfg.include_non_loop = false;
            pcfg.include_q8_0 = false;
            strata::core::InklingHelperConfig hcfg = full_hcfg;
            hcfg.max_slots = 80;

            strata::core::InklingSession cpu_sess;
            strata::core::InklingSession split_sess;
            require(cpu_sess.open(f32_gguf.string(), 64, 32, false, herr, 8), herr);
            require(split_sess.open(f32_gguf.string(), 64, 32, false, herr, 8, &hcfg, &pcfg), herr);
            require(split_sess.primary_capacity() > 0, "primary cache did not allocate");
            require(split_sess.foreign_experts() != nullptr && split_sess.foreign_experts()->resident() > 0,
                    "helper did not take any experts");

            const std::vector<int32_t> prompt{1, 17, 42, 5, 9, 13, 21, 33, 44, 55};
            std::vector<float> cpu_logits;
            std::vector<float> split_logits;
            strata::core::InklingPrefillStats st_cpu;
            strata::core::InklingPrefillStats st_split;
            require(strata::core::inkling_prefill(cpu_sess, prompt.data(), (int64_t) prompt.size(), 0, cpu_logits, herr,
                                                 &st_cpu, 8, true),
                    herr);
            require(strata::core::inkling_prefill(split_sess, prompt.data(), (int64_t) prompt.size(), 0, split_logits,
                                                 herr, &st_split, 8, true),
                    herr);
            require(st_cpu.chunks == 2 && st_split.chunks == 2, "10-token prefill should be two chunks of 8");
            // FP32 primary dots on this f32-dense fixture: measured max_abs about 0.12 over 10 tokens.
            // A missed path moves logits by ~1, and the eval counters below still require all three devices.
            assert_close(split_logits, cpu_logits, 1.5e-1f, 1.5e-1f, "primary_helper_split_prefill");
            require(split_sess.moe_primary_evals() > 0, "primary CUDA0 path evaluated nothing");
            require(split_sess.moe_helper_evals() > 0, "helper path evaluated nothing");
            require(split_sess.moe_cpu_fallback_evals() > 0, "Q8_0 CPU fallback evaluated nothing");

            std::vector<float> token_logits;
            token_logits.reserve(cpu_logits.size());
            strata::core::InklingSession chunk_sess;
            require(chunk_sess.open(f32_gguf.string(), 64, 32, false, herr, 8, &hcfg, &pcfg), herr);
            for (int i = 0; i < (int) prompt.size(); ++i) {
                std::vector<float> one;
                require(chunk_sess.forward_tokens(prompt.data() + i, 1, i, one, herr), herr);
                token_logits.insert(token_logits.end(), one.begin(), one.end());
            }
            assert_close(split_logits, token_logits, 1e-4f, 1e-4f, "prefill_chunks_vs_token");
            std::printf("  ok %-34s primary=%lld helper=%lld cpu=%lld slots=%lld\n", "primary_helper_split",
                        (long long) split_sess.moe_primary_evals(), (long long) split_sess.moe_helper_evals(),
                        (long long) split_sess.moe_cpu_fallback_evals(), (long long) split_sess.primary_capacity());
        }

        std::printf("inkling_session_parity: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "inkling_session_parity: FAIL: %s\n", e.what());
        return 1;
    }
}
