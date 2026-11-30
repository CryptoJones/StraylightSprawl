// tests/core/inkling2_gguf_test.cpp - unit tests for S0 (inkling2_loop GGUF reader, architecture guard, and
// NVFP4/MXFP4/IQ1_S block geometry), using a < 5 MB synthetic GGUF fixture with no model download and no GPU.
#include "inkling2_gguf_fixture.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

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
               ("strata-inkling2-gguf-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void erase_kv(std::vector<fixture::Kv>& kv, const std::string& key) {
    kv.erase(std::remove_if(kv.begin(), kv.end(), [&](const auto& x) { return x.key == key; }), kv.end());
}

void set_kv_u32(std::vector<fixture::Kv>& kv, const std::string& key, uint64_t val) {
    for (auto& x : kv) {
        if (x.key == key) {
            x.type = 4;
            x.u = val;
            x.arr.clear();
            return;
        }
    }
    kv.push_back(fixture::u32(key, val));
}

void erase_tensor(std::vector<fixture::Tensor>& ts, const std::string& name) {
    ts.erase(std::remove_if(ts.begin(), ts.end(), [&](const auto& t) { return t.name == name; }), ts.end());
}

}  // namespace

int main() {
    std::printf("inkling2_gguf_test\n");

    // 1. Block geometry & tensor_payload_bytes() for NVFP4 (40), MXFP4 (39), IQ1_S (19) + existing types.
    {
        int el = 0, by = 0;
        check(strata::block_geometry(40, el, by) && el == 64 && by == 36, "block_geometry(NVFP4=40) == (64, 36)");
        check(strata::block_geometry(39, el, by) && el == 32 && by == 17, "block_geometry(MXFP4=39) == (32, 17)");
        check(strata::block_geometry(19, el, by) && el == 256 && by == 50, "block_geometry(IQ1_S=19) == (256, 50)");
        check(strata::block_geometry(42, el, by) && el == 64 && by == 18, "block_geometry(Q2_0=42) unchanged (64, 18)");

        // Real Inkling 2 Mini expert tensor dimensions
        const strata::TensorInfo nv_gu{"blk.0.ffn_gate_up_exps.weight", {2304, 2304, 128}, 40, 0};
        const strata::TensorInfo nv_d{"blk.0.ffn_down_exps.weight", {1152, 2304, 128}, 40, 0};
        const strata::TensorInfo mx_d{"blk.0.ffn_down_exps.weight", {1152, 2304, 128}, 39, 0};
        const strata::TensorInfo iq1_gu{"blk.0.ffn_gate_up_exps.weight", {2304, 2304, 128}, 19, 0};
        check(strata::tensor_payload_bytes(nv_gu) == 382205952ull,
              "tensor_payload_bytes(NVFP4 [2304,2304,128]) == 382,205,952");
        check(strata::tensor_payload_bytes(nv_d) == 191102976ull,
              "tensor_payload_bytes(NVFP4 [1152,2304,128]) == 191,102,976");
        check(strata::tensor_payload_bytes(mx_d) == 180486144ull,
              "tensor_payload_bytes(MXFP4 [1152,2304,128]) == 180,486,144");
        check(strata::tensor_payload_bytes(iq1_gu) == 132710400ull,
              "tensor_payload_bytes(IQ1_S [2304,2304,128]) == 132,710,400");

        // Non-block-aligned dim 0 must yield 0
        const strata::TensorInfo bad_nv{"bad", {1152, 1}, 19, 0};   // 1152 % 256 != 0 for IQ1_S
        const strata::TensorInfo bad_nv2{"bad2", {32, 1}, 40, 0};    // 32 % 64 != 0 for NVFP4
        const strata::TensorInfo bad_mx{"bad3", {16, 1}, 39, 0};     // 16 % 32 != 0 for MXFP4
        check(strata::tensor_payload_bytes(bad_nv) == 0, "IQ1_S rejects dim0=1152 (not multiple of 256)");
        check(strata::tensor_payload_bytes(bad_nv2) == 0, "NVFP4 rejects dim0=32 (not multiple of 64)");
        check(strata::tensor_payload_bytes(bad_mx) == 0, "MXFP4 rejects dim0=16 (not multiple of 32)");
    }

    // 2. Synthetic inkling2_loop GGUF (< 5 MB): accepted under Inkling2Loop, rejected under Qwen4Exp.
    {
        TempDir dir;
        const fs::path gguf_path = dir.path / "inkling2-synthetic.gguf";
        const auto kv = fixture::inkling2::default_kv(/*array_heads=*/true);
        const auto ts = fixture::inkling2::default_tensors();
        check(ts.size() == 744, "synthetic fixture generates all 744 tensors");
        const auto written = fixture::inkling2::write_synthetic(gguf_path, kv, ts);
        check(written.size < 5ull * 1024ull * 1024ull,
              "synthetic GGUF is < 5 MB (" + std::to_string(written.size) + " B)");

        strata::GgufFile g(gguf_path.string());
        const std::string ok_ink = strata::check_architecture(g, strata::ArchKind::Inkling2Loop);
        check(ok_ink.empty(), "ArchKind::Inkling2Loop accepts synthetic GGUF" +
                                  (ok_ink.empty() ? std::string() : ": " + ok_ink));

        const std::string rej_qwen_default = strata::check_architecture(g);
        const std::string rej_qwen_explicit = strata::check_architecture(g, strata::ArchKind::Qwen4Exp);
        check(!rej_qwen_default.empty() && rej_qwen_default.find("qwen4exp") != std::string::npos,
              "default check_architecture() rejects inkling2_loop");
        check(rej_qwen_explicit == rej_qwen_default, "ArchKind::Qwen4Exp matches default guard");

        // Looped tensor names blk.{6..17}.loop_* present
        bool all_loop_present = true;
        for (int b = 6; b < 18; ++b) {
            const std::string p = "blk." + std::to_string(b) + ".";
            all_loop_present &= g.find(p + "loop_msg_query.weight") != nullptr;
            for (const char* c : {"q", "k", "v", "ffn"}) {
                all_loop_present &= g.find(p + "loop_" + c + "_ctrl_down.weight") != nullptr;
                all_loop_present &= g.find(p + "loop_" + c + "_ctrl_gain.weight") != nullptr;
                all_loop_present &= g.find(p + "loop_" + c + "_ctrl_forget.weight") != nullptr;
            }
        }
        check(all_loop_present, "all 156 looped tensors blk.{6..17}.loop_* present");

        // NVFP4 .scale siblings present on blk.{0..19}
        bool all_scales_present = true;
        for (int b = 0; b < 20; ++b) {
            const std::string p = "blk." + std::to_string(b) + ".";
            const auto* gu = g.find(p + "ffn_gate_up_exps.weight");
            const auto* gus = g.find(p + "ffn_gate_up_exps.scale");
            const auto* d = g.find(p + "ffn_down_exps.weight");
            const auto* ds = g.find(p + "ffn_down_exps.scale");
            all_scales_present &= gu && gu->type == 40 && gus && gus->type == 0 &&
                                  d && d->type == 40 && ds && ds->type == 0;
        }
        check(all_scales_present, "NVFP4 .scale F32 siblings found on blk.{0..19}");
    }

    // 3. Scalar head_count / head_count_kv variant is also accepted.
    {
        TempDir dir;
        const fs::path gguf_path = dir.path / "inkling2-scalar-heads.gguf";
        fixture::inkling2::write_synthetic(gguf_path, fixture::inkling2::default_kv(false),
                                           fixture::inkling2::default_tensors());
        strata::GgufFile g(gguf_path.string());
        check(strata::check_architecture(g, strata::ArchKind::Inkling2Loop).empty(),
              "Inkling2Loop accepts scalar attention.head_count / head_count_kv");
    }

    // 4. Negative tests: metadata mismatches, missing looped tensor, missing/invalid NVFP4 .scale.
    {
        TempDir dir;
        auto check_rejected = [&](const std::string& tag, auto mutator, const std::string& needle) {
            auto kv = fixture::inkling2::default_kv(true);
            auto ts = fixture::inkling2::default_tensors();
            mutator(kv, ts);
            const fs::path p = dir.path / (tag + ".gguf");
            fixture::inkling2::write_synthetic(p, kv, ts);
            strata::GgufFile g(p.string());
            const std::string err = strata::check_architecture(g, strata::ArchKind::Inkling2Loop);
            check(!err.empty() && err.find(needle) != std::string::npos,
                  "rejects " + tag + " (got: '" + err + "')");
        };

        check_rejected("wrong_block_count",
                       [](auto& kv, auto&) { set_kv_u32(kv, "inkling2_loop.block_count", 48); }, "block_count");
        check_rejected("wrong_hidden",
                       [](auto& kv, auto&) { set_kv_u32(kv, "inkling2_loop.embedding_length", 2560); },
                       "embedding_length");
        check_rejected("wrong_expert_count",
                       [](auto& kv, auto&) { set_kv_u32(kv, "inkling2_loop.expert_count", 512); }, "expert_count");
        check_rejected("wrong_expert_used",
                       [](auto& kv, auto&) { set_kv_u32(kv, "inkling2_loop.expert_used_count", 10); },
                       "expert_used_count");
        check_rejected("wrong_head_count_elem",
                       [](auto& kv, auto&) {
                           erase_kv(kv, "inkling2_loop.attention.head_count");
                           std::vector<int32_t> h(24, 24);
                           h[5] = 16;
                           kv.push_back(fixture::arr_i32("inkling2_loop.attention.head_count", h));
                       },
                       "head_count[5]");
        check_rejected("wrong_head_count_kv",
                       [](auto& kv, auto&) { set_kv_u32(kv, "inkling2_loop.attention.head_count_kv", 2); },
                       "head_count_kv");
        check_rejected("wrong_loop_start",
                       [](auto& kv, auto&) { set_kv_u32(kv, "inkling2_loop.loop.start", 4); }, "loop.start");
        check_rejected("wrong_loop_end",
                       [](auto& kv, auto&) { set_kv_u32(kv, "inkling2_loop.loop.end", 20); }, "loop.end");
        check_rejected("wrong_loop_count",
                       [](auto& kv, auto&) { set_kv_u32(kv, "inkling2_loop.loop.count", 2); }, "loop.count");
        check_rejected("missing_loop_tensor",
                       [](auto&, auto& ts) { erase_tensor(ts, "blk.12.loop_ffn_ctrl_gain.weight"); },
                       "blk.12.loop_ffn_ctrl_gain.weight");
        check_rejected("missing_nvfp4_scale",
                       [](auto&, auto& ts) { erase_tensor(ts, "blk.7.ffn_gate_up_exps.scale"); },
                       "blk.7.ffn_gate_up_exps.scale");
        check_rejected("bad_nvfp4_scale_shape",
                       [](auto&, auto& ts) {
                           for (auto& t : ts)
                               if (t.name == "blk.7.ffn_down_exps.scale") t.shape = {64};
                       },
                       "blk.7.ffn_down_exps.scale");
        check_rejected("missing_full_attn_conv_proj",
                       [](auto&, auto& ts) { erase_tensor(ts, "blk.11.attn_k_conv_proj.weight"); },
                       "blk.11.attn_k_conv_proj.weight");
    }

    // 5. Qwen4Exp guard still accepts a minimal valid qwen4exp GGUF unchanged.
    {
        TempDir dir;
        const fs::path p = dir.path / "qwen4exp-ok.gguf";
        std::vector<fixture::Kv> kv = {
            fixture::str("general.architecture", "qwen4exp"),
            fixture::u32("qwen4exp.block_count", 48),
            fixture::u32("qwen4exp.embedding_length", 2560),
            fixture::u32("qwen4exp.expert_count", 512),
            fixture::u32("qwen4exp.expert_used_count", 10),
            fixture::u32("qwen4exp.attention.head_count", 24),
            fixture::u32("qwen4exp.attention.head_count_kv", 2),
        };
        fixture::write(p, kv, {{"output.weight", {64, 4}, fixture::inkling2::kQ8_0, 1}});
        strata::GgufFile g(p.string());
        check(strata::check_architecture(g).empty(), "qwen4exp still accepted by default guard");
        check(strata::check_architecture(g, strata::ArchKind::Qwen4Exp).empty(),
              "qwen4exp accepted by ArchKind::Qwen4Exp");
        check(!strata::check_architecture(g, strata::ArchKind::Inkling2Loop).empty(),
              "qwen4exp rejected by ArchKind::Inkling2Loop");
    }

    // 6. Split GgufModel support for inkling2_loop (metadata-only shard 1 + tensor shard 2).
    {
        TempDir dir;
        const fs::path s1 = dir.path / "Inkling-00001-of-00002.gguf";
        const fs::path s2 = dir.path / "Inkling-00002-of-00002.gguf";
        auto kv1 = fixture::inkling2::default_kv(true);
        const auto ts = fixture::inkling2::default_tensors();
        for (const auto& k : fixture::split_keys(0, 2, ts.size())) kv1.push_back(k);
        auto kv2 = fixture::split_keys(1, 2, ts.size());
        fixture::write(s1, kv1, {});
        fixture::write(s2, kv2, ts);
        const strata::GgufModel m = strata::GgufModel::open(s2.string());
        const std::string err = strata::check_architecture(m, strata::ArchKind::Inkling2Loop);
        check(err.empty(), "GgufModel split inkling2_loop accepted" + (err.empty() ? std::string() : ": " + err));
    }

    std::printf(g_fail ? "inkling2_gguf_test: %d FAILED\n" : "inkling2_gguf_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
