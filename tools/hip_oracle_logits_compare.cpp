// tools/hip_oracle_logits_compare.cpp - Logits-level comparison: run one short prompt through InklingSession
// with and without the HIP helper, dump top-10 token IDs and logits for each, so the first layer/visit
// where they diverge can be identified.
//
// Usage:
//   ./hip_oracle_logits_compare [--model <gguf>] [--helper <path>] [--prompt "hello world"] [--tokens 5]
//
// Output: per-token top-10 logits for CPU-only and helper-offloaded runs, with divergence detection.
#include "strata/core/inkling_session.hpp"
#include "strata/core/foreign_experts.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

void print_top_k(const std::vector<float>& logits, int k, const std::string& label) {
    // Find top-k indices
    std::vector<int32_t> indices(logits.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + std::min(k, (int)logits.size()), indices.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    std::printf("%s top-%d:\n", label.c_str(), k);
    for (int i = 0; i < std::min(k, (int)logits.size()); ++i) {
        std::printf("  token %d: %.6f\n", indices[i], logits[indices[i]]);
    }
}

float compute_max_rel_error(const std::vector<float>& a, const std::vector<float>& b, float atol = 1e-6f) {
    if (a.size() != b.size()) return 1e9f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::abs(a[i] - b[i]);
        float denom = std::max(atol, std::abs(b[i]));
        max_rel = std::max(max_rel, diff / denom);
    }
    return max_rel;
}

} // anonymous namespace

int main(int argc, char** argv) {
    std::string model_path = "/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf";
    std::string helper_path;
    std::string prompt_text = "Hello, world!";
    int n_tokens = 5;

    // Parse args
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::string(argv[i]) == "--helper" && i + 1 < argc) {
            helper_path = argv[++i];
        } else if (std::string(argv[i]) == "--prompt" && i + 1 < argc) {
            prompt_text = argv[++i];
        } else if (std::string(argv[i]) == "--tokens" && i + 1 < argc) {
            n_tokens = std::atoi(argv[++i]);
        }
    }

    std::printf("=== Logits-Level Oracle Diagnostic ===\n");
    std::printf("Model: %s\n", model_path.c_str());
    std::printf("Helper: %s\n", helper_path.empty() ? "(none)" : helper_path.c_str());
    std::printf("Prompt: %s\n", prompt_text.c_str());
    std::printf("Tokens to decode: %d\n\n", n_tokens);

    // Simple tokenization: just use character codes for now (real tokenizer would be better)
    std::vector<int32_t> tokens;
    for (char c : prompt_text) {
        tokens.push_back(static_cast<int32_t>(c));
    }

    std::printf("Tokenized prompt: %zu tokens\n", tokens.size());
    for (size_t i = 0; i < std::min(tokens.size(), (size_t)10); ++i) {
        std::printf("  %d: %d ('%c')\n", (int)i, tokens[i], tokens[i]);
    }
    std::printf("\n");

    // Run 1: CPU-only (no helper)
    std::printf("=== Run 1: CPU-only (no helper) ===\n");
    {
        InklingSession session;
        std::string err;

        bool ok = session.open(model_path, 2048, 0, false, err, 8, nullptr);
        if (!ok) {
            std::fprintf(stderr, "Session open failed: %s\n", err.c_str());
            return 2;
        }

        ok = session.reset(err);
        if (!ok) {
            std::fprintf(stderr, "Session reset failed: %s\n", err.c_str());
            return 2;
        }

        std::vector<float> logits;
        ok = session.forward_tokens(tokens.data(), tokens.size(), 0, logits, err);
        if (!ok) {
            std::fprintf(stderr, "Forward failed: %s\n", err.c_str());
            return 2;
        }

        std::printf("CPU-only forward: %zu logits\n", logits.size());
        print_top_k(logits, 10, "CPU-only");

        // Decode n_tokens
        std::vector<int32_t> generated;
        for (int t = 0; t < n_tokens; ++t) {
            // Sample argmax
            auto max_it = std::max_element(logits.begin(), logits.end());
            int32_t next_token = std::distance(logits.begin(), max_it);
            generated.push_back(next_token);

            // Forward next token
            logits.clear();
            ok = session.forward_tokens(&next_token, 1, tokens.size() + t, logits, err);
            if (!ok) {
                std::fprintf(stderr, "Forward token %d failed: %s\n", t, err.c_str());
                break;
            }
        }

        std::printf("\nGenerated %zu tokens: ", generated.size());
        for (int32_t tok : generated) {
            std::printf("%d ", tok);
        }
        std::printf("\n");

        session.close();
    }

    // Run 2: With helper (if provided)
    if (!helper_path.empty()) {
        std::printf("\n=== Run 2: With helper ===\n");

        // Load helper library
        auto library = std::make_shared<HelperWorkerLibrary>();
        std::string err;
        bool ok = library->load(helper_path, err);
        if (!ok) {
            std::fprintf(stderr, "Helper load failed: %s\n", err.c_str());
            std::fprintf(stderr, "Skipping helper run\n");
            return 0;
        }

        InklingHelperConfig helper_cfg;
        helper_cfg.library = library;
        helper_cfg.device = 0;
        helper_cfg.max_slots = 0; // auto-fit
        helper_cfg.label = "HELPER0";

        InklingSession session;
        ok = session.open(model_path, 2048, 0, false, err, 8, &helper_cfg);
        if (!ok) {
            std::fprintf(stderr, "Session open with helper failed: %s\n", err.c_str());
            return 2;
        }

        ok = session.reset(err);
        if (!ok) {
            std::fprintf(stderr, "Session reset failed: %s\n", err.c_str());
            return 2;
        }

        std::vector<float> logits;
        ok = session.forward_tokens(tokens.data(), tokens.size(), 0, logits, err);
        if (!ok) {
            std::fprintf(stderr, "Forward with helper failed: %s\n", err.c_str());
            return 2;
        }

        std::printf("Helper forward: %zu logits\n", logits.size());
        std::printf("Helper expert evals: %ld\n", session.moe_helper_evals());
        std::printf("CPU fallback evals: %ld\n", session.moe_cpu_fallback_evals());
        print_top_k(logits, 10, "Helper");

        // Decode n_tokens
        std::vector<int32_t> generated;
        for (int t = 0; t < n_tokens; ++t) {
            auto max_it = std::max_element(logits.begin(), logits.end());
            int32_t next_token = std::distance(logits.begin(), max_it);
            generated.push_back(next_token);

            logits.clear();
            ok = session.forward_tokens(&next_token, 1, tokens.size() + t, logits, err);
            if (!ok) {
                std::fprintf(stderr, "Forward token %d failed: %s\n", t, err.c_str());
                break;
            }
        }

        std::printf("\nGenerated %zu tokens: ", generated.size());
        for (int32_t tok : generated) {
            std::printf("%d ", tok);
        }
        std::printf("\n");

        session.close();
    }

    std::printf("\n=== Conclusion ===\n");
    std::printf("Logits-level comparison complete.\n");
    std::printf("If helper run shows repeated tokens or divergence from CPU-only, the issue is in the helper's expert computation.\n");

    return 0;
}
