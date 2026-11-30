// src/prefill/inkling_prefill.cpp - Batched chunked prefill driver for Inkling 2 Mini.
#include "strata/core/inkling_session.hpp"

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

namespace strata::core {

bool inkling_prefill(InklingSession& session, const int32_t* tokens, int64_t n_tokens, int64_t pos0,
                     std::vector<float>& logits_out, std::string& err, InklingPrefillStats* stats,
                     int chunk_size, bool all_logits, void* stream) {
    if (tokens == nullptr || n_tokens <= 0 || pos0 < 0) {
        err = "inkling_prefill: invalid tokens or position";
        return false;
    }
    const int max_b = std::max(1, session.max_batch());
    const int step = std::clamp(chunk_size > 0 ? chunk_size : max_b, 1, max_b);

    const int64_t p0 = session.moe_primary_evals();
    const int64_t h0 = session.moe_helper_evals();
    const int64_t c0 = session.moe_cpu_fallback_evals();
    const auto t0 = std::chrono::steady_clock::now();

    if (all_logits) {
        logits_out.clear();
        logits_out.reserve((size_t) n_tokens * (size_t) session.geometry().vocab_unpadded);
    }

    std::vector<float> chunk_logits;
    int64_t chunks = 0;
    for (int64_t off = 0; off < n_tokens; off += step) {
        const int n = (int) std::min<int64_t>(step, n_tokens - off);
        const bool is_last = (off + n == n_tokens);
        const InklingLogitsMode mode =
            all_logits ? InklingLogitsMode::All : (is_last ? InklingLogitsMode::LastOnly : InklingLogitsMode::None);
        if (!session.forward_tokens_mode(tokens + off, n, pos0 + off, chunk_logits, mode, err, stream)) {
            return false;
        }
        if (all_logits) {
            logits_out.insert(logits_out.end(), chunk_logits.begin(), chunk_logits.end());
        } else if (is_last) {
            logits_out = std::move(chunk_logits);
        }
        ++chunks;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stats != nullptr) {
        stats->prompt_tokens = n_tokens;
        stats->chunks = chunks;
        stats->chunk_size = step;
        stats->ms_total = ms;
        stats->tok_per_sec = ms > 0.0 ? (double) n_tokens / (ms / 1000.0) : 0.0;
        stats->primary_evals = session.moe_primary_evals() - p0;
        stats->helper_evals = session.moe_helper_evals() - h0;
        stats->cpu_evals = session.moe_cpu_fallback_evals() - c0;
    }
    return true;
}

}  // namespace strata::core
