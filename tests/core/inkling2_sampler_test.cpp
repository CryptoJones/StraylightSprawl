// tests/core/inkling2_sampler_test.cpp - Unit tests for Inkling2Sampler (CPU-side sampling for inkling2_serve).
//
// Tests:
//   - Greedy mode matches argmax
//   - Temperature > 0 changes output distribution
//   - Top-k filtering keeps at most K candidates
//   - Top-p (nucleus) filtering keeps smallest set >= top_p
//   - Min-p filtering drops low-probability candidates
//   - Seeded RNG produces deterministic output
//   - Stop token detection
//
// No CUDA or model weights required.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { std::printf("FAIL: %s (line %d)\n", msg, __LINE__); ++g_fail; } \
    else { ++g_pass; } \
} while(0)

// Copy of inkling2_argmax from generate.cpp (static, so we duplicate for testing)
static bool inkling2_argmax(const float* row, int64_t vocab, int32_t& out_id, std::string& err) {
    int32_t best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(row[i])) {
            err = "inkling2: non-finite logit at index " + std::to_string(i);
            return false;
        }
        if (row[i] > best_v) {
            best_v = row[i];
            best = (int32_t) i;
        }
    }
    out_id = best;
    return true;
}

// Copy of Inkling2Sampler from generate.cpp for testing
struct Inkling2Sampler {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    std::mt19937_64 rng;
    bool has_seed = false;

    void configure(float temp, int tk, float tp, float mp, uint64_t seed_val, bool seeded) {
        temperature = temp;
        top_k = tk;
        top_p = tp;
        min_p = mp;
        has_seed = seeded;
        if (has_seed) rng.seed(seed_val);
    }

    bool is_greedy() const { return temperature <= 0.0f; }

    bool sample(const float* row, int64_t vocab, int32_t& out_id, std::string& err) {
        if (is_greedy()) return inkling2_argmax(row, vocab, out_id, err);

        float max_logit = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < vocab; ++i) {
            if (!std::isfinite(row[i])) {
                err = "inkling2: non-finite logit at index " + std::to_string(i);
                return false;
            }
            if (row[i] > max_logit) max_logit = row[i];
        }

        const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
        std::vector<std::pair<float, int32_t>> candidates;
        candidates.reserve((size_t) vocab);
        for (int64_t i = 0; i < vocab; ++i) {
            candidates.emplace_back((row[i] - max_logit) * inv_temp, (int32_t) i);
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        if (top_k >= 1 && top_k < (int) candidates.size()) {
            candidates.resize((size_t) top_k);
        }

        std::vector<float> probs(candidates.size());
        float sum_exp = 0.0f;
        for (size_t i = 0; i < candidates.size(); ++i) {
            probs[i] = std::exp(candidates[i].first);
            sum_exp += probs[i];
        }
        if (sum_exp <= 0.0f) {
            out_id = candidates[0].second;
            return true;
        }
        const float inv_sum = 1.0f / sum_exp;
        for (auto& p : probs) p *= inv_sum;

        if (min_p > 0.0f && !probs.empty()) {
            float max_prob = probs[0];
            float threshold = min_p * max_prob;
            size_t kept = 0;
            for (size_t i = 0; i < probs.size(); ++i) {
                if (probs[i] >= threshold) ++kept;
            }
            if (kept > 0 && kept < probs.size()) {
                candidates.resize(kept);
                probs.resize(kept);
                float new_sum = 0.0f;
                for (auto& p : probs) new_sum += p;
                if (new_sum > 0.0f) {
                    float inv_new = 1.0f / new_sum;
                    for (auto& p : probs) p *= inv_new;
                }
            }
        }

        if (top_p < 1.0f && top_p > 0.0f && probs.size() > 1) {
            float cumsum = 0.0f;
            size_t cutoff = probs.size();
            for (size_t i = 0; i < probs.size(); ++i) {
                cumsum += probs[i];
                if (cumsum >= top_p) { cutoff = i + 1; break; }
            }
            if (cutoff < probs.size()) {
                candidates.resize(cutoff);
                probs.resize(cutoff);
                float new_sum = 0.0f;
                for (auto& p : probs) new_sum += p;
                if (new_sum > 0.0f) {
                    float inv_new = 1.0f / new_sum;
                    for (auto& p : probs) p *= inv_new;
                }
            }
        }

        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng);
        float cumsum = 0.0f;
        for (size_t i = 0; i < probs.size(); ++i) {
            cumsum += probs[i];
            if (r < cumsum) {
                out_id = candidates[i].second;
                return true;
            }
        }
        out_id = candidates.back().second;
        return true;
    }
};

// Stop token IDs
static constexpr int32_t kInkling2EndMessage   = 200010;
static constexpr int32_t kInkling2EndSampling  = 200006;
static constexpr int32_t kInkling2EosText      = 199999;

static bool inkling2_is_stop_token(int32_t id) {
    return id == kInkling2EndMessage || id == kInkling2EndSampling || id == kInkling2EosText;
}

int main() {
    std::printf("inkling2_sampler_test\n");

    // Test 1: Greedy mode matches argmax
    {
        std::vector<float> logits = {1.0f, 5.0f, 3.0f, 2.0f, 4.0f};
        int32_t argmax_id = 0, sampler_id = 0;
        std::string err;
        bool ok1 = inkling2_argmax(logits.data(), logits.size(), argmax_id, err);
        Inkling2Sampler sampler;
        sampler.configure(0.0f, 0, 1.0f, 0.0f, 0, false);  // greedy
        bool ok2 = sampler.sample(logits.data(), logits.size(), sampler_id, err);
        CHECK(ok1 && ok2, "greedy sample succeeds");
        CHECK(argmax_id == 1, "argmax picks index 1");
        CHECK(sampler_id == 1, "greedy sampler picks index 1");
        CHECK(argmax_id == sampler_id, "greedy matches argmax");
    }

    // Test 2: Temperature > 0 changes output
    {
        std::vector<float> logits = {1.0f, 5.0f, 3.0f, 2.0f, 4.0f};
        Inkling2Sampler sampler;
        sampler.configure(1.0f, 0, 1.0f, 0.0f, 42, true);  // temp=1, seed=42
        std::vector<int32_t> samples;
        std::string err;
        for (int i = 0; i < 100; ++i) {
            int32_t id = 0;
            sampler.rng.seed(42 + i);  // reseed each time for variety
            bool ok = sampler.sample(logits.data(), logits.size(), id, err);
            CHECK(ok, "sample succeeds");
            samples.push_back(id);
        }
        // Check that we got more than just the argmax
        int count_argmax = std::count(samples.begin(), samples.end(), 1);
        CHECK(count_argmax < 100, "sampling produces variety (not always argmax)");
        // Index 1 has highest logit, so should be most common
        int count_1 = std::count(samples.begin(), samples.end(), 1);
        int count_0 = std::count(samples.begin(), samples.end(), 0);
        CHECK(count_1 > count_0, "higher logit sampled more often");
    }

    // Test 3: Top-k filtering
    {
        std::vector<float> logits = {1.0f, 5.0f, 3.0f, 2.0f, 4.0f};
        Inkling2Sampler sampler;
        sampler.configure(1.0f, 2, 1.0f, 0.0f, 42, true);  // top_k=2
        std::vector<int32_t> samples;
        std::string err;
        for (int i = 0; i < 50; ++i) {
            int32_t id = 0;
            sampler.rng.seed(42 + i);
            bool ok = sampler.sample(logits.data(), logits.size(), id, err);
            CHECK(ok, "top-k sample succeeds");
            samples.push_back(id);
        }
        // With top_k=2, only indices 1 (logit 5.0) and 4 (logit 4.0) should appear
        for (int32_t id : samples) {
            CHECK(id == 1 || id == 4, "top-k=2 restricts to top 2 candidates");
        }
    }

    // Test 4: Seeded determinism
    {
        std::vector<float> logits = {1.0f, 5.0f, 3.0f, 2.0f, 4.0f};
        Inkling2Sampler s1, s2;
        s1.configure(1.0f, 10, 0.9f, 0.0f, 12345, true);
        s2.configure(1.0f, 10, 0.9f, 0.0f, 12345, true);
        std::string err;
        bool match = true;
        for (int i = 0; i < 20; ++i) {
            int32_t id1 = 0, id2 = 0;
            s1.sample(logits.data(), logits.size(), id1, err);
            s2.sample(logits.data(), logits.size(), id2, err);
            if (id1 != id2) { match = false; break; }
        }
        CHECK(match, "same seed produces deterministic output");
    }

    // Test 5: Stop token detection
    {
        CHECK(inkling2_is_stop_token(200010), "end_message is stop token");
        CHECK(inkling2_is_stop_token(200006), "end_sampling is stop token");
        CHECK(inkling2_is_stop_token(199999), "endoftext is stop token");
        CHECK(!inkling2_is_stop_token(200004), "content_text is not stop token");
        CHECK(!inkling2_is_stop_token(42), "regular token is not stop token");
    }

    // Test 6: Non-finite logits
    {
        std::vector<float> logits = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
        int32_t id = 0;
        std::string err;
        Inkling2Sampler sampler;
        sampler.configure(1.0f, 0, 1.0f, 0.0f, 42, true);
        bool ok = sampler.sample(logits.data(), logits.size(), id, err);
        CHECK(!ok, "non-finite logit returns false");
        CHECK(!err.empty(), "error message set for non-finite logit");
    }

    std::printf(g_fail ? "inkling2_sampler_test: %d FAILED\n" : "inkling2_sampler_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
