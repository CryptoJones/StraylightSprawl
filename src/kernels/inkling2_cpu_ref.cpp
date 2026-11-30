// src/kernels/inkling2_cpu_ref.cpp - CPU reference implementation for Inkling 2 Mini expert computation.
//
// This file is intentionally a plain .cpp (not .cu) so it can be built without a CUDA toolkit.
// It provides the cpu:: namespace reference functions used by HIP parity tests.
//
// The CUDA implementation lives in src/kernels/inkling2_expert.cu and includes identical
// cpu:: code for CUDA builds; this file exists so HIP-only builds can link the reference too.
#include "strata/inkling2_expert.hpp"
#include "strata/inkling2_nvfp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace strata::inkling2 {
namespace cpu {

int compute_expert_routing_ref(
    const float* router_weights,
    const float* x,
    int64_t n_tok,
    int64_t n_embd,
    int64_t n_expert,
    int64_t k,
    ExpertRouting* out_routing)
{
    std::vector<float> logits(n_expert);

    for (int64_t t = 0; t < n_tok; ++t) {
        const float* xt = x + t * n_embd;

        // Compute logits: x @ router_weights
        for (int64_t e = 0; e < n_expert; ++e) {
            const float* w = router_weights + e * n_embd;
            float sum = 0.0f;
            for (int64_t i = 0; i < n_embd; ++i) {
                sum += w[i] * xt[i];
            }
            logits[e] = sum;
        }

        // Softmax
        float max_val = *std::max_element(logits.begin(), logits.end());
        float sum = 0.0f;
        for (int64_t e = 0; e < n_expert; ++e) {
            logits[e] = std::exp(logits[e] - max_val);
            sum += logits[e];
        }
        for (int64_t e = 0; e < n_expert; ++e) {
            logits[e] /= sum;
        }

        // Top-k selection
        std::vector<int32_t> indices(n_expert);
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
            [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

        // Re-normalize top-k weights
        float topk_sum = 0.0f;
        for (int64_t i = 0; i < k; ++i) {
            topk_sum += logits[indices[i]];
        }

        for (int64_t i = 0; i < k; ++i) {
            out_routing[t].expert_ids[i] = indices[i];
            out_routing[t].weights[i] = logits[indices[i]] / topk_sum;
        }
    }

    return 0;
}

// Dot one contiguous NVFP4 row with x. Partial sums are one block (64) wide,
// matching the HIP/CUDA row kernel's per-block accumulation.
static float dot_nvfp4_row(const NVFP4Block* row, const float* x, int64_t n) {
    const int64_t n_blocks = n / kNVFP4BlockSize;
    float sum = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
        float partial = 0.0f;
        const float* xb = x + b * kNVFP4BlockSize;
        for (int i = 0; i < kNVFP4BlockSize; ++i) {
            partial += nvfp4_dequant_element(row[b], i) * xb[i];
        }
        sum += partial;
    }
    return sum;
}

// Dequantize one NVFP4 row to FP32 (CPU reference). Memory order is ggml's:
// per 16-element sub-block, low nibbles then high nibbles.
void dequant_nvfp4_row_ref(const NVFP4Block* src, float* dst, int64_t n_elements) {
    for (int64_t i = 0; i < n_elements; ++i) {
        const int64_t block_idx = i / kNVFP4BlockSize;
        const int elem_in_block = static_cast<int>(i % kNVFP4BlockSize);
        dst[i] = nvfp4_dequant_element(src[block_idx], elem_in_block);
    }
}

// Compute one expert's output for one token (CPU reference).
// Blob layout is the GGUF / engine layout (ne[0] contiguous):
//   gate_up: (2*n_ff_exp) rows of n_embd. Rows [0, n_ff) are gate, [n_ff, 2*n_ff) are up.
//   down: n_embd rows of n_ff_exp.
// Each output is a dot of one contiguous row, times the companion F32 scale.
int compute_single_expert_ref(
    const NVFP4ExpertBlob& blob,
    const float* x,
    int64_t n_embd,
    int64_t n_ff_exp,
    float act_beta,
    float act_linear_beta,
    float* out)
{
    const NVFP4Block* gu = reinterpret_cast<const NVFP4Block*>(blob.gate_up);
    const NVFP4Block* dn = reinterpret_cast<const NVFP4Block*>(blob.down);
    const int64_t gu_blocks_per_row = n_embd / kNVFP4BlockSize;
    const int64_t dn_blocks_per_row = n_ff_exp / kNVFP4BlockSize;

    std::vector<float> ff(n_ff_exp);
    for (int64_t i = 0; i < n_ff_exp; ++i) {
        const float g = dot_nvfp4_row(gu + i * gu_blocks_per_row, x, n_embd) * blob.gate_up_scale;
        const float u = dot_nvfp4_row(gu + (n_ff_exp + i) * gu_blocks_per_row, x, n_embd) * blob.gate_up_scale;
        const float g_scaled = g / act_beta;
        const float u_scaled = u / act_linear_beta;
        const float sigmoid_g = 1.0f / (1.0f + std::exp(-g));
        ff[i] = (act_beta * std::tanh(g_scaled) * sigmoid_g) * (act_linear_beta * std::tanh(u_scaled));
    }

    for (int64_t j = 0; j < n_embd; ++j) {
        out[j] = dot_nvfp4_row(dn + j * dn_blocks_per_row, ff.data(), n_ff_exp) * blob.down_scale;
    }

    return 0;
}

int compute_expert_output_ref(
    const NVFP4ExpertBlob* expert_blobs,
    const float* x,
    const ExpertRouting* routing,
    int64_t n_tok,
    int64_t n_embd,
    int64_t n_ff_exp,
    float act_beta,
    float act_linear_beta,
    float* out)
{
    std::vector<float> expert_out(n_embd);

    for (int64_t t = 0; t < n_tok; ++t) {
        const float* xt = x + t * n_embd;
        float* outt = out + t * n_embd;

        // Zero output
        std::fill(outt, outt + n_embd, 0.0f);

        // For each selected expert
        for (int64_t i = 0; i < kInkling2NExpertUsed; ++i) {
            const int32_t expert_id = routing[t].expert_ids[i];
            const float weight = routing[t].weights[i];

            // Compute expert output
            compute_single_expert_ref(expert_blobs[expert_id], xt, n_embd, n_ff_exp, act_beta, act_linear_beta, expert_out.data());

            // Accumulate weighted output
            for (int64_t j = 0; j < n_embd; ++j) {
                outt[j] += weight * expert_out[j];
            }
        }
    }

    return 0;
}

int compute_routed_experts_ref(
    const NVFP4ExpertBlob* expert_blobs,
    const float* router_weights,
    const float* x,
    int64_t n_tok,
    int64_t n_embd,
    int64_t n_ff_exp,
    int64_t n_expert,
    int64_t k,
    float act_beta,
    float act_linear_beta,
    float* out)
{
    std::vector<ExpertRouting> routing(n_tok);
    int rc = compute_expert_routing_ref(router_weights, x, n_tok, n_embd, n_expert, k, routing.data());
    if (rc != 0) return rc;

    return compute_expert_output_ref(expert_blobs, x, routing.data(), n_tok, n_embd, n_ff_exp, act_beta, act_linear_beta, out);
}

} // namespace cpu
} // namespace strata::inkling2
