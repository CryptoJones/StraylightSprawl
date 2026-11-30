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

// Dequantize one NVFP4 row to FP32 (CPU reference)
// NVFP4 uses split-8 packing (matching ggml block_nvfp4 layout):
//   - Elements 0-31: lo nibbles of bytes 0-31
//   - Elements 32-63: hi nibbles of bytes 0-31
// Sub-blocks: 0 = elements 0-15, 1 = elements 16-31, 2 = elements 32-47, 3 = elements 48-63
void dequant_nvfp4_row_ref(const NVFP4Block* src, float* dst, int64_t n_elements) {
    for (int64_t i = 0; i < n_elements; ++i) {
        const int64_t block_idx = i / kNVFP4BlockSize;
        const int64_t elem_in_block = i % kNVFP4BlockSize;

        const int subblock = elem_in_block / kNVFP4SubBlockSize;
        const float scale = ue4m3_to_float(src[block_idx].d[subblock]);

        // Split-8 packing: elements 0-31 from lo nibbles, elements 32-63 from hi nibbles
        uint8_t nibble;
        if (elem_in_block < 32) {
            // Lo nibble of byte elem_in_block
            nibble = src[block_idx].qs[elem_in_block] & 0xF;
        } else {
            // Hi nibble of byte (elem_in_block - 32)
            nibble = (src[block_idx].qs[elem_in_block - 32] >> 4) & 0xF;
        }

        dst[i] = scale * static_cast<float>(kE2M1Values[nibble]);
    }
}

// Compute one expert's output for one token (CPU reference)
// Uses SITU activation and companion scales
int compute_single_expert_ref(
    const NVFP4ExpertBlob& blob,
    const float* x,
    int64_t n_embd,
    int64_t n_ff_exp,
    float act_beta,
    float act_linear_beta,
    float* out)
{
    // Step 1: gate_up = x @ gate_up_weights * gate_up_scale
    std::vector<float> gate_up(2 * n_ff_exp);

    // Dequantize entire gate_up matrix and do matmul
    const int64_t gu_n_values = n_embd * 2 * n_ff_exp;
    std::vector<float> gu_weights(gu_n_values);
    dequant_nvfp4_row_ref(reinterpret_cast<const NVFP4Block*>(blob.gate_up), gu_weights.data(), gu_n_values);

    // matmul: gate_up[col] = sum_i x[i] * gu_weights[i * (2*n_ff_exp) + col]
    for (int64_t col = 0; col < 2 * n_ff_exp; ++col) {
        float sum = 0.0f;
        for (int64_t i = 0; i < n_embd; ++i) {
            sum += x[i] * gu_weights[i * (2 * n_ff_exp) + col];
        }
        gate_up[col] = sum * blob.gate_up_scale;  // Apply companion scale
    }

    // Step 2: SITU activation (design doc section 2.4)
    // h = (beta * tanh(g/beta) * sigmoid(g)) * (linear_beta * tanh(u/linear_beta))
    std::vector<float> ff(n_ff_exp);
    for (int64_t i = 0; i < n_ff_exp; ++i) {
        const float g = gate_up[i];
        const float u = gate_up[n_ff_exp + i];
        const float g_scaled = g / act_beta;
        const float u_scaled = u / act_linear_beta;
        const float sigmoid_g = 1.0f / (1.0f + std::exp(-g));
        ff[i] = (act_beta * std::tanh(g_scaled) * sigmoid_g) * (act_linear_beta * std::tanh(u_scaled));
    }

    // Step 3: out = ff @ down_weights * down_scale
    const int64_t d_n_values = n_ff_exp * n_embd;
    std::vector<float> d_weights(d_n_values);
    dequant_nvfp4_row_ref(reinterpret_cast<const NVFP4Block*>(blob.down), d_weights.data(), d_n_values);

    // matmul: out[j] = sum_i ff[i] * d_weights[i * n_embd + j]
    for (int64_t j = 0; j < n_embd; ++j) {
        float sum = 0.0f;
        for (int64_t i = 0; i < n_ff_exp; ++i) {
            sum += ff[i] * d_weights[i * n_embd + j];
        }
        out[j] = sum * blob.down_scale;  // Apply companion scale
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
