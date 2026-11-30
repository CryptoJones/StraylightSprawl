// src/kernels/inkling2_expert.cu - CUDA implementation of Inkling 2 Mini routed expert computation.
//
// Implements top-8-of-128 expert routing and NVFP4 expert computation for Inkling 2 Mini.
// This is a vertical slice: one layer's MoE computation, not the full model.
//
// Tensor layout (matching llama.cpp inkling2.cpp load_arch_tensors):
//   ffn_gate_up_exps: [n_embd, 2*n_ff_exp, n_expert] (NVFP4)
//   ffn_down_exps: [n_ff_exp, n_embd, n_expert] (NVFP4)
//   ffn_gate_inp: [n_embd, n_expert] (FP32 router weights)
//
// Computation per token:
//   1. Route: x @ router_weights -> top-k experts with softmax weights
//   2. For each selected expert e with weight w_e:
//      a. gate_up = x @ gate_up_exps[e]  (NVFP4 matvec, output [2*n_ff_exp])
//      b. Split gate_up into gate [n_ff_exp] and up [n_ff_exp]
//      c. ff = swiglu(gate, up) = gate * sigmoid(gate) * up
//      d. out_e = ff @ down_exps[e]  (NVFP4 matvec, output [n_embd])
//   3. out = sum_e(w_e * out_e)
#include "strata/inkling2_expert.hpp"
#include "strata/inkling2_nvfp4.hpp"
#include "strata/artifact/dequant.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace strata::inkling2 {
namespace cuda {

// Forward declarations from inkling2_nvfp4.cu (defined in cuda namespace there)
void matvec_nvfp4(const NVFP4Block* weights, const float* x, float* y,
                  int64_t n_out, int64_t n_in, cudaStream_t stream);
void situ(const float* x_gate, const float* x_up, float* out, int64_t n, float beta, float linear_beta, cudaStream_t stream);
void dequant_nvfp4_row(const NVFP4Block* src, float* dst, int64_t n_elements, cudaStream_t stream);

namespace {

// Kernel: compute router logits and top-k selection
// router_weights: [n_embd, n_expert] FP32 (column-major: expert e at offset e * n_embd)
// x: [n_embd] FP32
// logits: [n_expert] FP32 (output)
__global__ void router_logits_kernel(
    const float* __restrict__ router_weights,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int64_t n_embd,
    int64_t n_expert)
{
    const int64_t expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= n_expert) return;

    float sum = 0.0f;
    const float* w = router_weights + expert * n_embd;
    for (int64_t i = 0; i < n_embd; ++i) {
        sum += w[i] * x[i];
    }
    logits[expert] = sum;
}

// Kernel: softmax over logits
__global__ void softmax_kernel(float* logits, int64_t n) {
    // Single-thread softmax for small n (128 experts fits in one block)
    if (threadIdx.x != 0) return;

    float max_val = logits[0];
    for (int64_t i = 1; i < n; ++i) {
        max_val = fmaxf(max_val, logits[i]);
    }

    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    for (int64_t i = 0; i < n; ++i) {
        logits[i] /= sum;
    }
}

// Kernel: weighted accumulation of expert outputs
// expert_outs: [k, n_embd] FP32 (one row per selected expert)
// weights: [k] FP32
// out: [n_embd] FP32 (accumulated output)
__global__ void weighted_sum_kernel(
    const float* __restrict__ expert_outs,
    const float* __restrict__ weights,
    float* __restrict__ out,
    int64_t k,
    int64_t n_embd)
{
    const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;

    float sum = 0.0f;
    for (int64_t j = 0; j < k; ++j) {
        sum += weights[j] * expert_outs[j * n_embd + i];
    }
    out[i] = sum;
}

} // anonymous namespace

} // namespace cuda (first block)

// CPU reference implementation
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

// Dot one contiguous NVFP4 row with x. Same block-wise accumulation as cpu_ref.cpp.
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

static float dot_q8_0_row(const uint8_t* row, const float* x, int64_t n) {
    const int64_t n_blocks = n / kQ8_0BlockElems;
    float sum = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + b * kQ8_0BlockBytes;
        const float d = strata::fp16_to_fp32(strata::read_u16(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + b * kQ8_0BlockElems;
        float partial = 0.0f;
        for (int i = 0; i < kQ8_0BlockElems; ++i)
            partial += d * static_cast<float>(qs[i]) * xb[i];
        sum += partial;
    }
    return sum;
}

void dequant_q8_0_row_ref(const uint8_t* src, float* dst, int64_t n_elements) {
    for (int64_t i = 0; i < n_elements; i += kQ8_0BlockElems)
        strata::dequantize_q8_0(src + (i / kQ8_0BlockElems) * kQ8_0BlockBytes, dst + i);
}

static float situ_q8_ref(float g, float u, float act_beta, float act_linear_beta) {
    const float sigmoid_g = 1.0f / (1.0f + std::exp(-g));
    return (act_beta * std::tanh(g / act_beta) * sigmoid_g) * (act_linear_beta * std::tanh(u / act_linear_beta));
}

int compute_single_expert_q8_0_ref(
    const Q8_0ExpertBlob& blob,
    const float* x,
    int64_t n_embd,
    int64_t n_ff_exp,
    float act_beta,
    float act_linear_beta,
    float* out)
{
    const uint8_t* gu = blob.gate_up;
    const uint8_t* dn = blob.down;
    const size_t gu_stride = q8_0_row_bytes(n_embd);
    const size_t dn_stride = q8_0_row_bytes(n_ff_exp);

    std::vector<float> ff(static_cast<size_t>(n_ff_exp));
    for (int64_t i = 0; i < n_ff_exp; ++i) {
        const float g = dot_q8_0_row(gu + static_cast<size_t>(i) * gu_stride, x, n_embd) * blob.gate_up_scale;
        const float u = dot_q8_0_row(gu + static_cast<size_t>(n_ff_exp + i) * gu_stride, x, n_embd) * blob.gate_up_scale;
        ff[static_cast<size_t>(i)] = situ_q8_ref(g, u, act_beta, act_linear_beta);
    }
    for (int64_t j = 0; j < n_embd; ++j)
        out[j] = dot_q8_0_row(dn + static_cast<size_t>(j) * dn_stride, ff.data(), n_ff_exp) * blob.down_scale;
    return 0;
}

// Dequantize one NVFP4 row to FP32 (CPU reference).
void dequant_nvfp4_row_ref(const NVFP4Block* src, float* dst, int64_t n_elements) {
    for (int64_t i = 0; i < n_elements; ++i) {
        const int64_t block_idx = i / kNVFP4BlockSize;
        const int elem_in_block = static_cast<int>(i % kNVFP4BlockSize);
        dst[i] = nvfp4_dequant_element(src[block_idx], elem_in_block);
    }
}

// Compute one expert's output for one token (CPU reference).
// gate_up is (2*n_ff_exp) contiguous rows of n_embd; down is n_embd rows of n_ff_exp.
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

namespace cuda {

// Forward declarations from inkling2_nvfp4.cu (in cuda namespace)
void matvec_nvfp4(const NVFP4Block* weights, const float* x, float* y,
                  int64_t n_out, int64_t n_in, cudaStream_t stream);
void situ(const float* x_gate, const float* x_up, float* out, int64_t n, float beta, float linear_beta, cudaStream_t stream);
void dequant_nvfp4_row(const NVFP4Block* src, float* dst, int64_t n_elements, cudaStream_t stream);

int compute_expert_routing(
    const float* router_weights,
    const float* x,
    int64_t n_tok,
    int64_t n_embd,
    int64_t n_expert,
    int64_t k,
    ExpertRouting* out_routing,
    void* stream_ptr)
{
    // For the vertical slice, we do routing on CPU for simplicity
    // (the CUDA path would use the same logic but on device)
    std::vector<float> h_x(n_tok * n_embd);
    std::vector<float> h_router(n_embd * n_expert);

    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    cudaMemcpyAsync(h_x.data(), x, n_tok * n_embd * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_router.data(), router_weights, n_embd * n_expert * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    return cpu::compute_expert_routing_ref(h_router.data(), h_x.data(), n_tok, n_embd, n_expert, k, out_routing);
}

int compute_expert_output(
    const NVFP4ExpertBlob* expert_blobs,
    const float* x,
    const ExpertRouting* routing,
    int64_t n_tok,
    int64_t n_embd,
    int64_t n_ff_exp,
    float act_beta,
    float act_linear_beta,
    float* out,
    void* stream_ptr)
{
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);

    // CUDA implementation: run expert computation on GPU
    // For each token, for each selected expert:
    //   1. gate_up = x @ gate_up_weights * gate_up_scale
    //   2. h = SITU(gate, up)
    //   3. out_e = h @ down_weights * down_scale
    //   4. accumulate weighted output

    // Allocate device buffers for intermediate results
    float* d_gate_up = nullptr;
    float* d_ff = nullptr;
    float* d_expert_out = nullptr;

    cudaError_t err = cudaSuccess;
    err = cudaMalloc((void**)&d_gate_up, 2 * n_ff_exp * sizeof(float));
    if (err != cudaSuccess) goto cleanup;
    err = cudaMalloc((void**)&d_ff, n_ff_exp * sizeof(float));
    if (err != cudaSuccess) goto cleanup;
    err = cudaMalloc((void**)&d_expert_out, n_embd * sizeof(float));
    if (err != cudaSuccess) goto cleanup;

    // Zero output
    cudaMemsetAsync(out, 0, n_tok * n_embd * sizeof(float), stream);

    for (int64_t t = 0; t < n_tok; ++t) {
        const float* xt = x + t * n_embd;
        float* outt = out + t * n_embd;

        // For each selected expert
        for (int64_t i = 0; i < kInkling2NExpertUsed; ++i) {
            const int32_t expert_id = routing[t].expert_ids[i];
            const float weight = routing[t].weights[i];
            const NVFP4ExpertBlob& blob = expert_blobs[expert_id];

            // Step 1: gate_up = x @ gate_up_weights
            matvec_nvfp4(reinterpret_cast<const NVFP4Block*>(blob.gate_up),
                               xt, d_gate_up, 2 * n_ff_exp, n_embd, stream);

            // Multiply by companion scale
            // TODO: implement a scale kernel, for now use CPU
            std::vector<float> h_gate_up(2 * n_ff_exp);
            cudaMemcpyAsync(h_gate_up.data(), d_gate_up, 2 * n_ff_exp * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (int64_t j = 0; j < 2 * n_ff_exp; ++j) {
                h_gate_up[j] *= blob.gate_up_scale;
            }
            cudaMemcpyAsync(d_gate_up, h_gate_up.data(), 2 * n_ff_exp * sizeof(float), cudaMemcpyHostToDevice, stream);

            // Step 2: SITU activation
            situ(d_gate_up, d_gate_up + n_ff_exp, d_ff, n_ff_exp, act_beta, act_linear_beta, stream);

            // Step 3: out_e = ff @ down_weights
            matvec_nvfp4(reinterpret_cast<const NVFP4Block*>(blob.down),
                               d_ff, d_expert_out, n_embd, n_ff_exp, stream);

            // Multiply by companion scale
            std::vector<float> h_expert_out(n_embd);
            cudaMemcpyAsync(h_expert_out.data(), d_expert_out, n_embd * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (int64_t j = 0; j < n_embd; ++j) {
                h_expert_out[j] *= blob.down_scale;
            }
            cudaMemcpyAsync(d_expert_out, h_expert_out.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice, stream);

            // Step 4: accumulate weighted output (use a simple kernel)
            // For now, copy to host, accumulate, copy back
            std::vector<float> h_outt(n_embd);
            cudaMemcpyAsync(h_outt.data(), outt, n_embd * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (int64_t j = 0; j < n_embd; ++j) {
                h_outt[j] += weight * h_expert_out[j];
            }
            cudaMemcpyAsync(outt, h_outt.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice, stream);
        }
    }

    cudaStreamSynchronize(stream);

cleanup:
    if (d_gate_up) cudaFree(d_gate_up);
    if (d_ff) cudaFree(d_ff);
    if (d_expert_out) cudaFree(d_expert_out);

    return (err == cudaSuccess) ? 0 : 1;
}

int compute_routed_experts(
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
    float* out,
    void* stream)
{
    std::vector<ExpertRouting> routing(n_tok);
    int rc = compute_expert_routing(router_weights, x, n_tok, n_embd, n_expert, k, routing.data(), stream);
    if (rc != 0) return rc;

    return compute_expert_output(expert_blobs, x, routing.data(), n_tok, n_embd, n_ff_exp, act_beta, act_linear_beta, out, stream);
}

} // namespace cuda
} // namespace strata::inkling2
