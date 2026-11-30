// include/strata/inkling2_expert.hpp - Inkling 2 Mini expert computation API.
//
// This header defines the C++ interface for computing top-8-of-128 routed expert results
// with NVFP4 expert weights. The implementation lives in src/kernels/inkling2_expert.cu
// (CUDA) and src/helpers/inkling2_hip_helper.cu (HIP helper worker).
//
// Tensor layout (matching llama.cpp inkling2.cpp):
//   ffn_gate_up_exps: [n_embd, 2*n_ff_exp, n_expert] (gate+up interleaved per expert)
//   ffn_down_exps: [n_ff_exp, n_embd, n_expert]
//
// For the vertical slice, we implement one NVFP4 expert row computation with routing.
// The full model integration (graph, attention, etc.) is out of scope.
//
// Scale semantics:
//   - NVFP4 weights have per-16-element-sub-block UE4M3 scales plus a companion F32 per expert
//   - Q8_0 weights (ggml type 8) are 34-byte blocks: fp16 d + 32 int8, no companion scale
//   - Activations are FP32 (or quantized to Q8_1 for faster matmul)
//   - Output is FP32
//   - Tolerance: NVFP4 ~5e-5, Q8_0 ~1e-3 relative error vs the CPU reference
#pragma once

#include "strata/inkling2_nvfp4.hpp"

#include <cstdint>
#include <cstddef>

namespace strata::inkling2 {

// Expert dimensions for Inkling 2 Mini
// These match the pinned llama.cpp commit e18d1b21505423004e48b85403e3c699407e97c1
// and the design doc INKLING2_NATIVE_DESIGN.md sections 1.1, 2.4
constexpr int64_t kInkling2NEmbd = 2304;   // embedding dimension (9 × 256)
constexpr int64_t kInkling2NFFExp = 1152;  // expert intermediate size (18 × 64, NOT divisible by 256)
constexpr int64_t kInkling2NExpert = 128;  // total experts per physical block
constexpr int64_t kInkling2NExpertUsed = 8; // top-k experts per token

// SITU activation parameters (design doc section 2.4)
// h = (beta * tanh(g/beta) * sigmoid(g)) * (linear_beta * tanh(u/linear_beta))
constexpr float kInkling2ActBeta = 4.0f;        // gate softcap
constexpr float kInkling2ActLinearBeta = 25.0f; // up/linear softcap

// ggml types the HIP helper dispatches on. Q8_0 has no companion scale tensor.
constexpr int kGgmlTypeQ8_0 = 8;
constexpr int kGgmlTypeNVFP4 = 40;
constexpr int kQ8_0BlockElems = 32;
constexpr int kQ8_0BlockBytes = 34;   // fp16 d + int8 qs[32]

inline size_t q8_0_row_bytes(int64_t n) {
    return static_cast<size_t>(n / kQ8_0BlockElems) * static_cast<size_t>(kQ8_0BlockBytes);
}

inline size_t q8_0_expert_blob_bytes(int64_t n_embd, int64_t n_ff_exp) {
    // gate_up: (2*n_ff_exp) rows of n_embd. down: n_embd rows of n_ff_exp. No scale tail.
    return static_cast<size_t>(2 * n_ff_exp) * q8_0_row_bytes(n_embd)
         + static_cast<size_t>(n_embd) * q8_0_row_bytes(n_ff_exp);
}

// One expert's weight blob layout (NVFP4 format with companion scales).
// Bytes are the GGUF tensors copied per expert, ne[0] contiguous:
//   gate_up: (2*n_ff_exp) rows of n_embd. Rows [0, n_ff) are gate, [n_ff, 2*n_ff) are up.
//   down: n_embd rows of n_ff_exp.
// ffn_gate_up_exps.scale and ffn_down_exps.scale are F32 per-expert arrays.
struct NVFP4ExpertBlob {
    const uint8_t* gate_up;  // (2*n_ff_exp) NVFP4 rows of n_embd
    const uint8_t* down;     // n_embd NVFP4 rows of n_ff_exp
    float gate_up_scale;     // per-expert F32 scale for gate_up output (1.0 if non-NVFP4)
    float down_scale;        // per-expert F32 scale for down output (1.0 if non-NVFP4)
    size_t gate_up_bytes;    // nvfp4_row_bytes(2*n_ff_exp) * n_embd
    size_t down_bytes;       // nvfp4_row_bytes(n_embd) * n_ff_exp
};

// One Q8_0 expert. Same row order as NVFP4ExpertBlob, ggml block_q8_0 packing, scales 1 when
// the GGUF has no ffn_*_exps.scale tensor (Inkling 2 Mini blocks 20-23).
struct Q8_0ExpertBlob {
    const uint8_t* gate_up;
    const uint8_t* down;
    float gate_up_scale;
    float down_scale;
    size_t gate_up_bytes;
    size_t down_bytes;
};

// Compute bytes needed for one NVFP4 expert blob
inline size_t nvfp4_expert_blob_bytes(int64_t n_embd, int64_t n_ff_exp) {
    // gate_up: (2*n_ff_exp) rows of n_embd. down: n_embd rows of n_ff_exp.
    const size_t gu_bytes = static_cast<size_t>(2 * n_ff_exp) * nvfp4_row_bytes(n_embd);
    const size_t down_bytes = static_cast<size_t>(n_embd) * nvfp4_row_bytes(n_ff_exp);
    return gu_bytes + down_bytes;
}

// Routing result for one token
struct ExpertRouting {
    int32_t expert_ids[kInkling2NExpertUsed];  // top-k expert indices
    float weights[kInkling2NExpertUsed];       // softmax weights (sum to 1)
};

// CUDA implementations (device pointers, runs on GPU)
namespace cuda {

// Compute top-k expert routing for a batch of tokens
// router_weights: [n_embd, n_expert] FP32 (the ffn_gate_inp tensor)
// x: [n_tok, n_embd] FP32 activations
// out_routing: [n_tok] ExpertRouting results
// Returns 0 on success, non-zero on error
int compute_expert_routing(
    const float* router_weights,
    const float* x,
    int64_t n_tok,
    int64_t n_embd,
    int64_t n_expert,
    int64_t k,
    ExpertRouting* out_routing,
    void* stream);

// Compute expert output for one batch of tokens given routing
// expert_blobs: array of n_expert NVFP4ExpertBlob pointers (one per expert)
// x: [n_tok, n_embd] FP32 activations
// routing: [n_tok] ExpertRouting from compute_expert_routing
// out: [n_tok, n_embd] FP32 output (accumulated weighted expert outputs)
// Returns 0 on success, non-zero on error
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
    void* stream);

// Combined routing + expert computation
// expert_blobs: array of n_expert NVFP4ExpertBlob pointers
// router_weights: [n_embd, n_expert] FP32
// x: [n_tok, n_embd] FP32
// out: [n_tok, n_embd] FP32
// Returns 0 on success, non-zero on error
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
    void* stream);

} // namespace cuda

// CPU reference implementation for testing
namespace cpu {

// Dequantize one NVFP4 row to FP32 (CPU reference)
void dequant_nvfp4_row_ref(const NVFP4Block* src, float* dst, int64_t n_elements);

// Dequantize one Q8_0 row (34-byte blocks) to FP32.
void dequant_q8_0_row_ref(const uint8_t* src, float* dst, int64_t n_elements);

// Q8_0 expert, same SITU(beta, linear_beta) as the NVFP4 reference.
// Dots accumulate one 32-element block at a time in fp32.
int compute_single_expert_q8_0_ref(
    const Q8_0ExpertBlob& blob,
    const float* x,
    int64_t n_embd,
    int64_t n_ff_exp,
    float act_beta,
    float act_linear_beta,
    float* out);

// Compute one expert's output for one token (CPU reference)
// Uses SITU activation: (beta * tanh(g/beta) * sigmoid(g)) * (linear_beta * tanh(u/linear_beta))
// Multiplies gate_up and down outputs by their companion scales
int compute_single_expert_ref(
    const NVFP4ExpertBlob& blob,
    const float* x,
    int64_t n_embd,
    int64_t n_ff_exp,
    float act_beta,
    float act_linear_beta,
    float* out);

int compute_expert_routing_ref(
    const float* router_weights,
    const float* x,
    int64_t n_tok,
    int64_t n_embd,
    int64_t n_expert,
    int64_t k,
    ExpertRouting* out_routing);

int compute_expert_output_ref(
    const NVFP4ExpertBlob* expert_blobs,
    const float* x,
    const ExpertRouting* routing,
    int64_t n_tok,
    int64_t n_embd,
    int64_t n_ff_exp,
    float act_beta,
    float act_linear_beta,
    float* out);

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
    float* out);

} // namespace cpu

} // namespace strata::inkling2
