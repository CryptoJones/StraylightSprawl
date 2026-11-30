// src/prefill/inkling_experts.hpp - CUDA0 grouped primary expert kernels for Inkling 2 Mini.
#pragma once

#include <cstdint>
#include <string>

namespace strata::core {

inline constexpr int kInklingPrimaryMaxBatch = 8;
inline constexpr int kInklingPrimaryMaxEntries = 64;

struct InklingPrimaryBatch {
    const uint8_t* blob_ptrs[kInklingPrimaryMaxEntries] = {};
    int32_t start[kInklingPrimaryMaxEntries + 1] = {};
    int32_t tok[kInklingPrimaryMaxEntries] = {};
    int32_t out_slot[kInklingPrimaryMaxEntries] = {};
    uint8_t entry_mask[kInklingPrimaryMaxEntries] = {};
    float weights[kInklingPrimaryMaxEntries] = {};
    int32_t n_groups = 0;
    int32_t n_entries = 0;
    int32_t n_tokens = 0;
    int32_t k = 0;
    int32_t n_embd = 0;
    int32_t n_ff = 0;
    uint32_t gu_type = 0;
    uint32_t d_type = 0;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
};

/// Returns true when CUDA0 primary expert kernels support `(gu_type, d_type)` at `(n_embd, n_ff)`.
bool inkling_primary_types_supported(uint32_t gu_type, uint32_t d_type, int64_t n_embd, int64_t n_ff);

/// `Project` runs gate/up+SITU and down. `Reduce` writes the weighted sum into `d_moe_out`.
/// `All` does both. Splitting them lets the project overlap a helper roundtrip before the partial sum arrives.
enum class InklingPrimaryPhase { Project, Reduce, All };

/// Launches grouped gate_up+SITU, down, and deterministic weighted reduction on `stream`.
/// `d_hidden` must hold at least `n_entries * n_ff` floats; `d_out_rows` must hold at least `n_tokens * k * n_embd`
/// floats. `d_extra_add` (nullable) is added into `d_moe_out` during the final reduction pass.
bool launch_inkling_primary_experts(const InklingPrimaryBatch& batch, const float* d_x, float* d_hidden,
                                    float* d_out_rows, const float* d_extra_add, float* d_moe_out, void* stream,
                                    std::string& err, InklingPrimaryPhase phase = InklingPrimaryPhase::All);

}  // namespace strata::core
