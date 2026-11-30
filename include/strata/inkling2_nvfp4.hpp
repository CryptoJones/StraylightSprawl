// include/strata/inkling2_nvfp4.hpp - NVFP4 format definitions for Inkling 2 Mini expert weights.
//
// NVFP4 is NVIDIA's 4-bit floating-point format with E4M3 (E2M1 after scaling) weights and
// per-sub-block UE4M3 scales. Used for the majority of Inkling 2 Mini's expert weights.
//
// Layout (per block of 64 elements):
//   - 4 bytes: UE4M3 scales (one per 16-element sub-block)
//   - 32 bytes: packed 4-bit E2M1 values (64 values, 2 per byte)
//   Total: 36 bytes per block, 64 values per block.
//
// E2M1 value table (doubled, from OCP MX spec):
//   0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
//
// Reference: ggml/src/ggml-common.h block_nvfp4, ggml/src/ggml-cuda/vecdotq.cuh vec_dot_nvfp4_q8_1
#pragma once

#include <cstdint>
#include <cstddef>

namespace strata::inkling2 {

// NVFP4 block: 64 elements, 36 bytes
struct NVFP4Block {
    uint8_t d[4];   // UE4M3 scales (one per 16-element sub-block)
    uint8_t qs[32]; // packed 4-bit E2M1 values (2 per byte)
};
static_assert(sizeof(NVFP4Block) == 36, "NVFP4 block must be 36 bytes");

constexpr int kNVFP4BlockSize = 64;      // elements per block
constexpr int kNVFP4SubBlockSize = 16;   // elements per sub-block
constexpr int kNVFP4ScalesPerBlock = 4;  // scales per block (one per sub-block)

// E2M1 value table (doubled from OCP MX spec)
// Index 0-7: positive; 8-15: negative (with 0 and 8 both representing 0)
constexpr int8_t kE2M1Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// Decode one E2M1 nibble to float
inline constexpr float e2m1_to_float(uint8_t nibble) {
    return static_cast<float>(kE2M1Values[nibble & 0xF]);
}

// Decode UE4M3 scale byte to float
// UE4M3: 1 sign bit, 4 exponent bits, 3 mantissa bits
// Exponent bias: 7 (like E4M3 but with 3-bit mantissa instead of 4)
// llama.cpp's NVFP4 dequantization applies an additional 0.5x factor to the decoded scale.
inline float ue4m3_to_float(uint8_t v) {
    const uint32_t sign = (v >> 7) & 1;
    const uint32_t exp = (v >> 3) & 0xF;
    const uint32_t mant = v & 0x7;

    float val;
    if (exp == 0) {
        // Subnormal: 2^(-7) * (mant/8)
        val = (1.0f / 128.0f) * (static_cast<float>(mant) / 8.0f);
    } else {
        // Normal: 2^(exp-7) * (1 + mant/8)
        // Use float exponentiation to handle negative exponents correctly
        int exp_val = static_cast<int>(exp) - 7;
        float pow2 = (exp_val >= 0) ? static_cast<float>(1 << exp_val)
                                    : (1.0f / static_cast<float>(1 << (-exp_val)));
        val = pow2 * (1.0f + static_cast<float>(mant) / 8.0f);
    }
    // Apply 0.5x factor per llama.cpp NVFP4 convention
    return (sign ? -val : val) * 0.5f;
}

// Bytes per row of n NVFP4 elements (n must be a multiple of kNVFP4BlockSize)
inline constexpr size_t nvfp4_row_bytes(int64_t n) {
    return static_cast<size_t>(n / kNVFP4BlockSize) * sizeof(NVFP4Block);
}

} // namespace strata::inkling2
