// include/strata/inkling2_nvfp4.hpp - NVFP4 format definitions for Inkling 2 Mini expert weights.
//
// Layout matches ggml block_nvfp4 (llama.cpp e18d1b215, ggml-common.h / ggml-quants.c
// dequantize_row_nvfp4) and the engine CPU fallback in inkling_session:
//   - 4 UE4M3 scales, one per 16-element sub-block
//   - 32 packed E2M1 bytes. Within sub-block s, qs[s*8 + j] holds elements
//     s*16+j (low nibble) and s*16+8+j (high nibble). That is split-8 inside
//     each group of 16, not a 32/32 split of the whole 64-element block.
//   Total: 36 bytes, 64 values.
//
// E2M1 codes are ggml kvalues_fp4 (doubled OCP E2M1):
//   0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
//
// UE4M3 scales follow ggml_ue4m3_to_fp32: 0 and 0x7F decode as 0, the sign bit
// is ignored, subnormals are ldexp(man, -9), normals are ldexp(1+man/8, exp-7),
// and the result is multiplied by 0.5 so it pairs with the doubled E2M1 table.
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

// E2M1 value table (doubled from OCP MX spec). Same bytes as ggml kvalues_fp4.
constexpr int8_t kE2M1Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_NVFP4_HD __host__ __device__
#else
#define STRATA_NVFP4_HD
#endif

// Decode one E2M1 nibble to the doubled ggml kvalues_fp4 magnitude.
STRATA_NVFP4_HD inline float e2m1_to_float(uint8_t nibble) {
    constexpr int8_t kValues[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    return static_cast<float>(kValues[nibble & 0xF]);
}

// Decode one UE4M3 scale byte the way ggml_ue4m3_to_fp32 does.
// Powers of two here are exact in fp32 for the UE4M3 exponent range, so this
// matches ldexp bit-for-bit without pulling <cmath> into device code.
STRATA_NVFP4_HD inline float ue4m3_to_float(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (static_cast<int>(x) >> 3) & 0xF;
    const int man = static_cast<int>(x) & 0x7;
    float raw;
    if (exp == 0) {
        raw = static_cast<float>(man) * (1.0f / 512.0f);   // ldexp(man, -9)
    } else {
        const int e = exp - 7;
        const float pow2 = (e >= 0) ? static_cast<float>(1 << e)
                                    : (1.0f / static_cast<float>(1 << -e));
        raw = (1.0f + static_cast<float>(man) * (1.0f / 8.0f)) * pow2;
    }
    return raw * 0.5f;
}

// One dequantized element of a block. elem_in_block is in [0, 64).
STRATA_NVFP4_HD inline float nvfp4_dequant_element(const NVFP4Block& block, int elem_in_block) {
    const int sub = elem_in_block >> 4;          // 16-element sub-block, 0..3
    const int within = elem_in_block & 15;       // 0..15 inside that sub-block
    const int j = within & 7;                    // byte within the 8-byte sub-block
    const uint8_t byte = block.qs[sub * 8 + j];
    const uint8_t nibble = (within < 8) ? (byte & 0x0F) : static_cast<uint8_t>(byte >> 4);
    return ue4m3_to_float(block.d[sub]) * e2m1_to_float(nibble);
}

#undef STRATA_NVFP4_HD

// Bytes per row of n NVFP4 elements (n must be a multiple of kNVFP4BlockSize)
inline constexpr size_t nvfp4_row_bytes(int64_t n) {
    return static_cast<size_t>(n / kNVFP4BlockSize) * sizeof(NVFP4Block);
}

} // namespace strata::inkling2
