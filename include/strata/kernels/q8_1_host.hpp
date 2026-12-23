// include/strata/kernels/q8_1_host.hpp - host-side ggml block_q8_1 activation bytes.
//
// The helper kernels quantize FP32 activations to Q8_1 on the device.  Over a slow
// external link it is cheaper to quantize on the host and upload the 36-byte
// blocks (1.125 B/elem) than the FP32 rows (4 B/elem).  This is the host half of
// that contract: the same finite-scale rule as q8_1_finite.hpp, written with the
// bit-exact f16_from_f32/f32_from_f16 converters so the CPU reference worker and
// the engine agree on the byte layout without a device launch.
#pragma once

#include "strata/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels {

struct Q8_1HostBlock {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(Q8_1HostBlock) == 36, "ggml block_q8_1 is 36 bytes");

constexpr float kQ8_1HalfMax = 65504.0f;

inline size_t q8_1_row_bytes(int64_t n_cols) {
    return n_cols <= 0 ? 0 : (size_t) (n_cols / 32) * sizeof(Q8_1HostBlock);
}

inline float q8_1_finite_host(float v) {
    return std::fabs(v) > kQ8_1HalfMax ? std::copysign(kQ8_1HalfMax, v) : v;
}

inline void quantize_q8_1_rows_host(const float* x, int64_t n_rows, int64_t n_cols, uint8_t* out) {
    if (!x || !out || n_cols % 32 != 0) return;
    const int64_t blocks_per_row = n_cols / 32;
    for (int64_t row = 0; row < n_rows; ++row) {
        const float* src = x + row * n_cols;
        auto* dst = reinterpret_cast<Q8_1HostBlock*>(out) + row * blocks_per_row;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const float* v = src + b * 32;
            float amax = 0.0f, sum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = amax > std::fabs(v[j]) ? amax : std::fabs(v[j]);
                sum += v[j];
            }
            const float d = q8_1_finite_host(amax / 127.0f);
            dst[b].d = f16_from_f32(q8_1_finite_host(d));
            dst[b].s = f16_from_f32(q8_1_finite_host(sum));
            for (int j = 0; j < 32; ++j) {
                if (amax == 0.0f) { dst[b].qs[j] = 0; continue; }
                const float q = std::round(v[j] / d);
                dst[b].qs[j] = (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
            }
        }
    }
}

inline void dequant_q8_1_rows_host(const uint8_t* blocks, int64_t n_rows, int64_t n_cols, float* out) {
    if (!blocks || !out || n_cols % 32 != 0) return;
    const int64_t blocks_per_row = n_cols / 32;
    for (int64_t row = 0; row < n_rows; ++row) {
        const auto* src = reinterpret_cast<const Q8_1HostBlock*>(blocks) + row * blocks_per_row;
        float* dst = out + row * n_cols;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const float d = f32_from_f16(src[b].d);
            for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float) src[b].qs[j];
        }
    }
}

}  // namespace strata::kernels
