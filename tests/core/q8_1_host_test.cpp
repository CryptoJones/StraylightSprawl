// tests/core/q8_1_host_test.cpp - host Q8_1 activation bytes, without a device.
#include "strata/kernels/q8_1_host.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
    else std::fprintf(stderr, "ok: %s\n", what);
}
}  // namespace

int main() {
    using namespace strata::kernels;
    constexpr int64_t kH = 2560, kNTok = 3;
    check(q8_1_row_bytes(kH) == (size_t) (kH / 32) * 36, "36 bytes per 32 activations");
    std::vector<float> x((size_t) (kNTok * kH));
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.037f * (float) ((int) (i % 41) - 20);
    std::vector<uint8_t> q8((size_t) kNTok * q8_1_row_bytes(kH));
    quantize_q8_1_rows_host(x.data(), kNTok, kH, q8.data());
    check(q8.size() < x.size() * sizeof(float), "Q8_1 upload is smaller than FP32");

    std::vector<float> back(x.size());
    dequant_q8_1_rows_host(q8.data(), kNTok, kH, back.data());
    double sum2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        sum2 += (double) (back[i] - x[i]) * (back[i] - x[i]);
        ref2 += (double) x[i] * x[i];
    }
    const double l2 = std::sqrt(sum2 / (ref2 > 0 ? ref2 : 1.0));
    std::fprintf(stderr, "q8_1 host L2=%.6f\n", l2);
    check(l2 < 0.01, "Q8_1 round trip within quantized-activation tolerance");

    // A half-overflowing sum clamps to the largest finite half instead of inf.
    std::vector<float> big(32, 10000.0f);
    std::vector<uint8_t> bb(q8_1_row_bytes(32));
    quantize_q8_1_rows_host(big.data(), 1, 32, bb.data());
    auto* block = reinterpret_cast<const Q8_1HostBlock*>(bb.data());
    check(block->s == f16_from_f32(kQ8_1HalfMax), "finite-half sum clamp");
    check(block->qs[0] != 0, "clamped block still quantizes");

    std::fprintf(stderr, "%s\n", fails ? "q8_1_host_test: FAILED" : "q8_1_host_test: all checks passed");
    return fails ? 1 : 0;
}
