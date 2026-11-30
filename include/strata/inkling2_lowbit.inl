// Shared low-bit block dots. Included twice: host (cpu reference) and __device__ (HIP helper).
//
// Bit layouts follow llama.cpp dequantize_row_* in ggml-quants.c at e18d1b215, which matches
// the vulkan shaders dequant_iq1_s / iq2_xxs / iq2_xs / iq2_s / q2_0. Grid bytes are
// little-endian: element j is byte j of the uint64/uint32 entry. IQ1_S bytes are signed.
// IQ2/IQ3 grid bytes are unsigned magnitudes; the sign is a separate bit.
//
// Caller defines:
//   STRATA_LB_QUAL          inline   or  __device__
//   STRATA_LB_U64(name, i)  uint64 table lookup
//   STRATA_LB_U32(name, i)  uint32 table lookup
// x == nullptr skips the dot. y == nullptr skips the store. Element order matches ggml.

#ifndef STRATA_LB_QUAL
#error "STRATA_LB_QUAL must be set before including inkling2_lowbit.inl"
#endif
#ifndef STRATA_LB_U64
#error "STRATA_LB_U64 must be set before including inkling2_lowbit.inl"
#endif
#ifndef STRATA_LB_U32
#error "STRATA_LB_U32 must be set before including inkling2_lowbit.inl"
#endif

#define LB_EMIT(sum, idx, value)                    \
    do {                                            \
        const float lb_v_ = (value);                \
        if (y) y[(idx)] = lb_v_;                    \
        if (x) (sum) += static_cast<double>(lb_v_) * static_cast<double>(x[(idx)]); \
        ++(idx);                                    \
    } while (0)

STRATA_LB_QUAL uint16_t lb_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

STRATA_LB_QUAL uint32_t lb_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

STRATA_LB_QUAL float lb_f16(const uint8_t* p) {
    return strata::kernels::f32_from_f16(lb_u16(p));
}

STRATA_LB_QUAL float lb_bits_f32(uint32_t bits) {
    float out;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    memcpy(&out, &bits, sizeof(out));
#else
    std::memcpy(&out, &bits, sizeof(out));
#endif
    return out;
}

// ggml_e8m0_to_fp32_half. Pairs with the doubled E2M1 table. No NaN handling, same as ggml.
STRATA_LB_QUAL float lb_e8m0_half(uint8_t e) {
    const uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    return lb_bits_f32(bits);
}

STRATA_LB_QUAL uint8_t lb_kmask(int j) {
    return static_cast<uint8_t>(1u << j);
}

// ksigns_iq2xs[i] == i | ((popcount(i) & 1) << 7), i in 0..127.
STRATA_LB_QUAL constexpr uint8_t lb_ksign(int i) {
    i &= 127;
    int pc = 0;
    for (int b = 0; b < 7; ++b) pc += (i >> b) & 1;
    return static_cast<uint8_t>(i | ((pc & 1) << 7));
}

STRATA_LB_QUAL float lb_signed(uint8_t signs, int j) {
    return (signs & lb_kmask(j)) ? -1.f : 1.f;
}

STRATA_LB_QUAL uint8_t lb_b64(uint64_t g, int j) {
    return static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
}

STRATA_LB_QUAL int8_t lb_s64(uint64_t g, int j) {
    return static_cast<int8_t>(lb_b64(g, j));
}

STRATA_LB_QUAL uint8_t lb_b32(uint32_t g, int j) {
    return static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
}

STRATA_LB_QUAL float lb_iq4nl(int nibble) {
    constexpr int8_t k[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return static_cast<float>(k[nibble & 15]);
}

STRATA_LB_QUAL float lb_fp4(int nibble) {
    constexpr int8_t k[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return static_cast<float>(k[nibble & 15]);
}

// 6-bit Q3_K scale, direct form of dequantize_row_q3_K's aux shuffle. Result is 0..63.
STRATA_LB_QUAL int lb_q3_us(const uint8_t* scales, int is) {
    if (is < 4)  return (scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4);
    if (is < 8)  return (scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4);
    if (is < 12) return (scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4);
    return (scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4);
}

// IQ1_S: 50 bytes, 256 values. d, qs[32], qh[8] as uint16.
STRATA_LB_QUAL double lb_dot_iq1_s(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_f16(blk);
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 34;
    double sum = 0.0;
    int i = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t h = lb_u16(qh + ib * 2);
        const float dl = d * static_cast<float>(2 * ((h >> 12) & 7) + 1);
        const float delta = (h & 0x8000) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const int idx = qs[ib * 4 + l] | (((h >> (3 * l)) & 7) << 8);
            const uint64_t grid = STRATA_LB_U64(iq1s_grid, idx);
            for (int j = 0; j < 8; ++j)
                LB_EMIT(sum, i, dl * (static_cast<float>(lb_s64(grid, j)) + delta));
        }
    }
    return sum;
}

// IQ2_XXS: 66 bytes, 256 values. 8 groups of 4 grid bytes + 4 sign/scale bytes.
STRATA_LB_QUAL double lb_dot_iq2_xxs(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_f16(blk);
    const uint8_t* qs = blk + 2;
    double sum = 0.0;
    int i = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* g = qs + ib * 8;
        const uint32_t aux = lb_u32(g + 4);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = STRATA_LB_U64(iq2xxs_grid, g[l]);
            const uint8_t signs = lb_ksign(static_cast<int>((aux >> (7 * l)) & 127));
            for (int j = 0; j < 8; ++j)
                LB_EMIT(sum, i, db * static_cast<float>(lb_b64(grid, j)) * lb_signed(signs, j));
        }
    }
    return sum;
}

// IQ2_XS: 74 bytes. uint16 qs packs a 9-bit grid index and a 7-bit sign index.
STRATA_LB_QUAL double lb_dot_iq2_xs(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_f16(blk);
    const uint8_t* qs = blk + 2;
    const uint8_t* scales = blk + 66;
    double sum = 0.0;
    int i = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib] & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = lb_u16(qs + (ib * 4 + l) * 2);
            const uint64_t grid = STRATA_LB_U64(iq2xs_grid, q & 511);
            const uint8_t signs = lb_ksign(q >> 9);
            const float db = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j)
                LB_EMIT(sum, i, db * static_cast<float>(lb_b64(grid, j)) * lb_signed(signs, j));
        }
    }
    return sum;
}

// IQ2_S: 82 bytes. Signs are raw bytes in the second half of qs, not a ksigns lookup.
// Grid index: qs[l] | ((qh << (8-2*l)) & 0x300). Shift binds tighter than '&', matching ggml.
STRATA_LB_QUAL double lb_dot_iq2_s(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_f16(blk);
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* scales = blk + 74;
    double sum = 0.0;
    int i = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib] & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const int shift = 8 - 2 * l;
            const int idx = qs[ib * 4 + l] | ((static_cast<int>(qh[ib]) << shift) & 0x300);
            const uint64_t grid = STRATA_LB_U64(iq2s_grid, idx);
            const uint8_t signs = qs[32 + ib * 4 + l];
            const float db = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j)
                LB_EMIT(sum, i, db * static_cast<float>(lb_b64(grid, j)) * lb_signed(signs, j));
        }
    }
    return sum;
}

// IQ3_XXS: 98 bytes. Grid codes occupy the first 64 bytes; sign/scale words follow.
STRATA_LB_QUAL double lb_dot_iq3_xxs(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_f16(blk);
    const uint8_t* qs = blk + 2;
    const uint8_t* signs_and_scales = qs + 64;
    double sum = 0.0;
    int i = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux = lb_u32(signs_and_scales + ib * 4);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = lb_ksign(static_cast<int>((aux >> (7 * l)) & 127));
            const uint32_t g1 = STRATA_LB_U32(iq3xxs_grid, qs[ib * 8 + 2 * l]);
            const uint32_t g2 = STRATA_LB_U32(iq3xxs_grid, qs[ib * 8 + 2 * l + 1]);
            // y[0..3] is grid1, y[4..7] is grid2. Not interleaved.
            for (int j = 0; j < 4; ++j)
                LB_EMIT(sum, i, db * static_cast<float>(lb_b32(g1, j)) * lb_signed(signs, j));
            for (int j = 0; j < 4; ++j)
                LB_EMIT(sum, i, db * static_cast<float>(lb_b32(g2, j)) * lb_signed(signs, j + 4));
        }
    }
    return sum;
}

// IQ3_S: 110 bytes. One signs byte covers 8 outputs. qh high bit selects grid entry 256..511.
STRATA_LB_QUAL double lb_dot_iq3_s(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_f16(blk);
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 74;
    const uint8_t* scales = blk + 106;
    double sum = 0.0;
    int i = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const float db = d * static_cast<float>(1 + 2 * ((scales[ib / 2] >> (4 * (ib & 1))) & 0xF));
        const int hq = qh[ib];
        for (int l = 0; l < 4; ++l) {
            const int i1 = qs[ib * 8 + 2 * l] | ((hq << (8 - 2 * l)) & 256);
            const int i2 = qs[ib * 8 + 2 * l + 1] | ((hq << (7 - 2 * l)) & 256);
            const uint32_t g1 = STRATA_LB_U32(iq3s_grid, i1);
            const uint32_t g2 = STRATA_LB_U32(iq3s_grid, i2);
            const uint8_t sg = signs[ib * 4 + l];
            for (int j = 0; j < 4; ++j)
                LB_EMIT(sum, i, db * static_cast<float>(lb_b32(g1, j)) * lb_signed(sg, j));
            for (int j = 0; j < 4; ++j)
                LB_EMIT(sum, i, db * static_cast<float>(lb_b32(g2, j)) * lb_signed(sg, j + 4));
        }
    }
    return sum;
}

// Q3_K: 110 bytes. hmask[32], qs[64], scales[12], fp16 d at offset 108.
// Output order is the scalar dequantize_row_q3_K loop (groups of 16).
STRATA_LB_QUAL double lb_dot_q3_k(const uint8_t* blk, const float* x, float* y) {
    const uint8_t* hm = blk;
    const uint8_t* qbase = blk + 32;
    const uint8_t* scales = blk + 96;
    const float d = lb_f16(blk + 108);
    double sum = 0.0;
    int i = 0;
    int is = 0;
    uint8_t m = 1;
    const uint8_t* q = qbase;
    for (int n = 0; n < 2; ++n) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            const float dl0 = d * static_cast<float>(lb_q3_us(scales, is++) - 32);
            for (int l = 0; l < 16; ++l) {
                const int qv = (q[l] >> shift) & 3;
                const int h = (hm[l] & m) ? 0 : 4;
                LB_EMIT(sum, i, dl0 * static_cast<float>(qv - h));
            }
            const float dl1 = d * static_cast<float>(lb_q3_us(scales, is++) - 32);
            for (int l = 0; l < 16; ++l) {
                const int qv = (q[l + 16] >> shift) & 3;
                const int h = (hm[l + 16] & m) ? 0 : 4;
                LB_EMIT(sum, i, dl1 * static_cast<float>(qv - h));
            }
            shift += 2;
            m = static_cast<uint8_t>(m << 1);
        }
        q += 32;
    }
    return sum;
}

// Q2_0: 18 bytes, 64 values. Code 00,01,10,11 -> -1,0,+1,+2, times fp16 d.
STRATA_LB_QUAL double lb_dot_q2_0(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_f16(blk);
    const uint8_t* qs = blk + 2;
    double sum = 0.0;
    int i = 0;
    for (int j = 0; j < 64; ++j) {
        const int code = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
        LB_EMIT(sum, i, d * static_cast<float>(code - 1));
    }
    return sum;
}

// IQ4_NL: 18 bytes, 32 values. Low nibble is elements 0..15, high nibble is 16..31.
STRATA_LB_QUAL double lb_dot_iq4_nl(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_f16(blk);
    const uint8_t* qs = blk + 2;
    double sum = 0.0;
    int i = 0;
    for (int j = 0; j < 16; ++j)
        LB_EMIT(sum, i, d * lb_iq4nl(qs[j] & 0xF));
    for (int j = 0; j < 16; ++j)
        LB_EMIT(sum, i, d * lb_iq4nl(qs[j] >> 4));
    return sum;
}

// MXFP4: 17 bytes, 32 values. E8M0 byte, then 16 nibble bytes. Same split as IQ4_NL.
STRATA_LB_QUAL double lb_dot_mxfp4(const uint8_t* blk, const float* x, float* y) {
    const float d = lb_e8m0_half(blk[0]);
    const uint8_t* qs = blk + 1;
    double sum = 0.0;
    int i = 0;
    for (int j = 0; j < 16; ++j)
        LB_EMIT(sum, i, d * lb_fp4(qs[j] & 0xF));
    for (int j = 0; j < 16; ++j)
        LB_EMIT(sum, i, d * lb_fp4(qs[j] >> 4));
    return sum;
}

STRATA_LB_QUAL double lb_dot_type(int type, const uint8_t* blk, const float* x, float* y) {
    switch (type) {
    case 11: return lb_dot_q3_k(blk, x, y);
    case 16: return lb_dot_iq2_xxs(blk, x, y);
    case 17: return lb_dot_iq2_xs(blk, x, y);
    case 18: return lb_dot_iq3_xxs(blk, x, y);
    case 19: return lb_dot_iq1_s(blk, x, y);
    case 20: return lb_dot_iq4_nl(blk, x, y);
    case 21: return lb_dot_iq3_s(blk, x, y);
    case 22: return lb_dot_iq2_s(blk, x, y);
    case 39: return lb_dot_mxfp4(blk, x, y);
    case 42: return lb_dot_q2_0(blk, x, y);
    default: return 0.0;
    }
}

#undef LB_EMIT
