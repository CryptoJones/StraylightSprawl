// tests/cuda/inkling2_mock_helper.cpp - Mock strata_helper_abi worker library for Inkling 2 S6 tests.
//
// Implements the full strata_helper_api_v1 contract in host memory:
//   - Preflight, open, fill_slot, verify_slot, read_slot, begin, finish, gib
//   - Consumes Inkling's packed slot layout:
//       [gate_up NVFP4 weights (2 * n_ff * (n_embd / 64) * 36)]
//       [down    NVFP4 weights (n_embd * (n_ff / 64) * 36)]
//       [float gate_up_scale][float down_scale]  (from blk.*.ffn_*_exps.scale)
//   - Default mode evaluates exact NVFP4 + companion scales + SITU activation so session parity
//     tests verify both ABI data flow and mathematical equivalence against the CPU oracle.
//   - Setting INKLING2_MOCK_DETERMINISTIC=1 switches begin() to return deterministic finite vectors
//     keyed by (slot, scale, token) for synthetic helper integration tests.
#include "strata/helper/strata_helper_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct strata_helper_device {
    int device = 0;
    int64_t n_embd = 0;
    int64_t n_ff = 0;
    int64_t max_entries = 0;
    int64_t max_tokens = 0;
    bool native = false;
    bool deterministic = false;

    std::vector<std::vector<uint8_t>> slots;
    std::vector<float> h_x;
    std::vector<float> h_out;
    int32_t n_entries = 0;
    bool pending = false;
};

namespace {

int fail(char* err, size_t cap, const std::string& msg, int code = 1) {
    if (err && cap) std::snprintf(err, cap, "%s", msg.c_str());
    return code;
}

float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7Fu) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = (exp == 0) ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}

float fp16_to_fp32_bits(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float m = (float) mant;
            int e = -14;
            while (m < 1024.0f) { m *= 2.0f; --e; }
            bits = sign | ((uint32_t) (e + 127) << 23) | ((uint32_t) (m - 1024.0f) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

void dequant_q8_0_row(const uint8_t* p, int64_t cols, float* out) {
    for (int64_t b = 0; b < cols / 32; ++b) {
        const uint8_t* blk = p + b * 34;
        const uint16_t bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = fp16_to_fp32_bits(bits);
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = (float) q[j] * d;
    }
}

void dequant_nvfp4_row(const uint8_t* p, int64_t cols, float* out) {
    static constexpr int8_t kFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int64_t n_blk = cols / 64;
    for (int64_t b = 0; b < n_blk; ++b) {
        const uint8_t* blk = p + b * 36;
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3_to_fp32(blk[s]);
            const uint8_t* sq = blk + 4 + s * 8;
            for (int j = 0; j < 8; ++j) {
                out[b * 64 + s * 16 + j] = (float) kFp4[sq[j] & 0xfu] * d;
                out[b * 64 + s * 16 + j + 8] = (float) kFp4[sq[j] >> 4] * d;
            }
        }
    }
}

int w_device_count(void) { return 2; }

int w_device_name(int device, char* name, size_t cap) {
    std::snprintf(name, cap, "inkling2-mock-helper-dev%d", device);
    return 0;
}

int w_preflight(int device, double* free_gib, char* err, size_t cap) {
    if (device < 0 || device >= w_device_count()) {
        return fail(err, cap, "mock helper: invalid device ordinal " + std::to_string(device));
    }
    if (free_gib) *free_gib = 8.0;
    return 0;
}

int w_open(int device, const strata_helper_open_params* p, strata_helper_device** out, char* err, size_t cap) {
    if (!p || !out || p->n_slots <= 0 || !p->slot_bytes || p->max_entries <= 0 || p->max_tokens <= 0 ||
        p->n_embd <= 0 || p->n_ff <= 0) {
        return fail(err, cap, "mock helper: bad open parameters");
    }
    if (device < 0 || device >= w_device_count()) return fail(err, cap, "mock helper: device not visible");
    auto* d = new strata_helper_device();
    d->device = device;
    d->n_embd = p->n_embd;
    d->n_ff = p->n_ff;
    d->max_entries = p->max_entries;
    d->max_tokens = p->max_tokens;
    d->native = p->native != 0;
    const char* det_env = std::getenv("INKLING2_MOCK_DETERMINISTIC");
    d->deterministic = det_env != nullptr && det_env[0] == '1';
    d->slots.resize((size_t) p->n_slots);
    for (int64_t s = 0; s < p->n_slots; ++s) {
        if (p->slot_bytes[s] <= 0) {
            delete d;
            return fail(err, cap, "mock helper: zero slot byte size");
        }
        d->slots[(size_t) s].assign((size_t) p->slot_bytes[s], 0);
    }
    d->h_x.resize((size_t) (p->max_tokens * p->n_embd));
    d->h_out.resize((size_t) (p->max_entries * p->n_embd));
    *out = d;
    return 0;
}

void w_close(strata_helper_device* d) { delete d; }

bool slot_bounds_ok(const strata_helper_device* d, int32_t slot, int64_t bytes) {
    return d && slot >= 0 && (size_t) slot < d->slots.size() && bytes > 0 &&
           (size_t) bytes <= d->slots[(size_t) slot].size();
}

int w_fill_slot(strata_helper_device* d, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_bounds_ok(d, slot, bytes) || !blob) return fail(err, cap, "mock helper: bad fill_slot args");
    std::memcpy(d->slots[(size_t) slot].data(), blob, (size_t) bytes);
    return 0;
}

int w_verify_slot(strata_helper_device* d, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_bounds_ok(d, slot, bytes) || !blob) return fail(err, cap, "mock helper: bad verify_slot args");
    if (std::memcmp(d->slots[(size_t) slot].data(), blob, (size_t) bytes) != 0) {
        return fail(err, cap, "mock helper: verify_slot content mismatch", 2);
    }
    return 0;
}

int w_read_slot(strata_helper_device* d, int32_t slot, uint8_t* dst, int64_t bytes, char* err, size_t cap) {
    if (!slot_bounds_ok(d, slot, bytes) || !dst) return fail(err, cap, "mock helper: bad read_slot args");
    std::memcpy(dst, d->slots[(size_t) slot].data(), (size_t) bytes);
    return 0;
}

int w_begin(strata_helper_device* d, const strata_helper_launch* L, char* err, size_t cap) {
    if (!d || !L || !L->x || L->n_tok <= 0 || L->n_tok > d->max_tokens || L->n_entries < 0 ||
        L->n_entries > d->max_entries) {
        return fail(err, cap, "mock helper: launch out of bounds");
    }
    d->n_entries = L->n_entries;
    d->pending = true;
    if (L->n_entries == 0) return 0;

    const int64_t H = d->n_embd;
    const int64_t FF = d->n_ff;
    std::memcpy(d->h_x.data(), L->x, (size_t) (L->n_tok * H) * sizeof(float));
    std::fill(d->h_out.begin(), d->h_out.begin() + (size_t) (L->n_entries * H), 0.0f);

    if (H % 64 != 0 || FF % 64 != 0) return fail(err, cap, "mock helper: NVFP4 dims must be divisible by 64");
    const bool q8 = L->gu_type == 8 && L->d_type == 8;
    const size_t gu_row = q8 ? (size_t) (H / 32) * 34 : (size_t) (H / 64) * 36;
    const size_t dn_row = q8 ? (size_t) (FF / 32) * 34 : (size_t) (FF / 64) * 36;
    const size_t gu_bytes = (size_t) (2 * FF) * gu_row;
    const size_t dn_bytes = (size_t) H * dn_row;
    const size_t expected_slot_bytes = gu_bytes + dn_bytes + (q8 ? 0 : 2 * sizeof(float));

    std::vector<float> w_row((size_t) std::max(H, FF));
    std::vector<float> h_hidden((size_t) FF);

    for (int32_t g = 0; g < L->n_groups; ++g) {
        const int32_t slot = L->slot[g];
        if (slot < 0 || (size_t) slot >= d->slots.size() ||
            d->slots[(size_t) slot].size() < (d->deterministic ? 1u : expected_slot_bytes)) {
            return fail(err, cap, "mock helper: bad slot or missing companion scale trailer (slot=" +
                        std::to_string(slot) + " have=" + std::to_string(d->slots[(size_t) slot].size()) +
                        " need=" + std::to_string(expected_slot_bytes) + " q8=" + (q8 ? "1" : "0") +
                        " gu=" + std::to_string(L->gu_type) + " d=" + std::to_string(L->d_type) + ")");
        }
        const uint8_t* sptr = d->slots[(size_t) slot].data();
        const uint8_t* gu_ptr = sptr;
        const uint8_t* dn_ptr = sptr + gu_bytes;
        float scales[2] = {1.0f, 1.0f};
        if (!q8 && !d->deterministic) std::memcpy(scales, sptr + gu_bytes + dn_bytes, sizeof scales);
        const float gs = scales[0];
        const float ds = scales[1];

        for (int32_t i = L->start[g]; i < L->start[g + 1]; ++i) {
            const int32_t tok = L->tok[i];
            if (tok < 0 || tok >= L->n_tok) return fail(err, cap, "mock helper: token index out of bounds");
            const float* xt = d->h_x.data() + (size_t) tok * (size_t) H;
            float* yt = d->h_out.data() + (size_t) i * (size_t) H;

            if (d->deterministic) {
                const float tag = (0.01f * (float) ((slot % 17) + 1)) * (gs * ds);
                for (int64_t o = 0; o < H; ++o) {
                    yt[o] = tag * (0.25f * xt[o] + 0.05f * std::sin((float) (o + tok + slot)));
                }
                continue;
            }

            auto dequant_row = q8 ? dequant_q8_0_row : dequant_nvfp4_row;
            for (int64_t f = 0; f < FF; ++f) {
                dequant_row(gu_ptr + (size_t) f * gu_row, H, w_row.data());
                double dg = 0.0;
                for (int64_t c = 0; c < H; ++c) dg += (double) xt[c] * (double) w_row[(size_t) c];
                const float gf = (float) dg * gs;

                dequant_row(gu_ptr + (size_t) (FF + f) * gu_row, H, w_row.data());
                double du = 0.0;
                for (int64_t c = 0; c < H; ++c) du += (double) xt[c] * (double) w_row[(size_t) c];
                const float uf = (float) du * gs;

                const float sig = 1.0f / (1.0f + std::exp(-gf));
                h_hidden[(size_t) f] = (4.0f * std::tanh(gf / 4.0f) * sig) * (25.0f * std::tanh(uf / 25.0f));
            }
            for (int64_t o = 0; o < H; ++o) {
                dequant_row(dn_ptr + (size_t) o * dn_row, FF, w_row.data());
                double dd = 0.0;
                for (int64_t f = 0; f < FF; ++f) dd += (double) h_hidden[(size_t) f] * (double) w_row[(size_t) f];
                yt[o] = (float) dd * ds;
            }
        }
    }
    return 0;
}

int w_finish(strata_helper_device* d, const float** rows, char* err, size_t cap) {
    if (!d || !rows) return fail(err, cap, "mock helper: bad finish args");
    if (!d->pending) return fail(err, cap, "mock helper: finish without begin");
    d->pending = false;
    *rows = d->h_out.data();
    return 0;
}

double w_gib(strata_helper_device* d) {
    if (!d) return 0.0;
    size_t bytes = 0;
    for (const auto& s : d->slots) bytes += s.size();
    return (double) bytes / 1073741824.0;
}

const strata_helper_api kApi = {
    STRATA_HELPER_ABI_VERSION,
    (uint32_t) sizeof(strata_helper_api),
    "inkling2-mock",
    w_device_count,
    w_device_name,
    w_preflight,
    w_open,
    w_close,
    w_fill_slot,
    w_verify_slot,
    w_read_slot,
    w_begin,
    w_finish,
    w_gib,
    0,
    nullptr,
};

}  // namespace

extern "C"
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const strata_helper_api* strata_helper_api_v1(void) {
    return &kApi;
}
