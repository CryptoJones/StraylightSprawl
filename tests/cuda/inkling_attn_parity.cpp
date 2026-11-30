// tests/cuda/inkling_attn_parity.cpp - CUDA parity test for Inkling 2 Mini relative-bias + sink attention.
//
// Tests against a C++ FP64 CPU oracle on synthetic inputs (RTX 4060 / CUDA 13.1):
//   1. Logical slot SWA vs full-attention mapping (40 SWA + 8 full = 48 slots).
//   2. SWA wrap-around at pos=1035 (1-token) and small-batch pos=1036..1039 (n_tok=4) with static
//      shortconv over (3, 6656), Q/K/V/R prep, FP16 KV ring, rel_bias, per-query sinks, and attn_gate.
//   3. Full-attention long context at pos=8500 (> log_scale_floor=8192) exercising:
//      - `tau = 1 + 0.1 * log(max(1, (pos + 1) / 8192))` scaling on Q and R
//      - dynamic per-head 4-tap K/V shortconv
//      - rel_bias lookup for dist < 1024 and zero-bias `-sink` fallback for dist >= 1024
//      - bounded-scratch split-K chunk striding (67 chunks across split_chunks=16)
//      - sink absorption (both normal sinks and strong sink-dominated head)
//      - both FP16 and INT8 `kv_q8` KV storage.
//   4. Small batch full-attention (`n_tok = 6 <= 8`) at pos=8201..8206 with `kv_q8`.
//
// Exit 77 when no CUDA device is available.
#include "strata/kernels/inkling_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) ck(cudaMalloc((void**) &ptr, n * sizeof(T)), "cudaMalloc");
    }
    explicit DevBuf(const std::vector<T>& host) : DevBuf(host.size()) {
        if (!host.empty()) ck(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    ~DevBuf() {
        if (ptr != nullptr) (void) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    std::vector<T> to_host() const {
        std::vector<T> out(count);
        if (count > 0) ck(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return out;
    }
};

std::vector<float> make_det(size_t n, uint32_t seed, float amp = 1.0f) {
    std::vector<float> out(n);
    uint64_t s = seed * 0x9e3779b97f4a7c15ull + 7ull;
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint32_t u = (uint32_t) ((s * 0x2545f4914f6cdd1dull) >> 40);
        const float f = ((float) u / (float) (1u << 23)) - 1.0f;
        out[i] = f * amp;
    }
    return out;
}

uint16_t f32_to_f16_bits(float v) {
    const __half_raw raw = __half_raw(__float2half_rn(v));
    return raw.x;
}

float f16_bits_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

void assert_close(const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol,
                  const char* label) {
    if (got.size() != ref.size()) throw std::runtime_error(std::string(label) + ": size mismatch");
    double max_abs = 0.0, max_rel = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            throw std::runtime_error(std::string(label) + ": non-finite at " + std::to_string(i));
        }
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        const double r = d / std::max(1.0, std::fabs((double) ref[i]));
        if (d > max_abs) {
            max_abs = d;
            max_rel = r;
            worst_i = i;
        }
        if (d > (double) atol + (double) rtol * std::fabs((double) ref[i])) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "%s: mismatch at %zu: got %.7g ref %.7g (diff %.3e)", label, i,
                          got[i], ref[i], d);
            throw std::runtime_error(msg);
        }
    }
    std::printf("  ok %-32s max_abs=%.3e max_rel=%.3e (idx=%zu)\n", label, max_abs, max_rel, worst_i);
}

void test_slot_schedule() {
    int swa_count = 0, full_count = 0;
    for (int s = 0; s < 48; ++s) {
        const bool swa = strata::kernels::inkling_logical_slot_is_swa(s);
        if (swa) ++swa_count;
        else ++full_count;
    }
    if (swa_count != 40 || full_count != 8) {
        throw std::runtime_error("expected 40 SWA and 8 full slots");
    }
    for (int full_slot : {5, 11, 17, 23, 29, 35, 41, 47}) {
        if (strata::kernels::inkling_logical_slot_is_swa(full_slot)) {
            throw std::runtime_error("expected full-attention slot " + std::to_string(full_slot));
        }
    }
    std::printf("  ok %-32s 40 SWA + 8 full verified\n", "logical_slot_schedule");
}

void cpu_prep_and_store(std::vector<float>& q, std::vector<float>& k, std::vector<float>& v,
                        std::vector<float>& r, const std::vector<float>& q_clip_w,
                        const std::vector<float>& rel_clip_w, std::vector<float>& ring, int ring_ch,
                        const std::vector<float>& k_conv_w, const std::vector<float>& v_conv_w,
                        const std::vector<float>* k_dyn, const std::vector<float>* v_dyn,
                        const std::vector<int64_t>& pos, int n_tok, const strata::kernels::InklingAttnConfig& cfg,
                        bool is_swa, int64_t kv_cap, std::vector<uint16_t>* k_f16, std::vector<uint16_t>* v_f16,
                        std::vector<int8_t>* k_q8, std::vector<int8_t>* v_q8, std::vector<uint16_t>* k_sc,
                        std::vector<uint16_t>* v_sc) {
    const int kv_dim = cfg.n_head_kv * cfg.head_dim;
    auto cpu_conv = [&](std::vector<float>& buf, int off, const std::vector<float>& w,
                        const std::vector<float>* dyn) {
        const double sc = 1.0 / std::sqrt(dyn ? 9.0 : 5.0);
        for (int c = 0; c < kv_dim; ++c) {
            const int h = c / cfg.head_dim;
            float h0 = ring[(size_t) 0 * ring_ch + off + c];
            float h1 = ring[(size_t) 1 * ring_ch + off + c];
            float h2 = ring[(size_t) 2 * ring_ch + off + c];
            for (int t = 0; t < n_tok; ++t) {
                const float cur = buf[(size_t) t * kv_dim + c];
                double sum = (double) h0 * w[(size_t) c * 4 + 0] + (double) h1 * w[(size_t) c * 4 + 1] +
                             (double) h2 * w[(size_t) c * 4 + 2] + (double) cur * w[(size_t) c * 4 + 3];
                if (dyn != nullptr) {
                    const float* dt = dyn->data() + ((size_t) t * cfg.n_head_kv + h) * 4;
                    sum += (double) dt[0] * cur + (double) dt[1] * h2 + (double) dt[2] * h1 + (double) dt[3] * h0;
                }
                buf[(size_t) t * kv_dim + c] = (float) (((double) cur + sum) * sc);
                h0 = h1;
                h1 = h2;
                h2 = cur;
            }
            ring[(size_t) 0 * ring_ch + off + c] = h0;
            ring[(size_t) 1 * ring_ch + off + c] = h1;
            ring[(size_t) 2 * ring_ch + off + c] = h2;
        }
    };
    cpu_conv(k, 0, k_conv_w, is_swa ? nullptr : k_dyn);
    cpu_conv(v, kv_dim, v_conv_w, is_swa ? nullptr : v_dyn);

    auto cpu_clip = [&](std::vector<float>& x, const std::vector<float>* sc, int heads, int dim, float thr) {
        for (int t = 0; t < n_tok; ++t) {
            for (int h = 0; h < heads; ++h) {
                double sq = 0.0;
                for (int c = 0; c < dim; ++c) {
                    float y = x[((size_t) t * heads + h) * dim + c];
                    if (sc != nullptr) y *= (*sc)[(size_t) h * dim + c];
                    x[((size_t) t * heads + h) * dim + c] = y;
                    sq += (double) y * (double) y;
                }
                const double norm = std::sqrt(sq);
                if (norm > thr) {
                    const float f = (float) ((double) thr / norm);
                    for (int c = 0; c < dim; ++c) x[((size_t) t * heads + h) * dim + c] *= f;
                }
            }
        }
    };
    cpu_clip(q, &q_clip_w, cfg.n_head, cfg.head_dim, cfg.qk_clip);
    cpu_clip(k, nullptr, cfg.n_head_kv, cfg.head_dim, cfg.qk_clip);

    // V RMSNorm
    for (int t = 0; t < n_tok; ++t) {
        for (int h = 0; h < cfg.n_head_kv; ++h) {
            double sq = 0.0;
            for (int c = 0; c < cfg.head_dim; ++c) {
                const double x = v[((size_t) t * cfg.n_head_kv + h) * cfg.head_dim + c];
                sq += x * x;
            }
            const float inv = (float) (1.0 / std::sqrt(sq / cfg.head_dim + cfg.rms_eps));
            for (int c = 0; c < cfg.head_dim; ++c) v[((size_t) t * cfg.n_head_kv + h) * cfg.head_dim + c] *= inv;
        }
    }
    cpu_clip(r, &rel_clip_w, cfg.n_head, cfg.n_rel, cfg.rel_clip);

    if (!is_swa) {
        for (int t = 0; t < n_tok; ++t) {
            const double ratio = (double) (pos[(size_t) t] + 1) / (double) cfg.log_scale_floor;
            const float tau = 1.0f + cfg.log_scale_alpha * (float) std::log(std::max(1.0, ratio));
            for (int i = 0; i < cfg.n_head * cfg.head_dim; ++i) q[(size_t) t * cfg.n_head * cfg.head_dim + i] *= tau;
            for (int i = 0; i < cfg.n_head * cfg.n_rel; ++i) r[(size_t) t * cfg.n_head * cfg.n_rel + i] *= tau;
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        const int64_t slot = is_swa ? (pos[(size_t) t] % kv_cap) : pos[(size_t) t];
        for (int kvh = 0; kvh < cfg.n_head_kv; ++kvh) {
            const size_t srow = (size_t) t * cfg.n_head_kv + kvh;
            const size_t drow = (size_t) slot * cfg.n_head_kv + kvh;
            if (k_f16 != nullptr) {
                for (int d = 0; d < cfg.head_dim; ++d) {
                    (*k_f16)[drow * cfg.head_dim + d] = f32_to_f16_bits(k[srow * cfg.head_dim + d]);
                    (*v_f16)[drow * cfg.head_dim + d] = f32_to_f16_bits(v[srow * cfg.head_dim + d]);
                }
            }
            if (k_q8 != nullptr) {
                for (int g = 0; g < cfg.head_dim / 64; ++g) {
                    float ak = 0.0f, av = 0.0f;
                    for (int i = 0; i < 64; ++i) {
                        ak = std::max(ak, std::fabs(k[srow * cfg.head_dim + g * 64 + i]));
                        av = std::max(av, std::fabs(v[srow * cfg.head_dim + g * 64 + i]));
                    }
                    const uint16_t hsk = f32_to_f16_bits(ak / 127.0f);
                    const uint16_t hsv = f32_to_f16_bits(av / 127.0f);
                    const float fk = f16_bits_to_f32(hsk);
                    const float fv = f16_bits_to_f32(hsv);
                    (*k_sc)[drow * 2 + g] = hsk;
                    (*v_sc)[drow * 2 + g] = hsv;
                    for (int i = 0; i < 64; ++i) {
                        const int qk = fk > 0.0f ? (int) std::lrintf(k[srow * cfg.head_dim + g * 64 + i] / fk) : 0;
                        const int qv = fv > 0.0f ? (int) std::lrintf(v[srow * cfg.head_dim + g * 64 + i] / fv) : 0;
                        (*k_q8)[drow * cfg.head_dim + g * 64 + i] = (int8_t) std::clamp(qk, -127, 127);
                        (*v_q8)[drow * cfg.head_dim + g * 64 + i] = (int8_t) std::clamp(qv, -127, 127);
                    }
                }
            }
        }
    }
}

std::vector<float> cpu_attn_oracle(const std::vector<float>& q, const std::vector<float>& r,
                                   const std::vector<float>& rel_bias, const std::vector<float>& sinks,
                                   const std::vector<float>* gate, const std::vector<int64_t>& pos, int n_tok,
                                   const strata::kernels::InklingAttnConfig& cfg, bool is_swa, int64_t kv_cap,
                                   const std::vector<uint16_t>* k_f16, const std::vector<uint16_t>* v_f16,
                                   const std::vector<int8_t>* k_q8, const std::vector<int8_t>* v_q8,
                                   const std::vector<uint16_t>* k_sc, const std::vector<uint16_t>* v_sc) {
    std::vector<float> out((size_t) n_tok * cfg.n_head * cfg.head_dim, 0.0f);
    const double inv_sqrt_d = 1.0 / std::sqrt((double) cfg.head_dim);
    const int g_count = cfg.n_head / cfg.n_head_kv;

    auto read_kv = [&](bool is_v, size_t row, int d) -> double {
        if (k_f16 != nullptr) {
            return (double) f16_bits_to_f32((is_v ? *v_f16 : *k_f16)[row * cfg.head_dim + d]);
        }
        const float sc = f16_bits_to_f32((is_v ? *v_sc : *k_sc)[row * 2 + (d / 64)]);
        return (double) ((is_v ? *v_q8 : *k_q8)[row * cfg.head_dim + d]) * (double) sc;
    };

    for (int t = 0; t < n_tok; ++t) {
        const int64_t pos_q = pos[(size_t) t];
        const int64_t win_start = is_swa ? std::max<int64_t>(0, pos_q - cfg.swa_window + 1) : 0;
        for (int h = 0; h < cfg.n_head; ++h) {
            const int kvh = h / g_count;
            std::vector<double> logits;
            std::vector<int64_t> slots;
            double max_l = 0.0;   // zero sink logit included
            for (int64_t pk = win_start; pk <= pos_q; ++pk) {
                const int64_t slot = is_swa ? (pk % kv_cap) : pk;
                const size_t row = (size_t) slot * cfg.n_head_kv + kvh;
                double dqk = 0.0;
                for (int d = 0; d < cfg.head_dim; ++d) {
                    dqk += (double) q[((size_t) t * cfg.n_head + h) * cfg.head_dim + d] * read_kv(false, row, d);
                }
                const int64_t dist = pos_q - pk;
                double bias = 0.0;
                if (dist >= 0 && dist < cfg.rel_extent) {
                    for (int rl = 0; rl < cfg.n_rel; ++rl) {
                        bias += (double) rel_bias[(size_t) dist * cfg.n_rel + rl] *
                                (double) r[((size_t) t * cfg.n_head + h) * cfg.n_rel + rl];
                    }
                }
                const double s = dqk * inv_sqrt_d + bias - (double) sinks[(size_t) t * cfg.n_head + h];
                logits.push_back(s);
                slots.push_back(slot);
                max_l = std::max(max_l, s);
            }
            double denom = std::exp(0.0 - max_l);
            std::vector<double> probs(logits.size());
            for (size_t j = 0; j < logits.size(); ++j) {
                probs[j] = std::exp(logits[j] - max_l);
                denom += probs[j];
            }
            for (int d = 0; d < cfg.head_dim; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < logits.size(); ++j) {
                    const size_t row = (size_t) slots[j] * cfg.n_head_kv + kvh;
                    acc += (probs[j] / denom) * read_kv(true, row, d);
                }
                double val = acc;
                if (gate != nullptr) {
                    const double gv = (*gate)[((size_t) t * cfg.n_head + h) * cfg.head_dim + d];
                    val *= 1.0 / (1.0 + std::exp(-gv));
                }
                out[((size_t) t * cfg.n_head + h) * cfg.head_dim + d] = (float) val;
            }
        }
    }
    return out;
}

void test_swa_wrap_fp16(cudaStream_t stream) {
    strata::kernels::InklingAttnConfig cfg;
    constexpr int kRingCh = 6656;
    constexpr int64_t kCap = 1032;   // accommodates 1024-cell SWA window + n_tok=4 batch without self-overwrite
    const int kv_dim = cfg.n_head_kv * cfg.head_dim;

    // Seed KV ring with positions 0..1034 (wraps around mod 1032 cleanly).
    std::vector<uint16_t> k_f16((size_t) kCap * kv_dim);
    std::vector<uint16_t> v_f16((size_t) kCap * kv_dim);
    {
        const std::vector<float> fk = make_det((size_t) 1035 * kv_dim, 101, 1.5f);
        const std::vector<float> fv = make_det((size_t) 1035 * kv_dim, 102, 1.0f);
        for (int64_t p = 0; p < 1035; ++p) {
            const int64_t slot = p % kCap;
            for (int c = 0; c < kv_dim; ++c) {
                k_f16[(size_t) slot * kv_dim + c] = f32_to_f16_bits(fk[(size_t) p * kv_dim + c]);
                v_f16[(size_t) slot * kv_dim + c] = f32_to_f16_bits(fv[(size_t) p * kv_dim + c]);
            }
        }
    }

    const std::vector<float> q_clip_w = make_det((size_t) cfg.n_head * cfg.head_dim, 103, 1.4f);
    const std::vector<float> rel_clip_w = make_det((size_t) cfg.n_head * cfg.n_rel, 104, 1.2f);
    const std::vector<float> k_conv_w = make_det((size_t) kv_dim * 4, 105, 0.35f);
    const std::vector<float> v_conv_w = make_det((size_t) kv_dim * 4, 106, 0.35f);
    const std::vector<float> rel_bias = make_det((size_t) cfg.rel_extent * cfg.n_rel, 107, 0.4f);
    std::vector<float> ring = make_det((size_t) 3 * kRingCh, 108, 0.8f);

    // 1. Single-token decode at pos = 1035 (past swa_window = 1024, forcing SWA wrap + distance mask).
    {
        std::vector<float> q = make_det((size_t) cfg.n_head * cfg.head_dim, 109, 3.0f);
        std::vector<float> k = make_det((size_t) kv_dim, 110, 3.0f);
        std::vector<float> v = make_det((size_t) kv_dim, 111, 2.0f);
        std::vector<float> r = make_det((size_t) cfg.n_head * cfg.n_rel, 112, 2.5f);
        const std::vector<float> sinks = make_det((size_t) cfg.n_head, 113, 2.0f);
        const std::vector<float> gate = make_det((size_t) cfg.n_head * cfg.head_dim, 114, 1.5f);
        const std::vector<int64_t> pos{1035};

        std::vector<float> cpu_q = q, cpu_k = k, cpu_v = v, cpu_r = r, cpu_ring = ring;
        std::vector<uint16_t> cpu_kf = k_f16, cpu_vf = v_f16;
        cpu_prep_and_store(cpu_q, cpu_k, cpu_v, cpu_r, q_clip_w, rel_clip_w, cpu_ring, kRingCh, k_conv_w, v_conv_w,
                           nullptr, nullptr, pos, 1, cfg, true, kCap, &cpu_kf, &cpu_vf, nullptr, nullptr, nullptr,
                           nullptr);
        const std::vector<float> ref = cpu_attn_oracle(cpu_q, cpu_r, rel_bias, sinks, &gate, pos, 1, cfg, true,
                                                       kCap, &cpu_kf, &cpu_vf, nullptr, nullptr, nullptr, nullptr);

        DevBuf<float> dq(q), dk(k), dv(v), dr(r), dqc(q_clip_w), drc(rel_clip_w), dring(ring), dkcw(k_conv_w),
            dvcw(v_conv_w), drb(rel_bias), dsinks(sinks), dgate(gate);
        DevBuf<uint16_t> dk16(k_f16), dv16(v_f16);
        DevBuf<int64_t> dpos(pos);
        constexpr int kSplitChunks = 16;
        DevBuf<float> dscratch((size_t) strata::kernels::inkling_attn_scratch_floats(kSplitChunks, 1, cfg));
        DevBuf<float> dout((size_t) cfg.n_head * cfg.head_dim);

        strata::kernels::InklingKvSlot slot{};
        slot.k_f16 = dk16.ptr;
        slot.v_f16 = dv16.ptr;
        slot.kv_cap = kCap;
        slot.is_swa = true;

        strata::kernels::inkling_attn_prep_and_store(dq.ptr, dk.ptr, dv.ptr, dr.ptr, dqc.ptr, drc.ptr, dring.ptr,
                                                     kRingCh, dkcw.ptr, dvcw.ptr, nullptr, nullptr, slot, dpos.ptr,
                                                     1, cfg, stream);
        strata::kernels::inkling_attn_forward(dq.ptr, dr.ptr, drb.ptr, dsinks.ptr, dgate.ptr, slot, dpos.ptr,
                                              dscratch.ptr, kSplitChunks, dout.ptr, 1, cfg, stream);
        ck(cudaStreamSynchronize(stream), "sync swa 1tok");
        assert_close(dout.to_host(), ref, 2e-4f, 2e-4f, "swa_wrap_1tok_pos1035_fp16");

        // Carry host copies forward for batch test right after.
        ring = std::move(cpu_ring);
        k_f16 = std::move(cpu_kf);
        v_f16 = std::move(cpu_vf);
    }

    // 2. Small-batch SWA wrap (n_tok = 4 at pos 1036..1039).
    {
        constexpr int T = 4;
        std::vector<float> q = make_det((size_t) T * cfg.n_head * cfg.head_dim, 115, 2.5f);
        std::vector<float> k = make_det((size_t) T * kv_dim, 116, 2.5f);
        std::vector<float> v = make_det((size_t) T * kv_dim, 117, 2.0f);
        std::vector<float> r = make_det((size_t) T * cfg.n_head * cfg.n_rel, 118, 2.5f);
        const std::vector<float> sinks = make_det((size_t) T * cfg.n_head, 119, 2.0f);
        const std::vector<float> gate = make_det((size_t) T * cfg.n_head * cfg.head_dim, 120, 1.5f);
        const std::vector<int64_t> pos{1036, 1037, 1038, 1039};

        std::vector<float> cpu_q = q, cpu_k = k, cpu_v = v, cpu_r = r, cpu_ring = ring;
        std::vector<uint16_t> cpu_kf = k_f16, cpu_vf = v_f16;
        cpu_prep_and_store(cpu_q, cpu_k, cpu_v, cpu_r, q_clip_w, rel_clip_w, cpu_ring, kRingCh, k_conv_w, v_conv_w,
                           nullptr, nullptr, pos, T, cfg, true, kCap, &cpu_kf, &cpu_vf, nullptr, nullptr, nullptr,
                           nullptr);
        const std::vector<float> ref = cpu_attn_oracle(cpu_q, cpu_r, rel_bias, sinks, &gate, pos, T, cfg, true,
                                                       kCap, &cpu_kf, &cpu_vf, nullptr, nullptr, nullptr, nullptr);

        DevBuf<float> dq(q), dk(k), dv(v), dr(r), dqc(q_clip_w), drc(rel_clip_w), dring(ring), dkcw(k_conv_w),
            dvcw(v_conv_w), drb(rel_bias), dsinks(sinks), dgate(gate);
        DevBuf<uint16_t> dk16(k_f16), dv16(v_f16);
        DevBuf<int64_t> dpos(pos);
        constexpr int kSplitChunks = 16;
        DevBuf<float> dscratch((size_t) strata::kernels::inkling_attn_scratch_floats(kSplitChunks, T, cfg));
        DevBuf<float> dout((size_t) T * cfg.n_head * cfg.head_dim);

        strata::kernels::InklingKvSlot slot{};
        slot.k_f16 = dk16.ptr;
        slot.v_f16 = dv16.ptr;
        slot.kv_cap = kCap;
        slot.is_swa = true;

        strata::kernels::inkling_attn_prep_and_store(dq.ptr, dk.ptr, dv.ptr, dr.ptr, dqc.ptr, drc.ptr, dring.ptr,
                                                     kRingCh, dkcw.ptr, dvcw.ptr, nullptr, nullptr, slot, dpos.ptr,
                                                     T, cfg, stream);
        strata::kernels::inkling_attn_forward(dq.ptr, dr.ptr, drb.ptr, dsinks.ptr, dgate.ptr, slot, dpos.ptr,
                                              dscratch.ptr, kSplitChunks, dout.ptr, T, cfg, stream);
        ck(cudaStreamSynchronize(stream), "sync swa batch4");
        assert_close(dout.to_host(), ref, 2e-4f, 2e-4f, "swa_wrap_batch4_pos1036_fp16");
    }
}

void test_full_attn_tau_and_q8(cudaStream_t stream) {
    strata::kernels::InklingAttnConfig cfg;
    constexpr int kRingCh = 6656;
    constexpr int64_t kCap = 8512;   // full attention > log_scale_floor=8192
    const int kv_dim = cfg.n_head_kv * cfg.head_dim;

    // Seed positions 0..8499 in BOTH FP16 and INT8 kv_q8 format.
    std::vector<uint16_t> k_f16((size_t) kCap * kv_dim, 0), v_f16((size_t) kCap * kv_dim, 0);
    std::vector<int8_t> k_q8((size_t) kCap * kv_dim, 0), v_q8((size_t) kCap * kv_dim, 0);
    std::vector<uint16_t> k_sc((size_t) kCap * cfg.n_head_kv * 2, 0), v_sc((size_t) kCap * cfg.n_head_kv * 2, 0);
    {
        const std::vector<float> fk = make_det((size_t) 8500 * kv_dim, 201, 1.4f);
        const std::vector<float> fv = make_det((size_t) 8500 * kv_dim, 202, 0.9f);
        for (int64_t p = 0; p < 8500; ++p) {
            for (int kvh = 0; kvh < cfg.n_head_kv; ++kvh) {
                const size_t row = (size_t) p * cfg.n_head_kv + kvh;
                for (int d = 0; d < cfg.head_dim; ++d) {
                    k_f16[row * cfg.head_dim + d] = f32_to_f16_bits(fk[row * cfg.head_dim + d]);
                    v_f16[row * cfg.head_dim + d] = f32_to_f16_bits(fv[row * cfg.head_dim + d]);
                }
                for (int g = 0; g < 2; ++g) {
                    float ak = 0.0f, av = 0.0f;
                    for (int i = 0; i < 64; ++i) {
                        ak = std::max(ak, std::fabs(fk[row * cfg.head_dim + g * 64 + i]));
                        av = std::max(av, std::fabs(fv[row * cfg.head_dim + g * 64 + i]));
                    }
                    const uint16_t hsk = f32_to_f16_bits(ak / 127.0f);
                    const uint16_t hsv = f32_to_f16_bits(av / 127.0f);
                    k_sc[row * 2 + g] = hsk;
                    v_sc[row * 2 + g] = hsv;
                    const float sfk = f16_bits_to_f32(hsk), sfv = f16_bits_to_f32(hsv);
                    for (int i = 0; i < 64; ++i) {
                        k_q8[row * cfg.head_dim + g * 64 + i] =
                            (int8_t) std::clamp((int) std::lrintf(fk[row * cfg.head_dim + g * 64 + i] / sfk), -127, 127);
                        v_q8[row * cfg.head_dim + g * 64 + i] =
                            (int8_t) std::clamp((int) std::lrintf(fv[row * cfg.head_dim + g * 64 + i] / sfv), -127, 127);
                    }
                }
            }
        }
    }

    const std::vector<float> q_clip_w = make_det((size_t) cfg.n_head * cfg.head_dim, 203, 1.3f);
    const std::vector<float> rel_clip_w = make_det((size_t) cfg.n_head * cfg.n_rel, 204, 1.1f);
    const std::vector<float> k_conv_w = make_det((size_t) kv_dim * 4, 205, 0.35f);
    const std::vector<float> v_conv_w = make_det((size_t) kv_dim * 4, 206, 0.35f);
    const std::vector<float> rel_bias = make_det((size_t) cfg.rel_extent * cfg.n_rel, 207, 0.45f);
    const std::vector<float> ring = make_det((size_t) 3 * kRingCh, 208, 0.8f);

    // 1. 1-token full-attention at pos=8500 (tau > 1.0, dynamic shortconv taps, dist >= 1024 sink fallback,
    //    both FP16 and INT8 kv_q8, and strong sink test on head 0).
    {
        std::vector<float> q = make_det((size_t) cfg.n_head * cfg.head_dim, 209, 2.8f);
        std::vector<float> k = make_det((size_t) kv_dim, 210, 2.8f);
        std::vector<float> v = make_det((size_t) kv_dim, 211, 1.8f);
        std::vector<float> r = make_det((size_t) cfg.n_head * cfg.n_rel, 212, 2.2f);
        const std::vector<float> k_dyn = make_det((size_t) cfg.n_head_kv * 4, 213, 0.4f);
        const std::vector<float> v_dyn = make_det((size_t) cfg.n_head_kv * 4, 214, 0.4f);
        std::vector<float> sinks = make_det((size_t) cfg.n_head, 215, 2.0f);
        sinks[0] = 20.0f;   // heavy sink absorption on head 0 across extent >= 1024 and < 1024
        const std::vector<int64_t> pos{8500};

        // FP16 test
        {
            std::vector<float> cq = q, ck_v = k, cv = v, cr = r, crg = ring;
            std::vector<uint16_t> ck16 = k_f16, cv16 = v_f16;
            cpu_prep_and_store(cq, ck_v, cv, cr, q_clip_w, rel_clip_w, crg, kRingCh, k_conv_w, v_conv_w, &k_dyn,
                               &v_dyn, pos, 1, cfg, false, kCap, &ck16, &cv16, nullptr, nullptr, nullptr, nullptr);
            const std::vector<float> ref = cpu_attn_oracle(cq, cr, rel_bias, sinks, nullptr, pos, 1, cfg, false,
                                                           kCap, &ck16, &cv16, nullptr, nullptr, nullptr, nullptr);

            DevBuf<float> dq(q), dk(k), dv(v), dr(r), dqc(q_clip_w), drc(rel_clip_w), dring(ring), dkcw(k_conv_w),
                dvcw(v_conv_w), dkd(k_dyn), dvd(v_dyn), drb(rel_bias), dsinks(sinks);
            DevBuf<uint16_t> dk16(k_f16), dv16(v_f16);
            DevBuf<int64_t> dpos(pos);
            constexpr int kSplitChunks = 16;   // 67 chunks strided across 16 split blocks
            DevBuf<float> dscratch((size_t) strata::kernels::inkling_attn_scratch_floats(kSplitChunks, 1, cfg));
            DevBuf<float> dout((size_t) cfg.n_head * cfg.head_dim);

            strata::kernels::InklingKvSlot slot{};
            slot.k_f16 = dk16.ptr;
            slot.v_f16 = dv16.ptr;
            slot.kv_cap = kCap;
            slot.is_swa = false;

            strata::kernels::inkling_attn_prep_and_store(dq.ptr, dk.ptr, dv.ptr, dr.ptr, dqc.ptr, drc.ptr, dring.ptr,
                                                         kRingCh, dkcw.ptr, dvcw.ptr, dkd.ptr, dvd.ptr, slot,
                                                         dpos.ptr, 1, cfg, stream);
            strata::kernels::inkling_attn_forward(dq.ptr, dr.ptr, drb.ptr, dsinks.ptr, nullptr, slot, dpos.ptr,
                                                  dscratch.ptr, kSplitChunks, dout.ptr, 1, cfg, stream);
            ck(cudaStreamSynchronize(stream), "sync full 1tok fp16");
            assert_close(dout.to_host(), ref, 2e-4f, 2e-4f, "full_tau_pos8500_fp16");
        }

        // INT8 kv_q8 test (pos=8500 + dynamic shortconv + split-K)
        {
            std::vector<float> cq = q, ck_v = k, cv = v, cr = r, crg = ring;
            std::vector<int8_t> ckq = k_q8, cvq = v_q8;
            std::vector<uint16_t> cks = k_sc, cvs = v_sc;
            cpu_prep_and_store(cq, ck_v, cv, cr, q_clip_w, rel_clip_w, crg, kRingCh, k_conv_w, v_conv_w, &k_dyn,
                               &v_dyn, pos, 1, cfg, false, kCap, nullptr, nullptr, &ckq, &cvq, &cks, &cvs);
            const std::vector<float> ref = cpu_attn_oracle(cq, cr, rel_bias, sinks, nullptr, pos, 1, cfg, false,
                                                           kCap, nullptr, nullptr, &ckq, &cvq, &cks, &cvs);

            DevBuf<float> dq(q), dk(k), dv(v), dr(r), dqc(q_clip_w), drc(rel_clip_w), dring(ring), dkcw(k_conv_w),
                dvcw(v_conv_w), dkd(k_dyn), dvd(v_dyn), drb(rel_bias), dsinks(sinks);
            DevBuf<int8_t> dkq(k_q8), dvq(v_q8);
            DevBuf<uint16_t> dks(k_sc), dvs(v_sc);
            DevBuf<int64_t> dpos(pos);
            constexpr int kSplitChunks = 16;
            DevBuf<float> dscratch((size_t) strata::kernels::inkling_attn_scratch_floats(kSplitChunks, 1, cfg));
            DevBuf<float> dout((size_t) cfg.n_head * cfg.head_dim);

            strata::kernels::InklingKvSlot slot{};
            slot.k_q = dkq.ptr;
            slot.v_q = dvq.ptr;
            slot.k_scale = dks.ptr;
            slot.v_scale = dvs.ptr;
            slot.kv_cap = kCap;
            slot.is_swa = false;

            strata::kernels::inkling_attn_prep_and_store(dq.ptr, dk.ptr, dv.ptr, dr.ptr, dqc.ptr, drc.ptr, dring.ptr,
                                                         kRingCh, dkcw.ptr, dvcw.ptr, dkd.ptr, dvd.ptr, slot,
                                                         dpos.ptr, 1, cfg, stream);
            strata::kernels::inkling_attn_forward(dq.ptr, dr.ptr, drb.ptr, dsinks.ptr, nullptr, slot, dpos.ptr,
                                                  dscratch.ptr, kSplitChunks, dout.ptr, 1, cfg, stream);
            ck(cudaStreamSynchronize(stream), "sync full 1tok q8");
            assert_close(dout.to_host(), ref, 2e-4f, 2e-4f, "full_tau_pos8500_kv_q8");
        }
    }

    // 2. Small batch full-attention (n_tok = 6 <= 8) at pos=8201..8206 with kv_q8 and attn_gate.
    {
        constexpr int T = 6;
        std::vector<float> q = make_det((size_t) T * cfg.n_head * cfg.head_dim, 220, 2.2f);
        std::vector<float> k = make_det((size_t) T * kv_dim, 221, 2.2f);
        std::vector<float> v = make_det((size_t) T * kv_dim, 222, 1.8f);
        std::vector<float> r = make_det((size_t) T * cfg.n_head * cfg.n_rel, 223, 2.0f);
        const std::vector<float> k_dyn = make_det((size_t) T * cfg.n_head_kv * 4, 224, 0.35f);
        const std::vector<float> v_dyn = make_det((size_t) T * cfg.n_head_kv * 4, 225, 0.35f);
        const std::vector<float> sinks = make_det((size_t) T * cfg.n_head, 226, 1.5f);
        const std::vector<float> gate = make_det((size_t) T * cfg.n_head * cfg.head_dim, 227, 1.5f);
        const std::vector<int64_t> pos{8201, 8202, 8203, 8204, 8205, 8206};

        std::vector<float> cq = q, ck_v = k, cv = v, cr = r, crg = ring;
        std::vector<int8_t> ckq = k_q8, cvq = v_q8;
        std::vector<uint16_t> cks = k_sc, cvs = v_sc;
        cpu_prep_and_store(cq, ck_v, cv, cr, q_clip_w, rel_clip_w, crg, kRingCh, k_conv_w, v_conv_w, &k_dyn,
                           &v_dyn, pos, T, cfg, false, kCap, nullptr, nullptr, &ckq, &cvq, &cks, &cvs);
        const std::vector<float> ref = cpu_attn_oracle(cq, cr, rel_bias, sinks, &gate, pos, T, cfg, false,
                                                       kCap, nullptr, nullptr, &ckq, &cvq, &cks, &cvs);

        DevBuf<float> dq(q), dk(k), dv(v), dr(r), dqc(q_clip_w), drc(rel_clip_w), dring(ring), dkcw(k_conv_w),
            dvcw(v_conv_w), dkd(k_dyn), dvd(v_dyn), drb(rel_bias), dsinks(sinks), dgate(gate);
        DevBuf<int8_t> dkq(k_q8), dvq(v_q8);
        DevBuf<uint16_t> dks(k_sc), dvs(v_sc);
        DevBuf<int64_t> dpos(pos);
        constexpr int kSplitChunks = 16;
        DevBuf<float> dscratch((size_t) strata::kernels::inkling_attn_scratch_floats(kSplitChunks, T, cfg));
        DevBuf<float> dout((size_t) T * cfg.n_head * cfg.head_dim);

        strata::kernels::InklingKvSlot slot{};
        slot.k_q = dkq.ptr;
        slot.v_q = dvq.ptr;
        slot.k_scale = dks.ptr;
        slot.v_scale = dvs.ptr;
        slot.kv_cap = kCap;
        slot.is_swa = false;

        strata::kernels::inkling_attn_prep_and_store(dq.ptr, dk.ptr, dv.ptr, dr.ptr, dqc.ptr, drc.ptr, dring.ptr,
                                                     kRingCh, dkcw.ptr, dvcw.ptr, dkd.ptr, dvd.ptr, slot,
                                                     dpos.ptr, T, cfg, stream);
        strata::kernels::inkling_attn_forward(dq.ptr, dr.ptr, drb.ptr, dsinks.ptr, dgate.ptr, slot, dpos.ptr,
                                              dscratch.ptr, kSplitChunks, dout.ptr, T, cfg, stream);
        ck(cudaStreamSynchronize(stream), "sync full batch6 q8");
        assert_close(dout.to_host(), ref, 2e-4f, 2e-4f, "full_tau_batch6_pos8201_kv_q8");
    }
}

}  // namespace

int main() {
    int count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&count);
    if (probe != cudaSuccess || count == 0) {
        std::printf("inkling_attn_parity: skipped (no CUDA device available)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("inkling_attn_parity: running on GPU 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "cudaStreamCreate");
    try {
        test_slot_schedule();
        test_swa_wrap_fp16(stream);
        test_full_attn_tau_and_q8(stream);
        ck(cudaStreamDestroy(stream), "cudaStreamDestroy");
        std::printf("inkling_attn_parity: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        (void) cudaStreamDestroy(stream);
        std::fprintf(stderr, "inkling_attn_parity: FAIL: %s\n", e.what());
        return 1;
    }
}
