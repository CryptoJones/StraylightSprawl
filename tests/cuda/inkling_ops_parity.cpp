// tests/cuda/inkling_ops_parity.cpp - CUDA parity tests for Inkling 2 Mini dense/loop/conv/router ops.
//
// Validates every op in include/strata/kernels/inkling_ops.hpp on synthetic inputs against a straight
// C++ FP64/FP32 CPU oracle:
//   - l2_clip_scaled (Q threshold 22.627417 with scale, K without scale, R threshold 8.0 with scale)
//   - tau_scale (position log-scale on full-attention layers)
//   - depth_mix (pointer + contiguous forms, block_size=6 states, 1/3/4-query forms)
//   - loop_control (rank-64 loop_ctrl_{down,gain,forget} with n_embd=2304)
//   - shortconv (4-tap over (3, 6656) ring, static 1/sqrt(5) and dynamic per-head 1/3 scaling)
//   - inkling_router_top8 + inkling_router_top8_gemv (F32 [2304,128], sigmoid, +exp_probs_b, tie-break, eps=1e-20, scale=8.0)
//   - inkling_situ / inkling_situ_gate_up (beta=4.0, linear_beta=25.0, n_ff=1152) and logit_softcap (30.0)
//   - inkling_gemv_f32 (2304, 1152, 64, and non-multiple-of-4/256 odd widths)
//
// Exit 77 if no CUDA device is available.
#include "strata/kernels/inkling_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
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
    uint64_t s = seed * 0x9e3779b97f4a7c15ull + 1ull;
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

void assert_close(const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol,
                  const char* label) {
    if (got.size() != ref.size()) {
        throw std::runtime_error(std::string(label) + ": size mismatch");
    }
    double max_abs = 0.0, max_rel = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            throw std::runtime_error(std::string(label) + ": non-finite value at index " + std::to_string(i));
        }
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        const double denom = std::max(1.0, std::fabs((double) ref[i]));
        if (d > max_abs) {
            max_abs = d;
            max_rel = d / denom;
            worst_i = i;
        }
        if (d > (double) atol + (double) rtol * std::fabs((double) ref[i])) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "%s: mismatch at %zu: got %.7g ref %.7g (diff %.3e)", label, i,
                          got[i], ref[i], d);
            throw std::runtime_error(msg);
        }
    }
    std::printf("  ok %-28s max_abs=%.3e max_rel=%.3e (idx=%zu)\n", label, max_abs, max_rel, worst_i);
}

void test_l2_clip_and_tau(cudaStream_t stream) {
    // 1. Q (n_heads=24, head_dim=128, thr=22.627417) with scaled clip; ensure both clipped & unclipped heads.
    {
        constexpr int T = 3, H = 24, D = 128;
        constexpr float kQClip = 22.627417f;
        std::vector<float> x = make_det((size_t) T * H * D, 11, 2.5f);
        // Make token 0 head 0 small (unclipped) and token 1 head 3 huge (clipped).
        for (int c = 0; c < D; ++c) {
            x[(size_t) c] *= 0.05f;
            x[((size_t) 1 * H + 3) * D + (size_t) c] *= 5.0f;
        }
        std::vector<float> scale = make_det((size_t) H * D, 12, 1.5f);
        std::vector<float> ref = x;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                double sq = 0.0;
                for (int c = 0; c < D; ++c) {
                    const float y = ref[((size_t) t * H + h) * D + c] * scale[(size_t) h * D + c];
                    ref[((size_t) t * H + h) * D + c] = y;
                    sq += (double) y * (double) y;
                }
                const double norm = std::sqrt(sq);
                if (norm > kQClip) {
                    const float f = (float) ((double) kQClip / norm);
                    for (int c = 0; c < D; ++c) ref[((size_t) t * H + h) * D + c] *= f;
                }
            }
        }
        DevBuf<float> dx(x), dscale(scale);
        strata::kernels::inkling_l2_clip_scaled(dx.ptr, dscale.ptr, T, H, D, kQClip, stream);
        ck(cudaStreamSynchronize(stream), "sync Q clip");
        assert_close(dx.to_host(), ref, 1e-5f, 1e-5f, "l2_clip_scaled_Q");
    }

    // 2. K (n_heads=8, head_dim=128, scale=nullptr, thr=22.627417) and R (n_heads=24, head_dim=16, thr=8.0) + tau.
    {
        constexpr int T = 4, Hk = 8, Dk = 128, Hr = 24, Dr = 16;
        constexpr float kQClip = 22.627417f, kRClip = 8.0f;
        std::vector<float> k = make_det((size_t) T * Hk * Dk, 13, 4.0f);
        std::vector<float> r = make_det((size_t) T * Hr * Dr, 14, 3.0f);
        std::vector<float> rscale = make_det((size_t) Hr * Dr, 15, 1.2f);
        std::vector<int64_t> pos{0, 8191, 8192, 65536};

        std::vector<float> ref_k = k, ref_r = r;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hk; ++h) {
                double sq = 0.0;
                for (int c = 0; c < Dk; ++c) sq += (double) ref_k[((size_t) t * Hk + h) * Dk + c] * ref_k[((size_t) t * Hk + h) * Dk + c];
                const double norm = std::sqrt(sq);
                if (norm > kQClip) {
                    const float f = (float) ((double) kQClip / norm);
                    for (int c = 0; c < Dk; ++c) ref_k[((size_t) t * Hk + h) * Dk + c] *= f;
                }
            }
            const double ratio = (double) (pos[(size_t) t] + 1) / 8192.0;
            const float tau = 1.0f + 0.1f * (float) std::log(std::max(1.0, ratio));
            for (int h = 0; h < Hr; ++h) {
                double sq = 0.0;
                for (int c = 0; c < Dr; ++c) {
                    const float y = ref_r[((size_t) t * Hr + h) * Dr + c] * rscale[(size_t) h * Dr + c];
                    ref_r[((size_t) t * Hr + h) * Dr + c] = y;
                    sq += (double) y * (double) y;
                }
                const double norm = std::sqrt(sq);
                const float f = norm > kRClip ? (float) ((double) kRClip / norm) : 1.0f;
                for (int c = 0; c < Dr; ++c) ref_r[((size_t) t * Hr + h) * Dr + c] *= f * tau;
            }
        }
        DevBuf<float> dk(k), dr(r), drscale(rscale);
        DevBuf<int64_t> dpos(pos);
        strata::kernels::inkling_l2_clip_scaled(dk.ptr, nullptr, T, Hk, Dk, kQClip, stream);
        strata::kernels::inkling_l2_clip_scaled(dr.ptr, drscale.ptr, T, Hr, Dr, kRClip, stream);
        strata::kernels::inkling_tau_scale(nullptr, dr.ptr, dpos.ptr, T, 0, Hr * Dr, 8192, 0.1f, stream);
        ck(cudaStreamSynchronize(stream), "sync K/R/tau");
        assert_close(dk.to_host(), ref_k, 1e-5f, 1e-5f, "l2_clip_scaled_K");
        assert_close(dr.to_host(), ref_r, 1e-5f, 1e-5f, "l2_clip_R_and_tau");
    }
}

void test_depth_mix(cudaStream_t stream) {
    // Full-attention 3-query form over block_size=6 residual stack (4 block boundaries + cur = 5 states) at n_embd=2304,
    // plus 4-query loop_msg_query at n_embd=1152 (no 256-wide assumption).
    auto run_case = [&](int S, int Q, int T, int E, bool use_ptrs, const char* name) {
        constexpr float kEps = 1e-6f;
        std::vector<float> states = make_det((size_t) S * T * E, (uint32_t) (20 + S + Q), 2.0f);
        std::vector<float> query = make_det((size_t) Q * E, (uint32_t) (30 + Q), 1.0f);
        std::vector<float> ref((size_t) Q * T * E, 0.0f);

        for (int t = 0; t < T; ++t) {
            std::vector<std::vector<double>> norm_s((size_t) S, std::vector<double>((size_t) E));
            for (int s = 0; s < S; ++s) {
                double sq = 0.0;
                for (int c = 0; c < E; ++c) {
                    const double v = states[((size_t) s * T + t) * E + c];
                    sq += v * v;
                }
                const double inv = 1.0 / std::sqrt(sq / (double) E + (double) kEps);
                for (int c = 0; c < E; ++c) norm_s[(size_t) s][(size_t) c] = states[((size_t) s * T + t) * E + c] * inv;
            }
            const double scale = 1.0 / std::sqrt((double) E);
            for (int q = 0; q < Q; ++q) {
                std::vector<double> logits((size_t) S);
                double max_l = -1e300;
                for (int s = 0; s < S; ++s) {
                    double dot = 0.0;
                    for (int c = 0; c < E; ++c) dot += norm_s[(size_t) s][(size_t) c] * query[(size_t) q * E + c];
                    logits[(size_t) s] = dot * scale;
                    max_l = std::max(max_l, logits[(size_t) s]);
                }
                double wsum = 0.0;
                std::vector<double> w((size_t) S);
                for (int s = 0; s < S; ++s) {
                    w[(size_t) s] = std::exp(logits[(size_t) s] - max_l);
                    wsum += w[(size_t) s];
                }
                for (int c = 0; c < E; ++c) {
                    double acc = 0.0;
                    for (int s = 0; s < S; ++s) acc += (w[(size_t) s] / wsum) * norm_s[(size_t) s][(size_t) c];
                    ref[((size_t) q * T + t) * E + c] = (float) acc;
                }
            }
        }

        DevBuf<float> dquery(query), dout((size_t) Q * T * E);
        if (use_ptrs) {
            std::vector<std::unique_ptr<DevBuf<float>>> bufs;
            std::vector<const float*> ptrs;
            for (int s = 0; s < S; ++s) {
                std::vector<float> slice(states.begin() + (ptrdiff_t) ((size_t) s * T * E),
                                         states.begin() + (ptrdiff_t) ((size_t) (s + 1) * T * E));
                bufs.push_back(std::make_unique<DevBuf<float>>(slice));
                ptrs.push_back(bufs.back()->ptr);
            }
            DevBuf<const float*> dptrs(ptrs);
            strata::kernels::inkling_depth_mix(dptrs.ptr, dquery.ptr, dout.ptr, S, Q, T, E, 0, kEps, stream);
        } else {
            DevBuf<float> dstates(states);
            strata::kernels::inkling_depth_mix_contiguous(dstates.ptr, dquery.ptr, dout.ptr, S, Q, T, E, 0, kEps, stream);
        }
        ck(cudaStreamSynchronize(stream), name);
        assert_close(dout.to_host(), ref, 1e-5f, 1e-5f, name);
    };

    run_case(5, 3, 3, 2304, true, "depth_mix_ptrs_3q_2304");
    run_case(4, 1, 2, 2304, false, "depth_mix_contig_1q_2304");
    run_case(3, 4, 2, 1152, false, "depth_mix_contig_4q_1152");
}

void test_loop_control(cudaStream_t stream) {
    constexpr int T = 3, E = 2304, R = 64;
    constexpr float kEps = 1e-6f;
    std::vector<float> inp = make_det((size_t) T * E, 40, 1.5f);
    std::vector<float> msg = make_det((size_t) T * E, 41, 1.5f);
    std::vector<float> w_down = make_det((size_t) R * (2 * E), 42, 0.03f);
    std::vector<float> w_gain = make_det((size_t) E * R, 43, 0.1f);
    std::vector<float> w_fgt = make_det((size_t) E * R, 44, 0.1f);
    std::vector<float> ref((size_t) T * E);

    for (int t = 0; t < T; ++t) {
        double sq_i = 0.0, sq_m = 0.0;
        for (int c = 0; c < E; ++c) {
            sq_i += (double) inp[(size_t) t * E + c] * inp[(size_t) t * E + c];
            sq_m += (double) msg[(size_t) t * E + c] * msg[(size_t) t * E + c];
        }
        const double inv_i = 1.0 / std::sqrt(sq_i / E + kEps);
        const double inv_m = 1.0 / std::sqrt(sq_m / E + kEps);
        std::vector<double> g((size_t) R, 0.0);
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int c = 0; c < E; ++c) {
                acc += (double) w_down[(size_t) r * (2 * E) + c] * (inp[(size_t) t * E + c] * inv_i);
                acc += (double) w_down[(size_t) r * (2 * E) + E + c] * (msg[(size_t) t * E + c] * inv_m);
            }
            g[(size_t) r] = acc;
        }
        for (int c = 0; c < E; ++c) {
            double ga = 0.0, fa = 0.0;
            for (int r = 0; r < R; ++r) {
                ga += (double) w_gain[(size_t) c * R + r] * g[(size_t) r];
                fa += (double) w_fgt[(size_t) c * R + r] * g[(size_t) r];
            }
            ref[(size_t) t * E + c] =
                (float) ((1.0 - std::tanh(fa)) * inp[(size_t) t * E + c] + std::tanh(ga) * msg[(size_t) t * E + c]);
        }
    }

    DevBuf<float> dinp(inp), dmsg(msg), ddown(w_down), dgain(w_gain), dfgt(w_fgt), dout((size_t) T * E),
        dg((size_t) T * R);
    strata::kernels::inkling_loop_control(dinp.ptr, dmsg.ptr, ddown.ptr, dgain.ptr, dfgt.ptr, dout.ptr, dg.ptr, T, E,
                                          R, kEps, stream);
    ck(cudaStreamSynchronize(stream), "sync loop_control");
    assert_close(dout.to_host(), ref, 2e-5f, 1e-5f, "loop_control_r64_2304");
}

void test_shortconv(cudaStream_t stream) {
    constexpr int kRingC = 6656;

    // 1. Static 4-tap conv on attn_post_conv slice (offset=2048, C=2304), 3 tokens in one call vs oracle + state update.
    {
        constexpr int T = 3, C = 2304, kOff = 2048;
        std::vector<float> ring = make_det((size_t) 3 * kRingC, 50, 1.2f);
        std::vector<float> x = make_det((size_t) T * C, 51, 1.2f);
        std::vector<float> w = make_det((size_t) C * 4, 52, 0.5f);

        std::vector<float> ref_ring = ring;
        std::vector<float> ref_out((size_t) T * C);
        const float scale = 1.0f / std::sqrt(5.0f);
        for (int c = 0; c < C; ++c) {
            float h0 = ref_ring[(size_t) 0 * kRingC + kOff + c];
            float h1 = ref_ring[(size_t) 1 * kRingC + kOff + c];
            float h2 = ref_ring[(size_t) 2 * kRingC + kOff + c];
            for (int t = 0; t < T; ++t) {
                const float cur = x[(size_t) t * C + c];
                const double sum = (double) h0 * w[(size_t) c * 4 + 0] + (double) h1 * w[(size_t) c * 4 + 1] +
                                   (double) h2 * w[(size_t) c * 4 + 2] + (double) cur * w[(size_t) c * 4 + 3];
                ref_out[(size_t) t * C + c] = (float) (((double) cur + sum) * (double) scale);
                h0 = h1;
                h1 = h2;
                h2 = cur;
            }
            ref_ring[(size_t) 0 * kRingC + kOff + c] = h0;
            ref_ring[(size_t) 1 * kRingC + kOff + c] = h1;
            ref_ring[(size_t) 2 * kRingC + kOff + c] = h2;
        }

        DevBuf<float> dring(ring), dx(x), dw(w), dout((size_t) T * C);
        strata::kernels::inkling_shortconv(dring.ptr, dx.ptr, dw.ptr, nullptr, dout.ptr, T, C, kRingC, kOff, 128,
                                           stream);
        ck(cudaStreamSynchronize(stream), "sync shortconv static");
        assert_close(dout.to_host(), ref_out, 1e-6f, 1e-6f, "shortconv_static_2304");
        assert_close(dring.to_host(), ref_ring, 0.0f, 0.0f, "shortconv_static_ring");
    }

    // 2. Dynamic per-head 4-tap conv on K slice (offset=0, C=1024, head_dim=128 -> 8 heads), 1/3 scaling,
    //    verifying both multi-token output and equivalence to 1-token-at-a-time stepping.
    {
        constexpr int T = 4, C = 1024, H = 8, D = 128, kOff = 0;
        std::vector<float> ring = make_det((size_t) 3 * kRingC, 53, 1.0f);
        std::vector<float> x = make_det((size_t) T * C, 54, 1.0f);
        std::vector<float> w = make_det((size_t) C * 4, 55, 0.4f);
        std::vector<float> dyn = make_det((size_t) T * H * 4, 56, 0.4f);

        std::vector<float> ref_ring = ring;
        std::vector<float> ref_out((size_t) T * C);
        const float scale = 1.0f / std::sqrt(9.0f);   // 1/3
        for (int c = 0; c < C; ++c) {
            const int h = c / D;
            float h0 = ref_ring[(size_t) 0 * kRingC + kOff + c];
            float h1 = ref_ring[(size_t) 1 * kRingC + kOff + c];
            float h2 = ref_ring[(size_t) 2 * kRingC + kOff + c];
            for (int t = 0; t < T; ++t) {
                const float cur = x[(size_t) t * C + c];
                const float* dt = dyn.data() + ((size_t) t * H + h) * 4;
                const double stat = (double) h0 * w[(size_t) c * 4 + 0] + (double) h1 * w[(size_t) c * 4 + 1] +
                                    (double) h2 * w[(size_t) c * 4 + 2] + (double) cur * w[(size_t) c * 4 + 3];
                const double dyns = (double) dt[0] * cur + (double) dt[1] * h2 + (double) dt[2] * h1 +
                                    (double) dt[3] * h0;
                ref_out[(size_t) t * C + c] = (float) (((double) cur + stat + dyns) * (double) scale);
                h0 = h1;
                h1 = h2;
                h2 = cur;
            }
            ref_ring[(size_t) 0 * kRingC + kOff + c] = h0;
            ref_ring[(size_t) 1 * kRingC + kOff + c] = h1;
            ref_ring[(size_t) 2 * kRingC + kOff + c] = h2;
        }

        DevBuf<float> dring(ring), dx(x), dw(w), ddyn(dyn), dout((size_t) T * C);
        strata::kernels::inkling_shortconv(dring.ptr, dx.ptr, dw.ptr, ddyn.ptr, dout.ptr, T, C, kRingC, kOff, D,
                                           stream);
        ck(cudaStreamSynchronize(stream), "sync shortconv dynamic");
        assert_close(dout.to_host(), ref_out, 1e-6f, 1e-6f, "shortconv_dynamic_1024");
        assert_close(dring.to_host(), ref_ring, 0.0f, 0.0f, "shortconv_dynamic_ring");
    }
}

void test_router_and_gemv(cudaStream_t stream) {
    // 1. General F32 GEMV on non-256-wide inputs (64, 1152, 131) + 2304.
    for (const auto& [T, K_in, N_out, label] :
         std::vector<std::tuple<int, int, int, const char*>>{
             {4, 64, 2304, "gemv_f32_64x2304"},
             {3, 1152, 2304, "gemv_f32_1152x2304"},
             {4, 131, 77, "gemv_f32_odd_131x77"},
         }) {
        std::vector<float> w = make_det((size_t) N_out * K_in, 60 + (uint32_t) K_in, 0.25f);
        std::vector<float> x = make_det((size_t) T * K_in, 61 + (uint32_t) N_out, 1.0f);
        std::vector<float> b = make_det((size_t) N_out, 62, 0.5f);
        std::vector<float> ref((size_t) T * N_out);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N_out; ++r) {
                double acc = b[(size_t) r];
                for (int c = 0; c < K_in; ++c) acc += (double) w[(size_t) r * K_in + c] * x[(size_t) t * K_in + c];
                ref[(size_t) t * N_out + r] = (float) acc;
            }
        }
        DevBuf<float> dw(w), dx(x), db(b), dout((size_t) T * N_out);
        strata::kernels::inkling_gemv_f32(dw.ptr, dx.ptr, db.ptr, dout.ptr, T, K_in, N_out, stream);
        ck(cudaStreamSynchronize(stream), label);
        assert_close(dout.to_host(), ref, 2e-5f, 1e-5f, label);
    }

    // 2. inkling_router_top8_gemv (F32 [2304, 128] + exp_probs_b, eps=1e-20, scale=8.0) + tie-breaking check.
    {
        constexpr int T = 3, E = 2304, NE = 128, K = 8;
        constexpr float kEps = 1e-20f, kScale = 8.0f;
        std::vector<float> rw = make_det((size_t) NE * E, 70, 0.1f);
        std::vector<float> hid = make_det((size_t) T * E, 71, 0.5f);
        std::vector<float> bias = make_det((size_t) NE, 72, 0.35f);

        std::vector<int32_t> ref_ids((size_t) T * K);
        std::vector<float> ref_w((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<float> probs((size_t) NE), sel((size_t) NE);
            for (int e = 0; e < NE; ++e) {
                double dot = 0.0;
                for (int c = 0; c < E; ++c) dot += (double) rw[(size_t) e * E + c] * hid[(size_t) t * E + c];
                const float p = 1.0f / (1.0f + std::exp(-(float) dot));
                probs[(size_t) e] = p;
                sel[(size_t) e] = p + bias[(size_t) e];
            }
            std::vector<int> ord((size_t) NE);
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) {
                if (sel[(size_t) a] != sel[(size_t) b]) return sel[(size_t) a] > sel[(size_t) b];
                return a < b;
            });
            double psum = 0.0;
            for (int r = 0; r < K; ++r) psum += (double) probs[(size_t) ord[(size_t) r]];
            const double denom = psum + (double) kEps;
            for (int r = 0; r < K; ++r) {
                ref_ids[(size_t) t * K + r] = ord[(size_t) r];
                ref_w[(size_t) t * K + r] = (float) ((double) probs[(size_t) ord[(size_t) r]] / denom * kScale);
            }
        }

        DevBuf<float> drw(rw), dhid(hid), dbias(bias), dlogits((size_t) T * NE), dw((size_t) T * K);
        DevBuf<int32_t> dids((size_t) T * K);
        strata::kernels::inkling_router_top8_gemv(drw.ptr, dbias.ptr, dhid.ptr, dids.ptr, dw.ptr, dlogits.ptr, T, E,
                                                  NE, K, kEps, kScale, stream);
        ck(cudaStreamSynchronize(stream), "sync router_top8_gemv");
        const std::vector<int32_t> got_ids = dids.to_host();
        if (got_ids != ref_ids) throw std::runtime_error("router_top8_gemv: selected expert IDs mismatch");
        assert_close(dw.to_host(), ref_w, 1e-5f, 1e-5f, "router_top8_gemv_2304x128");
    }

    // 3. Explicit tie-breaking + near-zero sigmoid sum (`eps = 1e-20`) check on inkling_router_top8.
    {
        constexpr int NE = 128, K = 8;
        std::vector<float> logits((size_t) NE, -100.0f);
        logits[5] = 0.0f;
        logits[12] = 0.0f;
        logits[37] = 0.0f;
        logits[99] = 1.0f;
        std::vector<float> bias((size_t) NE, 0.0f);
        bias[20] = 0.5f;   // pushes expert 20 (~sigmoid(-100)+0.5 = 0.5) to tie logits[5/12/37]=0.5 while its weight stays ~0!
        DevBuf<float> dl(logits), db(bias), dw(K);
        DevBuf<int32_t> dids(K);
        strata::kernels::inkling_router_top8(dl.ptr, db.ptr, dids.ptr, dw.ptr, 1, NE, K, 1e-20f, 8.0f, stream);
        ck(cudaStreamSynchronize(stream), "sync router ties");
        const auto ids = dids.to_host();
        const auto w = dw.to_host();
        // Top-1 must be expert 99 (sel ~0.731), followed by tie among {5, 12, 20, 37} in index order: 5, 12, 20, 37.
        if (ids[0] != 99 || ids[1] != 5 || ids[2] != 12 || ids[3] != 20 || ids[4] != 37) {
            throw std::runtime_error("router_top8 tie-breaking order failed");
        }
        // Expert 20 won selection only via bias (`probs[20] == 0`), so its returned weight must be 0.
        if (w[3] != 0.0f) throw std::runtime_error("router_top8 leaked exp_probs_b into weight");
        std::printf("  ok %-28s tie-break + unbiased weight verified\n", "router_top8_ties_bias");
    }
}

void test_situ_and_softcap(cudaStream_t stream) {
    // 1. SITU on n_ff = 1152 (both split and concatenated gate_up), covering wide inputs [-100, +100].
    {
        constexpr int R = 6, N_FF = 1152;
        constexpr float kBeta = 4.0f, kLinearBeta = 25.0f;
        std::vector<float> gate = make_det((size_t) R * N_FF, 80, 12.0f);
        std::vector<float> up = make_det((size_t) R * N_FF, 81, 35.0f);
        gate[0] = -100.0f;
        gate[1] = 100.0f;
        up[0] = -200.0f;
        up[1] = 200.0f;

        std::vector<float> gate_up((size_t) R * 2 * N_FF);
        std::vector<float> ref((size_t) R * N_FF);
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < N_FF; ++c) {
                const float g = gate[(size_t) r * N_FF + c];
                const float u = up[(size_t) r * N_FF + c];
                gate_up[(size_t) r * 2 * N_FF + c] = g;
                gate_up[(size_t) r * 2 * N_FF + N_FF + c] = u;
                const double sig = 1.0 / (1.0 + std::exp(-(double) g));
                const double ga = (double) kBeta * std::tanh((double) g / kBeta) * sig;
                const double ua = (double) kLinearBeta * std::tanh((double) u / kLinearBeta);
                ref[(size_t) r * N_FF + c] = (float) (ga * ua);
            }
        }
        DevBuf<float> dg(gate), du(up), dgu(gate_up), out1((size_t) R * N_FF), out2((size_t) R * N_FF);
        strata::kernels::inkling_situ(dg.ptr, du.ptr, out1.ptr, (int64_t) R * N_FF, kBeta, kLinearBeta, stream);
        strata::kernels::inkling_situ_gate_up(dgu.ptr, out2.ptr, R, N_FF, kBeta, kLinearBeta, stream);
        ck(cudaStreamSynchronize(stream), "sync situ");
        assert_close(out1.to_host(), ref, 1e-5f, 1e-5f, "inkling_situ_split_1152");
        assert_close(out2.to_host(), ref, 1e-5f, 1e-5f, "inkling_situ_gate_up_1152");
    }

    // 2. Final logit softcap 30.0 over padded Inkling vocab size (201024).
    {
        constexpr int64_t kVocab = 201024;
        std::vector<float> logits = make_det((size_t) kVocab, 90, 80.0f);
        std::vector<float> ref((size_t) kVocab);
        for (int64_t i = 0; i < kVocab; ++i) ref[(size_t) i] = (float) (30.0 * std::tanh((double) logits[(size_t) i] / 30.0));
        DevBuf<float> dlog(logits);
        strata::kernels::inkling_logit_softcap(dlog.ptr, kVocab, 30.0f, stream);
        ck(cudaStreamSynchronize(stream), "sync softcap");
        assert_close(dlog.to_host(), ref, 1e-5f, 1e-5f, "logit_softcap_30");
    }
}

}  // namespace

int main() {
    int count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&count);
    if (probe != cudaSuccess || count == 0) {
        std::printf("inkling_ops_parity: skipped (no CUDA device available)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("inkling_ops_parity: running on GPU 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "cudaStreamCreate");
    try {
        test_l2_clip_and_tau(stream);
        test_depth_mix(stream);
        test_loop_control(stream);
        test_shortconv(stream);
        test_router_and_gemv(stream);
        test_situ_and_softcap(stream);
        ck(cudaStreamDestroy(stream), "cudaStreamDestroy");
        std::printf("inkling_ops_parity: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        (void) cudaStreamDestroy(stream);
        std::fprintf(stderr, "inkling_ops_parity: FAIL: %s\n", e.what());
        return 1;
    }
}
