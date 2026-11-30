// src/core/inkling_session.cpp - Single-GPU (CUDA0) Inkling 2 Mini decode/session driver.
#include "strata/core/inkling_session.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/inkling_ops.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {
namespace {

constexpr uint32_t kTypeF32 = 0;
constexpr uint32_t kTypeQ8_0 = 8;
constexpr uint32_t kTypeBF16 = 30;
constexpr uint32_t kTypeNVFP4 = 40;

// Low-bit expert quantization types supported by HIP helper
constexpr uint32_t kTypeIQ1_S = 19;
constexpr uint32_t kTypeIQ2_XXS = 16;
constexpr uint32_t kTypeIQ2_XS = 17;
constexpr uint32_t kTypeIQ2_S = 22;
constexpr uint32_t kTypeQ2_0 = 42;
constexpr uint32_t kTypeMXFP4 = 39;
constexpr uint32_t kTypeIQ3_XXS = 18;
constexpr uint32_t kTypeIQ3_S = 21;
constexpr uint32_t kTypeIQ4_NL = 20;
constexpr uint32_t kTypeQ3_K = 11;

bool is_helper_supported_type(uint32_t type) {
    return type == kTypeNVFP4 || type == kTypeQ8_0 ||
           type == kTypeIQ1_S || type == kTypeIQ2_XXS || type == kTypeIQ2_XS ||
           type == kTypeIQ2_S || type == kTypeQ2_0 || type == kTypeMXFP4 ||
           type == kTypeIQ3_XXS || type == kTypeIQ3_S || type == kTypeIQ4_NL ||
           type == kTypeQ3_K;
}

float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7Fu) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = (exp == 0) ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;   // matches ggml kvalues_fp4 (doubled values)
}

void dequantize_nvfp4(const uint8_t* block, float* out) {
    static constexpr int8_t kFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const uint8_t* d_bytes = block;
    const uint8_t* qs = block + 4;
    for (int s = 0; s < 4; ++s) {
        const float d = ue4m3_to_fp32(d_bytes[s]);
        float* yb = out + s * 16;
        const uint8_t* sq = qs + s * 8;
        for (int j = 0; j < 8; ++j) {
            yb[j] = (float) kFp4[sq[j] & 0x0Fu] * d;
            yb[j + 8] = (float) kFp4[sq[j] >> 4] * d;
        }
    }
}

bool dequantize_row_host(const uint8_t* row_bytes, uint32_t type, int64_t cols, float* out, std::string& err) {
    if (type == kTypeF32) {
        std::memcpy(out, row_bytes, (size_t) cols * sizeof(float));
        return true;
    }
    if (type == kTypeBF16) {
        for (int64_t c = 0; c < cols; ++c) out[c] = strata::bf16_to_fp32(strata::read_u16(row_bytes + c * 2));
        return true;
    }
    if (type == 1) {   // F16
        for (int64_t c = 0; c < cols; ++c) out[c] = strata::fp16_to_fp32(strata::read_u16(row_bytes + c * 2));
        return true;
    }
    if (type == kTypeQ8_0) {
        if ((cols % 32) != 0) {
            err = "inkling_session: Q8_0 row length must be divisible by 32";
            return false;
        }
        for (int64_t c = 0; c < cols; c += 32) strata::dequantize_q8_0(row_bytes + (c / 32) * 34, out + c);
        return true;
    }
    if (type == kTypeNVFP4) {
        if ((cols % 64) != 0) {
            err = "inkling_session: NVFP4 row length must be divisible by 64";
            return false;
        }
        for (int64_t c = 0; c < cols; c += 64) dequantize_nvfp4(row_bytes + (c / 64) * 36, out + c);
        return true;
    }
    if (type == 2) {   // Q4_0
        if ((cols % 32) != 0) {
            err = "inkling_session: Q4_0 row length must be divisible by 32";
            return false;
        }
        for (int64_t c = 0; c < cols; c += 32) strata::dequantize_q4_0(row_bytes + (c / 32) * 18, out + c);
        return true;
    }
    if (type == 12) {   // Q4_K
        if ((cols % 256) != 0) {
            err = "inkling_session: Q4_K row length must be divisible by 256";
            return false;
        }
        for (int64_t c = 0; c < cols; c += 256) strata::dequantize_q4_K(row_bytes + (c / 256) * 144, out + c);
        return true;
    }
    if (type == 14) {   // Q6_K
        if ((cols % 256) != 0) {
            err = "inkling_session: Q6_K row length must be divisible by 256";
            return false;
        }
        for (int64_t c = 0; c < cols; c += 256) strata::dequantize_q6_K(row_bytes + (c / 256) * 210, out + c);
        return true;
    }
    if (type == 23) {   // IQ4_XS: 256 elements / 136 bytes, used by UD-Q2_K_XL's token embedding
        static constexpr int8_t kIQ4NL[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        };
        if ((cols % 256) != 0) {
            err = "inkling_session: IQ4_XS row length must be divisible by 256";
            return false;
        }
        for (int64_t base = 0; base < cols; base += 256) {
            const uint8_t* blk = row_bytes + (size_t) (base / 256) * 136u;
            const float d = strata::fp16_to_fp32(strata::read_u16(blk));
            const uint16_t scales_h = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                               (((scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * (float) (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    out[base + (size_t) ib * 32 + j] = dl * (float) kIQ4NL[qs[ib * 16 + j] & 0xF];
                    out[base + (size_t) ib * 32 + 16 + j] = dl * (float) kIQ4NL[qs[ib * 16 + j] >> 4];
                }
            }
        }
        return true;
    }
    err = "inkling_session: unsupported host ggml_type " + std::to_string(type);
    return false;
}

bool row_byte_size(uint32_t type, int64_t cols, size_t& bytes, std::string& err) {
    int el = 0, by = 0;
    if (!strata::block_geometry(type, el, by) || el <= 0 || (cols % el) != 0) {
        err = "inkling_session: bad block geometry for ggml_type " + std::to_string(type) + " cols=" +
              std::to_string(cols);
        return false;
    }
    bytes = (size_t) (cols / el) * (size_t) by;
    return true;
}

template <typename T>
bool alloc_dev(std::vector<void*>& allocs, T*& ptr, size_t count, std::string& err) {
    ptr = nullptr;
    if (count == 0) return true;
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, count * sizeof(T));
    if (e != cudaSuccess) {
        err = std::string("inkling_session: cudaMalloc failed: ") + cudaGetErrorString(e);
        return false;
    }
    allocs.push_back(p);
    ptr = static_cast<T*>(p);
    return true;
}

bool alloc_raw_dev(std::vector<void*>& allocs, void*& ptr, size_t bytes, std::string& err) {
    ptr = nullptr;
    if (bytes == 0) return true;
    const cudaError_t e = cudaMalloc(&ptr, bytes);
    if (e != cudaSuccess) {
        err = std::string("inkling_session: cudaMalloc failed: ") + cudaGetErrorString(e);
        return false;
    }
    allocs.push_back(ptr);
    return true;
}

bool copy_h2d(void* dst, const void* src, size_t bytes, std::string& err, void* stream = nullptr) {
    if (bytes == 0) return true;
    const cudaError_t e =
        stream ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream)
               : cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        err = std::string("inkling_session: H2D copy failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool copy_d2h(void* dst, const void* src, size_t bytes, std::string& err, void* stream = nullptr) {
    if (bytes == 0) return true;
    const cudaError_t e =
        stream ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t) stream)
               : cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        err = std::string("inkling_session: D2H copy failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool copy_d2d(void* dst, const void* src, size_t bytes, std::string& err, void* stream = nullptr) {
    if (bytes == 0 || dst == src) return true;
    const cudaError_t e =
        stream ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t) stream)
               : cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
    if (e != cudaSuccess) {
        err = std::string("inkling_session: D2D copy failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool read_u64_meta(const strata::GgufFile& f, const std::string& key, int64_t& out) {
    const strata::MetaValue* mv = f.get(key);
    if (mv == nullptr || !mv->is_num()) return false;
    out = (int64_t) mv->u;
    return true;
}

bool read_f32_meta(const strata::GgufFile& f, const std::string& key, float& out) {
    const strata::MetaValue* mv = f.get(key);
    if (mv == nullptr) return false;
    if (mv->type == strata::MetaType::F32 || mv->type == strata::MetaType::F64) out = (float) mv->f;
    else out = (float) mv->u;
    return true;
}

bool read_first_head_meta(const strata::GgufFile& f, const std::string& key, int64_t& out) {
    const strata::MetaValue* mv = f.get(key);
    if (mv == nullptr) return false;
    if (mv->type == strata::MetaType::ARRAY) {
        if (mv->items.empty() || !mv->items[0].is_num()) return false;
        out = (int64_t) mv->items[0].u;
        return true;
    }
    if (!mv->is_num()) return false;
    out = (int64_t) mv->u;
    return true;
}

bool check_shape2(const strata::TensorInfo& ti, int64_t e0, int64_t e1, std::string& err) {
    const int64_t got0 = ti.shape.size() >= 1 ? (int64_t) ti.shape[0] : 0;
    const int64_t got1 = ti.shape.size() >= 2 ? (int64_t) ti.shape[1] : 1;
    if (ti.shape.size() == 1 && e1 == 1 && got0 == e0) return true;
    if (ti.shape.size() == 2 && got0 == e0 && got1 == e1) return true;
    err = "inkling_session: tensor " + ti.name + " has wrong shape";
    return false;
}

bool check_shape3(const strata::TensorInfo& ti, int64_t e0, int64_t e1, int64_t e2, std::string& err) {
    if (ti.shape.size() == 3 && (int64_t) ti.shape[0] == e0 && (int64_t) ti.shape[1] == e1 &&
        (int64_t) ti.shape[2] == e2) {
        return true;
    }
    err = "inkling_session: tensor " + ti.name + " has wrong 3D shape";
    return false;
}

bool check_mmap_bounds(const strata::GgufFile& gguf, const strata::TensorInfo& ti, std::string& err) {
    const uint64_t bytes = strata::tensor_payload_bytes(ti);
    const uint64_t payload = gguf.file_size() - gguf.data_start();
    if (bytes == 0 || ti.offset > payload || bytes > payload - ti.offset || gguf.tensor_data(ti) == nullptr) {
        err = "inkling_session: tensor " + ti.name + " payload is empty or out of bounds";
        return false;
    }
    return true;
}

float situ_scalar(float g, float u, float beta, float linear_beta) {
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float ga = beta * std::tanh(g / beta) * sig;
    const float ua = linear_beta * std::tanh(u / linear_beta);
    return ga * ua;
}

}  // namespace

InklingSession::~InklingSession() { close(); }

std::vector<InklingVisit> InklingSession::build_visit_schedule(const ModelGeometry& g) {
    std::vector<InklingVisit> out;
    auto push = [&](int32_t phys, int32_t slot, int32_t pass, int32_t cidx, bool in_core, bool msg) {
        InklingVisit v;
        v.index = (int32_t) out.size();
        v.physical = phys;
        v.cache_slot = slot;
        v.pass = pass;
        v.core_index = cidx;
        v.in_core = in_core;
        v.message = msg;
        v.is_swa = g.is_swa_phys(phys);
        out.push_back(v);
    };
    const int32_t core = (int32_t) (g.loop_end - g.loop_start);
    for (int32_t il = 0; il < (int32_t) g.loop_start; ++il) push(il, il, -1, -1, false, false);
    for (int32_t pass = 0; pass < (int32_t) g.loop_count; ++pass) {
        for (int32_t ip = (int32_t) g.loop_start; ip < (int32_t) g.loop_end; ++ip) {
            const int32_t slot = pass == 0 ? ip : (int32_t) g.n_phys + (pass - 1) * core + (ip - (int32_t) g.loop_start);
            push(ip, slot, pass, ip - (int32_t) g.loop_start, true, pass > 0);
        }
    }
    for (int32_t il = (int32_t) g.loop_end; il < (int32_t) g.n_phys; ++il) push(il, il, -1, -1, false, false);
    return out;
}

void InklingSession::close() {
    foreign_.reset();
    helper_expert_evals_ = 0;
    cpu_expert_evals_ = 0;
    h_helper_rows_.clear();
    if (own_stream_ != nullptr) {
        (void) cudaStreamDestroy(static_cast<cudaStream_t>(own_stream_));
        own_stream_ = nullptr;
    }
    for (void* p : dev_allocs_) {
        if (p != nullptr) (void) cudaFree(p);
    }
    dev_allocs_.clear();
    blocks_.clear();
    visits_.clear();
    conv_rings_.clear();
    kv_slots_.clear();
    d_block_bufs_.clear();
    d_bank_bufs_.clear();
    token_embd_host_ = nullptr;
    tok_norm_ = DevTensor{};
    output_ = DevTensor{};
    output_norm_ = DevTensor{};
    output_res_query_ = DevTensor{};
    d_cur_ = d_inpSA_ = d_ffn_inp_ = d_prelude_ = d_bank_out_ = nullptr;
    d_in_[0] = d_in_[1] = d_in_[2] = nullptr;
    d_messages_ = d_ctrl_g_ = d_q_ = d_k_ = d_v_ = d_r_ = nullptr;
    d_k_dyn_ = d_v_dyn_ = d_sinks_ = d_gate_ = d_attn_out_ = d_proj_ = nullptr;
    d_attn_scratch_ = d_router_logits_ = d_router_w_ = d_moe_out_ = d_logits_padded_ = nullptr;
    d_router_ids_ = nullptr;
    d_q8_1_scratch_ = nullptr;
    d_pos_ = nullptr;
    d_state_ptrs_ = nullptr;
    gguf_.reset();
}

bool InklingSession::upload_tensor(const char* name, DevTensor& out, std::string& err) {
    const TensorInfo* ti = gguf_->find(name);
    if (ti == nullptr) {
        err = std::string("inkling_session: missing tensor ") + name;
        return false;
    }
    const size_t bytes = (size_t) strata::tensor_payload_bytes(*ti);
    const uint8_t* data = gguf_->tensor_data(*ti);
    if (bytes == 0 || data == nullptr) {
        err = std::string("inkling_session: empty or unmapped payload for ") + name;
        return false;
    }
    void* dev = nullptr;
    if (!alloc_raw_dev(dev_allocs_, dev, bytes, err)) return false;
    if (!copy_h2d(dev, data, bytes, err)) return false;
    out.dev = dev;
    out.type = ti->type;
    out.ne0 = ti->shape.size() >= 1 ? (int64_t) ti->shape[0] : 0;
    out.ne1 = ti->shape.size() >= 2 ? (int64_t) ti->shape[1] : 1;
    return true;
}

bool InklingSession::linear_gpu(const DevTensor& w, const float* x, float* y, int n_tokens, std::string& err,
                                void* stream) {
    const int n_in = (int) w.ne0;
    const int n_out = (int) w.ne1;
    if (w.type == kTypeF32) {
        kernels::inkling_gemv_f32(static_cast<const float*>(w.dev), x, nullptr, y, n_tokens, n_in, n_out, stream);
        return true;
    }
    if (w.type == kTypeBF16) {
        kernels::bf16_gemv_fp32_mmvf_multi(x, n_in, static_cast<const uint16_t*>(w.dev), y, n_out, n_in, n_out,
                                            n_tokens, stream);
        return true;
    }
    if (kernels::native_mmvq_supported((int) w.type)) {
        const size_t need = kernels::native_q8_1_bytes(n_in, n_tokens);
        if (need > q8_1_scratch_bytes_) {
            err = "inkling_session: q8_1 scratch buffer too small for n_in=" + std::to_string(n_in);
            return false;
        }
        kernels::native_quantize_q8_1(x, d_q8_1_scratch_, n_in, n_tokens, stream);
        kernels::native_mmvq((int) w.type, w.dev, d_q8_1_scratch_, y, n_in, n_out, n_tokens, stream);
        return true;
    }
    err = "inkling_session: unsupported linear ggml_type " + std::to_string(w.type);
    return false;
}

bool InklingSession::eval_moe_cpu(const PhysBlockWeights& pb, int n_tokens, const ForeignExperts* skip_owned,
                                  std::string& err) {
    const int64_t n_embd = geom_.n_embd;
    const int64_t n_ff = geom_.n_ff;
    const int64_t n_expert = geom_.n_expert;
    const int k = (int) geom_.expert_used_count;

    const TensorInfo* gu_ti = pb.ffn_gate_up_exps;
    const TensorInfo* dn_ti = pb.ffn_down_exps;
    size_t gu_row_bytes = 0, dn_row_bytes = 0;
    if (!row_byte_size(gu_ti->type, n_embd, gu_row_bytes, err)) return false;
    if (!row_byte_size(dn_ti->type, n_ff, dn_row_bytes, err)) return false;

    const float* gu_scales = pb.ffn_gate_up_exps_scale
                                 ? reinterpret_cast<const float*>(gguf_->tensor_data(*pb.ffn_gate_up_exps_scale))
                                 : nullptr;
    const float* dn_scales = pb.ffn_down_exps_scale
                                 ? reinterpret_cast<const float*>(gguf_->tensor_data(*pb.ffn_down_exps_scale))
                                 : nullptr;
    const uint8_t* gu_base = gguf_->tensor_data(*gu_ti);
    const uint8_t* dn_base = gguf_->tensor_data(*dn_ti);
    if ((int64_t) h_expert_w_.size() < std::max(n_embd, n_ff)) h_expert_w_.resize((size_t) std::max(n_embd, n_ff));
    std::vector<float> h_gate((size_t) n_ff), h_up((size_t) n_ff), h_hidden((size_t) n_ff);

    for (int t = 0; t < n_tokens; ++t) {
        const float* x_t = h_moe_in_.data() + (size_t) t * (size_t) n_embd;
        float* y_t = h_moe_out_.data() + (size_t) t * (size_t) n_embd;
        for (int r = 0; r < k; ++r) {
            const int64_t idx = (int64_t) t * k + r;
            if (skip_owned != nullptr && skip_owned->owns(idx)) continue;
            const int e = h_rids_[(size_t) idx];
            const float w = h_rw_[(size_t) idx];
            if (e < 0 || e >= n_expert) {
                err = "inkling_session: routed expert index out of range";
                return false;
            }
            const float gs = gu_scales ? gu_scales[e] : 1.0f;
            const float ds = dn_scales ? dn_scales[e] : 1.0f;
            const uint8_t* gu_exp = gu_base + (size_t) e * (size_t) (2 * n_ff) * gu_row_bytes;
            const uint8_t* dn_exp = dn_base + (size_t) e * (size_t) n_embd * dn_row_bytes;

            for (int64_t i = 0; i < n_ff; ++i) {
                if (!dequantize_row_host(gu_exp + (size_t) i * gu_row_bytes, gu_ti->type, n_embd,
                                         h_expert_w_.data(), err)) {
                    return false;
                }
                double dg = 0.0;
                for (int64_t c = 0; c < n_embd; ++c) dg += (double) x_t[c] * (double) h_expert_w_[c];
                h_gate[(size_t) i] = (float) dg * gs;

                if (!dequantize_row_host(gu_exp + (size_t) (n_ff + i) * gu_row_bytes, gu_ti->type, n_embd,
                                         h_expert_w_.data(), err)) {
                    return false;
                }
                double du = 0.0;
                for (int64_t c = 0; c < n_embd; ++c) du += (double) x_t[c] * (double) h_expert_w_[c];
                h_up[(size_t) i] = (float) du * gs;

                h_hidden[(size_t) i] = situ_scalar(h_gate[(size_t) i], h_up[(size_t) i], geom_.situ_beta,
                                                   geom_.situ_linear_beta);
            }

            float* row_out = skip_owned != nullptr
                                 ? (h_helper_rows_.data() + (size_t) idx * (size_t) n_embd)
                                 : y_t;
            for (int64_t o = 0; o < n_embd; ++o) {
                if (!dequantize_row_host(dn_exp + (size_t) o * dn_row_bytes, dn_ti->type, n_ff,
                                         h_expert_w_.data(), err)) {
                    return false;
                }
                double dd = 0.0;
                for (int64_t i = 0; i < n_ff; ++i) dd += (double) h_hidden[(size_t) i] * (double) h_expert_w_[i];
                const float val = (float) dd * ds;
                if (skip_owned != nullptr) row_out[o] = val;
                else row_out[o] += w * val;
            }
            ++cpu_expert_evals_;
        }
    }
    return true;
}

bool InklingSession::eval_moe(const PhysBlockWeights& pb, int32_t phys_block, int n_tokens, std::string& err) {
    const int64_t n_embd = geom_.n_embd;
    const int k = (int) geom_.expert_used_count;
    std::fill(h_moe_out_.begin(), h_moe_out_.begin() + (size_t) n_tokens * (size_t) n_embd, 0.0f);

    if (foreign_ != nullptr && foreign_->table().layer_present(phys_block)) {
        if (!foreign_->begin(phys_block, h_moe_in_.data(), h_rids_.data(), n_tokens, k, nullptr, nullptr, err)) {
            return false;
        }
        bool need_cpu = false;
        const int64_t total_entries = (int64_t) n_tokens * k;
        for (int64_t idx = 0; idx < total_entries; ++idx) {
            if (!foreign_->owns(idx)) {
                need_cpu = true;
                break;
            }
        }
        if (need_cpu && !eval_moe_cpu(pb, n_tokens, foreign_.get(), err)) return false;
        if (!foreign_->finish(h_helper_rows_.data(), err)) return false;

        for (int t = 0; t < n_tokens; ++t) {
            float* y_t = h_moe_out_.data() + (size_t) t * (size_t) n_embd;
            for (int r = 0; r < k; ++r) {
                const int64_t idx = (int64_t) t * k + r;
                const float w = h_rw_[(size_t) idx];
                const float* row = h_helper_rows_.data() + (size_t) idx * (size_t) n_embd;
                for (int64_t o = 0; o < n_embd; ++o) y_t[o] += w * row[o];
                if (foreign_->owns(idx)) ++helper_expert_evals_;
            }
        }
        return true;
    }

    return eval_moe_cpu(pb, n_tokens, nullptr, err);
}

bool InklingSession::open(const std::string& gguf_path, int64_t max_context, int64_t swa_kv_cap, bool kv_q8,
                          std::string& err, int max_batch) {
    return open(gguf_path, max_context, swa_kv_cap, kv_q8, err, max_batch, nullptr);
}

bool InklingSession::open(const std::string& gguf_path, int64_t max_context, int64_t swa_kv_cap, bool kv_q8,
                          std::string& err, int max_batch, const InklingHelperConfig* helper) {
    close();
    if (max_context <= 0 || max_batch <= 0 || max_batch > 8) {
        err = "inkling_session: require max_context > 0 and 1 <= max_batch <= 8";
        return false;
    }
    try {
        gguf_ = std::make_unique<strata::GgufFile>(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        close();
        return false;
    }

    const strata::MetaValue* arch = gguf_->get("general.architecture");
    if (arch == nullptr || arch->s != "inkling2_loop") {
        err = "inkling_session: GGUF architecture is not inkling2_loop";
        close();
        return false;
    }

    ModelGeometry g = ModelGeometry::inkling2_mini();
    if (!read_u64_meta(*gguf_, "inkling2_loop.block_count", g.n_phys) ||
        !read_u64_meta(*gguf_, "inkling2_loop.embedding_length", g.n_embd) ||
        !read_u64_meta(*gguf_, "inkling2_loop.expert_feed_forward_length", g.n_ff) ||
        !read_u64_meta(*gguf_, "inkling2_loop.expert_count", g.n_expert) ||
        !read_u64_meta(*gguf_, "inkling2_loop.expert_used_count", g.expert_used_count) ||
        !read_first_head_meta(*gguf_, "inkling2_loop.attention.head_count", g.n_head) ||
        !read_first_head_meta(*gguf_, "inkling2_loop.attention.head_count_kv", g.n_head_kv) ||
        !read_u64_meta(*gguf_, "inkling2_loop.attention.key_length", g.head_dim) ||
        !read_u64_meta(*gguf_, "inkling2_loop.loop.start", g.loop_start) ||
        !read_u64_meta(*gguf_, "inkling2_loop.loop.end", g.loop_end) ||
        !read_u64_meta(*gguf_, "inkling2_loop.loop.count", g.loop_count) ||
        !read_u64_meta(*gguf_, "inkling2_loop.loop.gate_rank", g.loop_gate_rank) ||
        !read_u64_meta(*gguf_, "inkling2_loop.attn_res.block_size", g.attn_res_block_size) ||
        !read_u64_meta(*gguf_, "inkling2_loop.attention.relative_length", g.n_relative) ||
        !read_u64_meta(*gguf_, "inkling2_loop.attention.relative_extent", g.n_relative_extent) ||
        !read_u64_meta(*gguf_, "inkling2_loop.attention.sliding_window", g.sliding_window) ||
        !read_u64_meta(*gguf_, "inkling2_loop.shortconv.l_cache", g.shortconv_l_cache) ||
        !read_u64_meta(*gguf_, "inkling2_loop.vocab_size", g.vocab_padded) ||
        !read_u64_meta(*gguf_, "inkling2_loop.vocab_size_unpadded", g.vocab_unpadded) ||
        !read_f32_meta(*gguf_, "inkling2_loop.attention.layer_norm_rms_epsilon", g.rms_eps) ||
        !read_f32_meta(*gguf_, "inkling2_loop.attention.qk_clip", g.qk_clip) ||
        !read_f32_meta(*gguf_, "inkling2_loop.attention.relative_clip", g.relative_clip) ||
        !read_f32_meta(*gguf_, "inkling2_loop.activation.situ_beta", g.situ_beta) ||
        !read_f32_meta(*gguf_, "inkling2_loop.activation.situ_linear_beta", g.situ_linear_beta) ||
        !read_f32_meta(*gguf_, "inkling2_loop.expert_weights_scale", g.expert_weights_scale) ||
        !read_u64_meta(*gguf_, "inkling2_loop.attention.log_scale_floor", g.log_scale_floor) ||
        !read_f32_meta(*gguf_, "inkling2_loop.attention.log_scale_alpha", g.log_scale_alpha) ||
        !read_f32_meta(*gguf_, "inkling2_loop.final_logit_softcapping", g.final_logit_softcap)) {
        err = "inkling_session: missing required inkling2_loop metadata key";
        close();
        return false;
    }

    if (const strata::MetaValue* pat = gguf_->get("inkling2_loop.attention.sliding_window_pattern")) {
        if (pat->type != strata::MetaType::ARRAY || (int64_t) pat->items.size() != g.n_phys) {
            err = "inkling_session: sliding_window_pattern length mismatch";
            close();
            return false;
        }
        g.sliding_pattern.resize((size_t) g.n_phys);
        for (int64_t i = 0; i < g.n_phys; ++i) g.sliding_pattern[(size_t) i] = pat->items[(size_t) i].u != 0 ? 1 : 0;
    }

    if (g.head_dim != 128 || g.n_head <= 0 || g.n_head_kv <= 0 || (g.n_head % g.n_head_kv) != 0 ||
        (g.n_head / g.n_head_kv) > 8 || g.n_relative <= 0 || g.n_relative > 16 || g.shortconv_l_cache != 4 ||
        g.loop_start <= 0 || g.loop_end <= g.loop_start || g.loop_end > g.n_phys || g.loop_count < 2 ||
        g.vocab_unpadded <= 0 || g.vocab_unpadded > g.vocab_padded) {
        err = "inkling_session: unsupported inkling2_loop hyperparameter dimensions";
        close();
        return false;
    }

    geom_ = g;
    geom_.n_layers = g.n_visits();
    max_batch_ = max_batch;
    kv_q8_ = kv_q8;
    max_context_ = max_context;
    swa_kv_cap_ = swa_kv_cap > 0 ? swa_kv_cap : (g.sliding_window + max_batch_);
    visits_ = build_visit_schedule(geom_);

    attn_cfg_.n_head = (int) g.n_head;
    attn_cfg_.n_head_kv = (int) g.n_head_kv;
    attn_cfg_.head_dim = (int) g.head_dim;
    attn_cfg_.n_rel = (int) g.n_relative;
    attn_cfg_.rel_extent = (int) g.n_relative_extent;
    attn_cfg_.swa_window = (int) g.sliding_window;
    attn_cfg_.rms_eps = g.rms_eps;
    attn_cfg_.qk_clip = g.qk_clip;
    attn_cfg_.rel_clip = g.relative_clip;
    attn_cfg_.log_scale_floor = g.log_scale_floor;
    attn_cfg_.log_scale_alpha = g.log_scale_alpha;

    // Root tensors
    token_embd_host_ = gguf_->find("token_embd.weight");
    if (token_embd_host_ == nullptr ||
        !check_shape2(*token_embd_host_, g.n_embd, g.vocab_padded, err) ||
        !check_mmap_bounds(*gguf_, *token_embd_host_, err) ||
        !upload_tensor("token_embd_norm.weight", tok_norm_, err) ||
        !upload_tensor("output.weight", output_, err) ||
        !upload_tensor("output_norm.weight", output_norm_, err) ||
        !upload_tensor("output_res_query.weight", output_res_query_, err)) {
        if (token_embd_host_ == nullptr) err = "inkling_session: missing token_embd.weight";
        close();
        return false;
    }
    if (!check_shape2(*gguf_->find("output.weight"), g.n_embd, g.vocab_padded, err)) {
        close();
        return false;
    }

    // Physical blocks
    blocks_.resize((size_t) g.n_phys);
    const int64_t q_dim = g.n_head * g.head_dim;
    const int64_t kv_dim = g.n_head_kv * g.head_dim;
    const int64_t rel_dim = g.n_relative * g.n_head;
    const int64_t dyn_dim = g.shortconv_l_cache * g.n_head_kv;

    for (int64_t b = 0; b < g.n_phys; ++b) {
        PhysBlockWeights& pb = blocks_[(size_t) b];
        pb.is_swa = geom_.is_swa_phys(b);
        auto req_up = [&](const char* suf, DevTensor& dst, int64_t e0, int64_t e1) -> bool {
            const std::string name = "blk." + std::to_string(b) + "." + suf;
            if (!upload_tensor(name.c_str(), dst, err)) return false;
            return check_shape2(*gguf_->find(name), e0, e1, err);
        };
        if (!req_up("attn_q.weight", pb.attn_q, g.n_embd, q_dim) ||
            !req_up("attn_k.weight", pb.attn_k, g.n_embd, kv_dim) ||
            !req_up("attn_v.weight", pb.attn_v, g.n_embd, kv_dim) ||
            !req_up("attn_output.weight", pb.attn_output, q_dim, g.n_embd) ||
            !req_up("attn_gate.weight", pb.attn_gate, g.n_embd, q_dim) ||
            !req_up("attn_q_clip.weight", pb.attn_q_clip, g.head_dim, g.n_head) ||
            !req_up("attn_sink_proj.weight", pb.attn_sink_proj, g.n_embd, g.n_head) ||
            !req_up("attn_rel.weight", pb.attn_rel, g.n_embd, rel_dim) ||
            !req_up("attn_rel_bias.weight", pb.attn_rel_bias, g.n_relative, g.n_relative_extent) ||
            !req_up("attn_rel_clip.weight", pb.attn_rel_clip, g.n_relative, g.n_head) ||
            !req_up("attn_k_conv.weight", pb.attn_k_conv, g.shortconv_l_cache, kv_dim) ||
            !req_up("attn_v_conv.weight", pb.attn_v_conv, g.shortconv_l_cache, kv_dim) ||
            !req_up("attn_post_conv.weight", pb.attn_post_conv, g.shortconv_l_cache, g.n_embd) ||
            !req_up("ffn_post_conv.weight", pb.ffn_post_conv, g.shortconv_l_cache, g.n_embd) ||
            !req_up("ffn_res_query.weight", pb.ffn_res_query, g.n_embd, 1) ||
            !req_up("ffn_norm.weight", pb.ffn_norm, g.n_embd, 1) ||
            !req_up("ffn_gate_inp.weight", pb.ffn_gate_inp, g.n_embd, g.n_expert) ||
            !req_up("exp_probs_b.bias", pb.exp_probs_b, g.n_expert, 1)) {
            close();
            return false;
        }
        if (pb.is_swa) {
            if (!req_up("attn_norm.weight", pb.attn_norm, g.n_embd, 1)) {
                close();
                return false;
            }
        } else {
            if (!req_up("attn_q_inp_norm.weight", pb.attn_q_inp_norm, g.n_embd, 1) ||
                !req_up("attn_k_inp_norm.weight", pb.attn_k_inp_norm, g.n_embd, 1) ||
                !req_up("attn_v_inp_norm.weight", pb.attn_v_inp_norm, g.n_embd, 1) ||
                !req_up("attn_k_conv_proj.weight", pb.attn_k_conv_proj, g.n_embd, dyn_dim) ||
                !req_up("attn_v_conv_proj.weight", pb.attn_v_conv_proj, g.n_embd, dyn_dim)) {
                close();
                return false;
            }
        }
        if (b > 0) {
            if (!req_up("attn_res_query.weight", pb.attn_res_query, g.n_embd, pb.is_swa ? 1 : 3)) {
                close();
                return false;
            }
        }
        if (b >= g.loop_start && b < g.loop_end) {
            if (!req_up("loop_msg_query.weight", pb.loop_msg_query, g.n_embd, 4)) {
                close();
                return false;
            }
            const char* cn[4] = {"q", "k", "v", "ffn"};
            for (int c = 0; c < 4; ++c) {
                if (!req_up((std::string("loop_") + cn[c] + "_ctrl_down.weight").c_str(), pb.loop_ctrl_down[c],
                            2 * g.n_embd, g.loop_gate_rank) ||
                    !req_up((std::string("loop_") + cn[c] + "_ctrl_gain.weight").c_str(), pb.loop_ctrl_gain[c],
                            g.loop_gate_rank, g.n_embd) ||
                    !req_up((std::string("loop_") + cn[c] + "_ctrl_forget.weight").c_str(), pb.loop_ctrl_forget[c],
                            g.loop_gate_rank, g.n_embd)) {
                    close();
                    return false;
                }
            }
        }

        const std::string p = "blk." + std::to_string(b) + ".";
        pb.ffn_gate_up_exps = gguf_->find(p + "ffn_gate_up_exps.weight");
        pb.ffn_down_exps = gguf_->find(p + "ffn_down_exps.weight");
        pb.ffn_gate_up_exps_scale = gguf_->find(p + "ffn_gate_up_exps.scale");
        pb.ffn_down_exps_scale = gguf_->find(p + "ffn_down_exps.scale");
        if (pb.ffn_gate_up_exps == nullptr || pb.ffn_down_exps == nullptr ||
            !check_shape3(*pb.ffn_gate_up_exps, g.n_embd, 2 * g.n_ff, g.n_expert, err) ||
            !check_shape3(*pb.ffn_down_exps, g.n_ff, g.n_embd, g.n_expert, err) ||
            !check_mmap_bounds(*gguf_, *pb.ffn_gate_up_exps, err) ||
            !check_mmap_bounds(*gguf_, *pb.ffn_down_exps, err)) {
            if (pb.ffn_gate_up_exps == nullptr || pb.ffn_down_exps == nullptr) {
                err = "inkling_session: missing expert tensor on blk." + std::to_string(b);
            }
            close();
            return false;
        }
        auto check_scale = [&](const TensorInfo* st, const char* what) -> bool {
            if (st == nullptr) return true;
            const bool shape_1d = st->shape.size() == 1 && (int64_t) st->shape[0] == g.n_expert;
            const bool shape_2d_row = st->shape.size() == 2 && st->shape[0] == 1 && (int64_t) st->shape[1] == g.n_expert;
            const bool shape_2d_col = st->shape.size() == 2 && (int64_t) st->shape[0] == g.n_expert && st->shape[1] == 1;
            if (st->type != kTypeF32 || (!shape_1d && !shape_2d_row && !shape_2d_col)) {
                err = std::string("inkling_session: invalid ") + what + " on blk." + std::to_string(b);
                return false;
            }
            return check_mmap_bounds(*gguf_, *st, err);
        };
        if (!check_scale(pb.ffn_gate_up_exps_scale, "ffn_gate_up_exps.scale") ||
            !check_scale(pb.ffn_down_exps_scale, "ffn_down_exps.scale")) {
            close();
            return false;
        }
    }

    if (helper != nullptr && helper->library != nullptr) {
        // Helper lambda to compute expert blob size for a given tensor type
        auto expert_blob_bytes = [&](uint32_t type, bool is_gate_up) -> int64_t {
            size_t row_bytes = 0;
            // gate_up is [n_embd rows, 2*n_ff cols], down is [n_ff rows, n_embd cols].
            const int64_t cols = is_gate_up ? (2 * g.n_ff) : g.n_embd;
            const int64_t rows = is_gate_up ? g.n_embd : g.n_ff;
            if (!row_byte_size(type, cols, row_bytes, err)) return -1;
            return (int64_t) row_bytes * rows;
        };

        // Compute per-block slot sizes based on actual tensor types
        std::vector<int64_t> block_slot_bytes((size_t) g.n_phys, 0);
        std::vector<size_t> block_gu_bytes((size_t) g.n_phys, 0);
        std::vector<size_t> block_dn_bytes((size_t) g.n_phys, 0);

        for (int64_t b = 0; b < g.n_phys; ++b) {
            const PhysBlockWeights& pb = blocks_[(size_t) b];
            const uint32_t gu_type = pb.ffn_gate_up_exps->type;
            const uint32_t dn_type = pb.ffn_down_exps->type;

            // Accept all low-bit expert types supported by the HIP helper
            if (!is_helper_supported_type(gu_type) || !is_helper_supported_type(dn_type)) {
                continue;
            }

            const int64_t gu_bytes = expert_blob_bytes(gu_type, true);
            const int64_t dn_bytes = expert_blob_bytes(dn_type, false);
            if (gu_bytes < 0 || dn_bytes < 0) {
                close();
                return false;
            }

            block_gu_bytes[(size_t) b] = (size_t) gu_bytes;
            block_dn_bytes[(size_t) b] = (size_t) dn_bytes;

            // Only NVFP4 needs companion scales; all other types (Q8_0, IQ1_S, IQ2_XXS, etc.) have no trailer
            const int64_t scales_bytes = (gu_type == kTypeNVFP4) ? (2 * sizeof(float)) : 0;
            block_slot_bytes[(size_t) b] = gu_bytes + dn_bytes + scales_bytes;
        }

        double free_gib = 0.0;
        if (!ForeignExperts::preflight(*helper->library, helper->device, free_gib, err)) {
            close();
            return false;
        }
        const uint64_t free_bytes = (uint64_t) (free_gib * 1073741824.0);

        std::vector<ForeignExperts::CustomSlotSpec> slot_specs;
        ForeignExperts::CustomLayout cl;
        cl.n_embd = g.n_embd;
        cl.n_ff = g.n_ff;
        cl.max_tokens = max_batch_;
        cl.k = g.expert_used_count;
        cl.native = true;
        cl.gu_types.resize((size_t) g.n_phys, 0);
        cl.d_types.resize((size_t) g.n_phys, 0);

        uint64_t planned_bytes = 0;
        const bool capped = helper->max_slots > 0;
        for (int64_t b = 0; b < g.n_phys; ++b) {
            const PhysBlockWeights& pb = blocks_[(size_t) b];
            cl.gu_types[(size_t) b] = (int32_t) pb.ffn_gate_up_exps->type;
            cl.d_types[(size_t) b] = (int32_t) pb.ffn_down_exps->type;

            if (block_slot_bytes[(size_t) b] == 0) continue;  // Unsupported type

            const uint64_t aligned_slot = ((uint64_t) block_slot_bytes[(size_t) b] + 255u) / 256u * 256u;
            for (int64_t e = 0; e < g.n_expert; ++e) {
                if (capped && (int64_t) slot_specs.size() >= helper->max_slots) break;
                if (!capped && planned_bytes + aligned_slot + (512ull << 20) > free_bytes) break;
                slot_specs.push_back(ForeignExperts::CustomSlotSpec{(int32_t) b, (int32_t) e, block_slot_bytes[(size_t) b]});
                planned_bytes += aligned_slot;
            }
        }
        if (slot_specs.empty()) {
            err = "inkling_session: helper worker configured, but zero supported experts fit or exist";
            close();
            return false;
        }

        auto build_slot_blob = [&](int32_t layer, int32_t expert, std::vector<uint8_t>& dst, std::string& berr) -> bool {
            if (layer < 0 || layer >= g.n_phys || expert < 0 || expert >= g.n_expert) {
                berr = "inkling_session: out-of-range helper blob coordinate";
                return false;
            }
            const PhysBlockWeights& pb = blocks_[(size_t) layer];
            const uint32_t gu_type = pb.ffn_gate_up_exps->type;
            const size_t gu_bytes = block_gu_bytes[(size_t) layer];
            const size_t dn_bytes = block_dn_bytes[(size_t) layer];

            const uint8_t* gu_ptr = gguf_->tensor_data(*pb.ffn_gate_up_exps) + (size_t) expert * gu_bytes;
            const uint8_t* dn_ptr = gguf_->tensor_data(*pb.ffn_down_exps) + (size_t) expert * dn_bytes;

            dst.resize((size_t) block_slot_bytes[(size_t) layer]);
            std::memcpy(dst.data(), gu_ptr, gu_bytes);
            std::memcpy(dst.data() + gu_bytes, dn_ptr, dn_bytes);

            // Only NVFP4 has companion scales; all other supported types have no trailer
            if (gu_type == kTypeNVFP4) {
                const float* gs_arr = pb.ffn_gate_up_exps_scale
                                          ? reinterpret_cast<const float*>(gguf_->tensor_data(*pb.ffn_gate_up_exps_scale))
                                          : nullptr;
                const float* ds_arr = pb.ffn_down_exps_scale
                                          ? reinterpret_cast<const float*>(gguf_->tensor_data(*pb.ffn_down_exps_scale))
                                          : nullptr;
                const float scales[2] = {gs_arr ? gs_arr[expert] : 1.0f, ds_arr ? ds_arr[expert] : 1.0f};
                std::memcpy(dst.data() + gu_bytes + dn_bytes, scales, sizeof scales);
            }
            return true;
        };

        foreign_ = std::make_unique<ForeignExperts>();
        const std::string lbl = helper->label.empty() ? (helper->library->backend() + std::to_string(helper->device))
                                                      : helper->label;
        if (!foreign_->open_custom(helper->library, helper->device, lbl, g.n_phys, g.n_expert, cl, slot_specs,
                                   build_slot_blob, err)) {
            close();
            return false;
        }
        h_helper_rows_.resize((size_t) max_batch_ * (size_t) g.expert_used_count * (size_t) g.n_embd);
    }

    // State per logical cache slot
    const size_t n_slots = visits_.size();
    const size_t ring_floats = (size_t) (g.shortconv_l_cache - 1) * (size_t) geom_.n_sconv_channels();
    conv_rings_.resize(n_slots, nullptr);
    kv_slots_.resize(n_slots);
    for (size_t s = 0; s < n_slots; ++s) {
        if (!alloc_dev(dev_allocs_, conv_rings_[s], ring_floats, err)) {
            close();
            return false;
        }
        kernels::InklingKvSlot& ks = kv_slots_[s];
        ks.is_swa = visits_[s].is_swa;
        ks.kv_cap = ks.is_swa ? swa_kv_cap_ : max_context_;
        const size_t kv_elems = (size_t) ks.kv_cap * (size_t) kv_dim;
        if (!kv_q8_) {
            if (!alloc_dev(dev_allocs_, ks.k_f16, kv_elems, err) ||
                !alloc_dev(dev_allocs_, ks.v_f16, kv_elems, err)) {
                close();
                return false;
            }
        } else {
            const size_t sc_elems = (size_t) ks.kv_cap * (size_t) g.n_head_kv * (size_t) (g.head_dim / 64);
            if (!alloc_dev(dev_allocs_, ks.k_q, kv_elems, err) ||
                !alloc_dev(dev_allocs_, ks.v_q, kv_elems, err) ||
                !alloc_dev(dev_allocs_, ks.k_scale, sc_elems, err) ||
                !alloc_dev(dev_allocs_, ks.v_scale, sc_elems, err)) {
                close();
                return false;
            }
        }
    }

    // Residual block + bank buffers + scratch
    const size_t max_blk_bufs = (size_t) (g.n_phys / g.attn_res_block_size + 4);
    d_block_bufs_.resize(max_blk_bufs, nullptr);
    d_bank_bufs_.resize(max_blk_bufs, nullptr);
    const size_t tok_embd_elems = (size_t) max_batch_ * (size_t) g.n_embd;
    for (size_t i = 0; i < max_blk_bufs; ++i) {
        if (!alloc_dev(dev_allocs_, d_block_bufs_[i], tok_embd_elems, err) ||
            !alloc_dev(dev_allocs_, d_bank_bufs_[i], tok_embd_elems, err)) {
            close();
            return false;
        }
    }

    const int max_q8_in = (int) std::max({g.n_embd, q_dim, kv_dim});
    q8_1_scratch_bytes_ = kernels::native_q8_1_bytes(max_q8_in, max_batch_);
    const size_t attn_scratch_n =
        (size_t) kernels::inkling_attn_scratch_floats(split_chunks_, max_batch_, attn_cfg_);

    if (!alloc_dev(dev_allocs_, d_cur_, tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_inpSA_, tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_ffn_inp_, tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_prelude_, tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_bank_out_, tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_in_[0], tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_in_[1], tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_in_[2], tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_messages_, 4 * tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_ctrl_g_, (size_t) max_batch_ * (size_t) g.loop_gate_rank, err) ||
        !alloc_dev(dev_allocs_, d_q_, (size_t) max_batch_ * (size_t) q_dim, err) ||
        !alloc_dev(dev_allocs_, d_k_, (size_t) max_batch_ * (size_t) kv_dim, err) ||
        !alloc_dev(dev_allocs_, d_v_, (size_t) max_batch_ * (size_t) kv_dim, err) ||
        !alloc_dev(dev_allocs_, d_r_, (size_t) max_batch_ * (size_t) rel_dim, err) ||
        !alloc_dev(dev_allocs_, d_k_dyn_, (size_t) max_batch_ * (size_t) dyn_dim, err) ||
        !alloc_dev(dev_allocs_, d_v_dyn_, (size_t) max_batch_ * (size_t) dyn_dim, err) ||
        !alloc_dev(dev_allocs_, d_sinks_, (size_t) max_batch_ * (size_t) g.n_head, err) ||
        !alloc_dev(dev_allocs_, d_gate_, (size_t) max_batch_ * (size_t) q_dim, err) ||
        !alloc_dev(dev_allocs_, d_attn_out_, (size_t) max_batch_ * (size_t) q_dim, err) ||
        !alloc_dev(dev_allocs_, d_proj_, tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_attn_scratch_, attn_scratch_n, err) ||
        !alloc_dev(dev_allocs_, d_router_logits_, (size_t) max_batch_ * (size_t) g.n_expert, err) ||
        !alloc_dev(dev_allocs_, d_router_ids_, (size_t) max_batch_ * (size_t) g.expert_used_count, err) ||
        !alloc_dev(dev_allocs_, d_router_w_, (size_t) max_batch_ * (size_t) g.expert_used_count, err) ||
        !alloc_dev(dev_allocs_, d_moe_out_, tok_embd_elems, err) ||
        !alloc_dev(dev_allocs_, d_logits_padded_, (size_t) max_batch_ * (size_t) g.vocab_padded, err) ||
        !alloc_raw_dev(dev_allocs_, d_q8_1_scratch_, q8_1_scratch_bytes_, err) ||
        !alloc_dev(dev_allocs_, d_pos_, (size_t) max_batch_, err) ||
        !alloc_dev(dev_allocs_, d_state_ptrs_, 32, err)) {
        close();
        return false;
    }

    h_embd_.resize(tok_embd_elems);
    h_moe_in_.resize(tok_embd_elems);
    h_moe_out_.resize(tok_embd_elems);
    h_rids_.resize((size_t) max_batch_ * (size_t) g.expert_used_count);
    h_rw_.resize((size_t) max_batch_ * (size_t) g.expert_used_count);
    h_logits_full_.resize((size_t) max_batch_ * (size_t) g.vocab_padded);

    cudaStream_t created_stream = nullptr;
    if (const cudaError_t e = cudaStreamCreateWithFlags(&created_stream, cudaStreamNonBlocking); e != cudaSuccess) {
        err = std::string("inkling_session: failed creating CUDA stream: ") + cudaGetErrorString(e);
        close();
        return false;
    }
    own_stream_ = created_stream;

    return reset(err);
}

bool InklingSession::reset(std::string& err, void* stream) {
    if (stream == nullptr) stream = own_stream_;
    const size_t ring_bytes =
        (size_t) (geom_.shortconv_l_cache - 1) * (size_t) geom_.n_sconv_channels() * sizeof(float);
    for (float* ring : conv_rings_) {
        const cudaError_t e = stream ? cudaMemsetAsync(ring, 0, ring_bytes, (cudaStream_t) stream)
                                     : cudaMemset(ring, 0, ring_bytes);
        if (e != cudaSuccess) {
            err = std::string("inkling_session: failed zeroing shortconv ring: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (stream != nullptr) {
        const cudaError_t se = cudaStreamSynchronize((cudaStream_t) stream);
        if (se != cudaSuccess) {
            err = std::string("inkling_session: reset stream sync failed: ") + cudaGetErrorString(se);
            return false;
        }
    }
    return true;
}

bool InklingSession::forward_tokens(const int32_t* tokens, int n_tokens, int64_t pos0,
                                    std::vector<float>& logits_out, std::string& err, void* stream) {
    if (gguf_ == nullptr || tokens == nullptr || n_tokens <= 0 || n_tokens > max_batch_ || pos0 < 0) {
        err = "inkling_session: invalid forward_tokens arguments";
        return false;
    }
    if (pos0 + n_tokens > max_context_) {
        err = "inkling_session: sequence position exceeds max_context";
        return false;
    }
    if (stream == nullptr) stream = own_stream_;

    const int64_t n_embd = geom_.n_embd;
    const int64_t kv_dim = geom_.n_head_kv * geom_.head_dim;
    const int ring_ch = (int) geom_.n_sconv_channels();
    const size_t cur_bytes = (size_t) n_tokens * (size_t) n_embd * sizeof(float);

    // 1. Embeddings lookup & tok_norm
    size_t emb_row_bytes = 0;
    if (!row_byte_size(token_embd_host_->type, n_embd, emb_row_bytes, err)) return false;
    for (int t = 0; t < n_tokens; ++t) {
        const int32_t tok = tokens[t];
        if (tok < 0 || tok >= geom_.vocab_padded) {
            err = "inkling_session: token id out of vocab_padded range";
            return false;
        }
        const uint8_t* src = gguf_->tensor_data(*token_embd_host_) + (size_t) tok * emb_row_bytes;
        if (!dequantize_row_host(src, token_embd_host_->type, n_embd, h_embd_.data() + (size_t) t * n_embd, err)) {
            return false;
        }
    }
    if (!copy_h2d(d_cur_, h_embd_.data(), cur_bytes, err, stream)) return false;
    kernels::rms_norm_weighted(d_cur_, static_cast<const float*>(tok_norm_.dev), n_tokens, n_embd, geom_.rms_eps,
                               stream);

    std::vector<int64_t> h_pos((size_t) n_tokens);
    for (int t = 0; t < n_tokens; ++t) h_pos[(size_t) t] = pos0 + t;
    if (!copy_h2d(d_pos_, h_pos.data(), (size_t) n_tokens * sizeof(int64_t), err, stream)) return false;

    std::vector<const float*> blocks_ptrs;
    std::vector<const float*> bank_ptrs;
    size_t prelude_blocks_count = 0;
    size_t next_block_buf = 0;
    bool prelude_saved = false;

    auto upload_and_mix = [&](const std::vector<const float*>& ptrs, const DevTensor& query, float* out,
                              int n_queries) -> bool {
        if (ptrs.size() > 32) {
            err = "inkling_session: depth_mix exceeds 32 state pointers";
            return false;
        }
        if (!copy_h2d(d_state_ptrs_, ptrs.data(), ptrs.size() * sizeof(const float*), err, stream)) return false;
        kernels::inkling_depth_mix(d_state_ptrs_, static_cast<const float*>(query.dev), out, (int) ptrs.size(),
                                   n_queries, n_tokens, (int) n_embd, 0, geom_.rms_eps, stream);
        return true;
    };

    // 2. All logical visits (48 visits across 24 physical blocks)
    for (const InklingVisit& v : visits_) {
        const PhysBlockWeights& pb = blocks_[(size_t) v.physical];

        if (v.in_core && v.core_index == 0) {
            if (!prelude_saved) {
                if (!copy_d2d(d_prelude_, d_cur_, cur_bytes, err, stream)) return false;
                prelude_blocks_count = blocks_ptrs.size();
                prelude_saved = true;
            }
            if (v.pass > 0) {
                bank_ptrs.clear();
                for (size_t bi = prelude_blocks_count + 1; bi < blocks_ptrs.size(); ++bi) {
                    const size_t slot = bi - (prelude_blocks_count + 1);
                    if (slot >= d_bank_bufs_.size()) {
                        err = "inkling_session: exceeded bank buffer capacity";
                        return false;
                    }
                    if (!copy_d2d(d_bank_bufs_[slot], blocks_ptrs[bi], cur_bytes, err, stream)) return false;
                    bank_ptrs.push_back(d_bank_bufs_[slot]);
                }
                if (!copy_d2d(d_bank_out_, d_cur_, cur_bytes, err, stream)) return false;
                bank_ptrs.push_back(d_bank_out_);

                if (!copy_d2d(d_cur_, d_prelude_, cur_bytes, err, stream)) return false;
                blocks_ptrs.resize(prelude_blocks_count);
                next_block_buf = prelude_blocks_count;
            }
        }

        if (!copy_d2d(d_inpSA_, d_cur_, cur_bytes, err, stream)) return false;

        if (v.message) {
            if (!upload_and_mix(bank_ptrs, pb.loop_msg_query, d_messages_, 4)) return false;
        }

        // Attention input depth_mix + loop control + RMSNorm
        if (v.physical > 0) {
            std::vector<const float*> mix_states = blocks_ptrs;
            mix_states.push_back(d_inpSA_);
            if (pb.is_swa) {
                if (!upload_and_mix(mix_states, pb.attn_res_query, d_in_[0], 1)) return false;
                if (!copy_d2d(d_in_[1], d_in_[0], cur_bytes, err, stream) ||
                    !copy_d2d(d_in_[2], d_in_[0], cur_bytes, err, stream)) {
                    return false;
                }
            } else {
                // `d_in_[0..2]` are consecutive or write individually via scratch offset? Since d_in_[0..2] are
                // separate cudaMallocs, pass `d_messages_` temporarily if 3 queries need contiguous slab, then
                // overwrite `d_in_[0..2]`, OR note `v.message` already consumed/holds `d_messages_`!
                // Reuse d_proj_/d_cur_/d_moe_out_? Even simpler: d_attn_out_? Copy only once from d_messages_ ONLY
                // when !v.message; when v.message, use d_q_ / d_k_? Better: run mix into d_in_ contiguous? Wait:
                // d_in_ are separate buffers! Use `d_messages_` when !v.message, or `d_gate_` / temporary 3*tok*embd?
                //Wait: `d_ctrl_g_` is small, while `d_logits_padded_` has >= `vocab_padded` or check `d_q_` (`>= q_dim >= 3*128`).
                // Safe always-sized 3*n_embd buffer: `d_q_` could be smaller than `3*n_embd`, so check or mix 3 times?
                // Mixing with `n_queries = 1` vs allocating a 3*n_embd buffer (`d_in_slab_` in future)! Wait:
                // Actually `d_in_[0]`, `d_in_[1]`, `d_in_[2]` are separate, and mixing query slice j separately with
                // `n_queries=1` uses 0 extra memory and 100% identical math (`(float*)pb.attn_res_query.dev + j*n_embd`)!
                for (int j = 0; j < 3; ++j) {
                    const float* qj = static_cast<const float*>(pb.attn_res_query.dev) + (size_t) j * (size_t) n_embd;
                    if (!copy_h2d(d_state_ptrs_, mix_states.data(), mix_states.size() * sizeof(const float*), err,
                                  stream)) {
                        return false;
                    }
                    kernels::inkling_depth_mix(d_state_ptrs_, qj, d_in_[j], (int) mix_states.size(), 1, n_tokens,
                                               (int) n_embd, 0, geom_.rms_eps, stream);
                }
            }
        } else {
            for (int j = 0; j < 3; ++j) {
                if (!copy_d2d(d_in_[j], d_inpSA_, cur_bytes, err, stream)) return false;
            }
        }

        if (v.message) {
            const size_t msg_stride = (size_t) n_tokens * (size_t) n_embd;
            for (int j = 0; j < 3; ++j) {
                kernels::inkling_loop_control(
                    d_in_[j], d_messages_ + (size_t) j * msg_stride,
                    static_cast<const float*>(pb.loop_ctrl_down[j].dev),
                    static_cast<const float*>(pb.loop_ctrl_gain[j].dev),
                    static_cast<const float*>(pb.loop_ctrl_forget[j].dev), d_in_[j], d_ctrl_g_, n_tokens,
                    (int) n_embd, (int) geom_.loop_gate_rank, geom_.rms_eps, stream);
            }
        }

        if (pb.is_swa) {
            for (int j = 0; j < 3; ++j) {
                kernels::rms_norm_weighted(d_in_[j], static_cast<const float*>(pb.attn_norm.dev), n_tokens, n_embd,
                                           geom_.rms_eps, stream);
            }
        } else {
            kernels::rms_norm_weighted(d_in_[0], static_cast<const float*>(pb.attn_q_inp_norm.dev), n_tokens, n_embd,
                                       geom_.rms_eps, stream);
            kernels::rms_norm_weighted(d_in_[1], static_cast<const float*>(pb.attn_k_inp_norm.dev), n_tokens, n_embd,
                                       geom_.rms_eps, stream);
            kernels::rms_norm_weighted(d_in_[2], static_cast<const float*>(pb.attn_v_inp_norm.dev), n_tokens, n_embd,
                                       geom_.rms_eps, stream);
        }

        // Attention projections + prep/shortconv/KV store + attention + output proj + post-conv
        if (!linear_gpu(pb.attn_q, d_in_[0], d_q_, n_tokens, err, stream) ||
            !linear_gpu(pb.attn_k, d_in_[1], d_k_, n_tokens, err, stream) ||
            !linear_gpu(pb.attn_v, d_in_[2], d_v_, n_tokens, err, stream) ||
            !linear_gpu(pb.attn_rel, d_in_[0], d_r_, n_tokens, err, stream) ||
            !linear_gpu(pb.attn_sink_proj, d_in_[0], d_sinks_, n_tokens, err, stream) ||
            !linear_gpu(pb.attn_gate, d_in_[0], d_gate_, n_tokens, err, stream)) {
            return false;
        }
        const float* k_dyn = nullptr;
        const float* v_dyn = nullptr;
        if (!pb.is_swa) {
            if (!linear_gpu(pb.attn_k_conv_proj, d_in_[1], d_k_dyn_, n_tokens, err, stream) ||
                !linear_gpu(pb.attn_v_conv_proj, d_in_[2], d_v_dyn_, n_tokens, err, stream)) {
                return false;
            }
            k_dyn = d_k_dyn_;
            v_dyn = d_v_dyn_;
        }

        float* ring = conv_rings_[(size_t) v.cache_slot];
        const kernels::InklingKvSlot& kvs = kv_slots_[(size_t) v.cache_slot];
        kernels::inkling_attn_prep_and_store(
            d_q_, d_k_, d_v_, d_r_, static_cast<const float*>(pb.attn_q_clip.dev),
            static_cast<const float*>(pb.attn_rel_clip.dev), ring, ring_ch,
            static_cast<const float*>(pb.attn_k_conv.dev), static_cast<const float*>(pb.attn_v_conv.dev), k_dyn,
            v_dyn, kvs, d_pos_, n_tokens, attn_cfg_, stream);

        kernels::inkling_attn_forward(
            d_q_, d_r_, static_cast<const float*>(pb.attn_rel_bias.dev), d_sinks_, d_gate_, kvs, d_pos_,
            d_attn_scratch_, split_chunks_, d_attn_out_, n_tokens, attn_cfg_, stream);

        if (!linear_gpu(pb.attn_output, d_attn_out_, d_proj_, n_tokens, err, stream)) return false;
        kernels::inkling_shortconv(ring, d_proj_, static_cast<const float*>(pb.attn_post_conv.dev), nullptr, d_cur_,
                                   n_tokens, (int) n_embd, ring_ch, (int) (2 * kv_dim), (int) geom_.head_dim,
                                   stream);

        // Block residual stack / residual add
        if ((v.physical % geom_.attn_res_block_size) == 0) {
            if (next_block_buf >= d_block_bufs_.size()) {
                err = "inkling_session: exceeded block residual buffer capacity";
                return false;
            }
            if (!copy_d2d(d_block_bufs_[next_block_buf], d_inpSA_, cur_bytes, err, stream)) return false;
            blocks_ptrs.push_back(d_block_bufs_[next_block_buf]);
            ++next_block_buf;
        } else {
            kernels::add_inplace(d_cur_, d_inpSA_, (int64_t) n_tokens * n_embd, stream);
        }

        if (!copy_d2d(d_ffn_inp_, d_cur_, cur_bytes, err, stream)) return false;

        // FFN mix + loop control + norm + router + CPU experts + post-conv + residual
        {
            std::vector<const float*> ffn_states = blocks_ptrs;
            ffn_states.push_back(d_ffn_inp_);
            if (!upload_and_mix(ffn_states, pb.ffn_res_query, d_cur_, 1)) return false;
        }
        if (v.message) {
            const size_t msg_stride = (size_t) n_tokens * (size_t) n_embd;
            kernels::inkling_loop_control(
                d_cur_, d_messages_ + 3 * msg_stride, static_cast<const float*>(pb.loop_ctrl_down[3].dev),
                static_cast<const float*>(pb.loop_ctrl_gain[3].dev),
                static_cast<const float*>(pb.loop_ctrl_forget[3].dev), d_cur_, d_ctrl_g_, n_tokens,
                (int) n_embd, (int) geom_.loop_gate_rank, geom_.rms_eps, stream);
        }
        kernels::rms_norm_weighted(d_cur_, static_cast<const float*>(pb.ffn_norm.dev), n_tokens, n_embd,
                                   geom_.rms_eps, stream);

        kernels::inkling_router_top8_gemv(
            static_cast<const float*>(pb.ffn_gate_inp.dev), static_cast<const float*>(pb.exp_probs_b.dev), d_cur_,
            d_router_ids_, d_router_w_, d_router_logits_, n_tokens, (int) n_embd, (int) geom_.n_expert,
            (int) geom_.expert_used_count, 1e-20f, geom_.expert_weights_scale, stream);

        const size_t k_cnt = (size_t) n_tokens * (size_t) geom_.expert_used_count;
        if (!copy_d2h(h_rids_.data(), d_router_ids_, k_cnt * sizeof(int32_t), err, stream) ||
            !copy_d2h(h_rw_.data(), d_router_w_, k_cnt * sizeof(float), err, stream) ||
            !copy_d2h(h_moe_in_.data(), d_cur_, cur_bytes, err, stream)) {
            return false;
        }
        const cudaError_t se = stream ? cudaStreamSynchronize((cudaStream_t) stream) : cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            err = std::string("inkling_session: D2H sync failed: ") + cudaGetErrorString(se);
            return false;
        }

        if (!eval_moe(pb, v.physical, n_tokens, err)) return false;
        if (!copy_h2d(d_moe_out_, h_moe_out_.data(), cur_bytes, err, stream)) return false;

        kernels::inkling_shortconv(ring, d_moe_out_, static_cast<const float*>(pb.ffn_post_conv.dev), nullptr, d_cur_,
                                   n_tokens, (int) n_embd, ring_ch, (int) (2 * kv_dim + n_embd),
                                   (int) geom_.head_dim, stream);
        kernels::add_inplace(d_cur_, d_ffn_inp_, (int64_t) n_tokens * n_embd, stream);
    }

    // 3. Output mix + norm + head + softcap(30.0) + unpadded slice
    {
        std::vector<const float*> out_states = blocks_ptrs;
        out_states.push_back(d_cur_);
        if (!upload_and_mix(out_states, output_res_query_, d_in_[0], 1)) return false;
    }
    kernels::rms_norm_weighted(d_in_[0], static_cast<const float*>(output_norm_.dev), n_tokens, n_embd,
                               geom_.rms_eps, stream);
    if (!linear_gpu(output_, d_in_[0], d_logits_padded_, n_tokens, err, stream)) return false;
    kernels::inkling_logit_softcap(d_logits_padded_, (int64_t) n_tokens * geom_.vocab_padded,
                                   geom_.final_logit_softcap, stream);

    const size_t pad_bytes = (size_t) n_tokens * (size_t) geom_.vocab_padded * sizeof(float);
    if (!copy_d2h(h_logits_full_.data(), d_logits_padded_, pad_bytes, err, stream)) return false;
    const cudaError_t se = stream ? cudaStreamSynchronize((cudaStream_t) stream) : cudaDeviceSynchronize();
    if (se != cudaSuccess) {
        err = std::string("inkling_session: output D2H sync failed: ") + cudaGetErrorString(se);
        return false;
    }

    logits_out.resize((size_t) n_tokens * (size_t) geom_.vocab_unpadded);
    for (int t = 0; t < n_tokens; ++t) {
        std::memcpy(logits_out.data() + (size_t) t * (size_t) geom_.vocab_unpadded,
                    h_logits_full_.data() + (size_t) t * (size_t) geom_.vocab_padded,
                    (size_t) geom_.vocab_unpadded * sizeof(float));
    }
    return true;
}

}  // namespace strata::core
