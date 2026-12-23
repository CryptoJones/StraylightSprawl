// src/core/inkling_session.cpp - Single-GPU (CUDA0) Inkling 2 Mini decode/session driver.
#include "strata/core/inkling_session.hpp"

#include "../prefill/inkling_experts.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/inkling_ops.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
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

const std::array<float, 65536>& fp16_lut() {
    static const std::array<float, 65536> lut = [] {
        std::array<float, 65536> t{};
        for (uint32_t i = 0; i < 65536; ++i) t[i] = strata::fp16_to_fp32((uint16_t) i);
        return t;
    }();
    return lut;
}

const std::array<float, 256>& ue4m3_lut() {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) t[i] = ue4m3_to_fp32((uint8_t) i);
        return t;
    }();
    return lut;
}

void dot_q8_0_row_multi(const uint8_t* row_bytes, int64_t cols, const float* const* x_ptrs, int cnt,
                        const float* fp16_table, double* out) {
    const int64_t nb = cols / 32;
    for (int m = 0; m < cnt; ++m) out[m] = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_bytes + (size_t) b * 34u;
        const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = fp16_table[d_bits];
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const int64_t base = b * 32;
        for (int m = 0; m < cnt; ++m) {
            const float* xp = x_ptrs[m] + base;
            double s = 0.0;
            for (int j = 0; j < 32; ++j) s += (double) xp[j] * (double) ((float) qs[j] * d);
            out[m] += s;
        }
    }
}

void dot_nvfp4_row_multi(const uint8_t* row_bytes, int64_t cols, const float* const* x_ptrs, int cnt,
                         const float* u_table, double* out) {
    static constexpr float kFp4[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
    };
    const int64_t nb = cols / 64;
    for (int m = 0; m < cnt; ++m) out[m] = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_bytes + (size_t) b * 36u;
        const uint8_t* qs = blk + 4;
        for (int s = 0; s < 4; ++s) {
            const float d = u_table[blk[s]];
            const uint8_t* sq = qs + s * 8;
            const int64_t off = b * 64 + s * 16;
            for (int m = 0; m < cnt; ++m) {
                const float* xp = x_ptrs[m] + off;
                double sum = 0.0;
                for (int j = 0; j < 8; ++j) {
                    sum += (double) xp[j] * (double) (kFp4[sq[j] & 0x0Fu] * d);
                    sum += (double) xp[j + 8] * (double) (kFp4[sq[j] >> 4] * d);
                }
                out[m] += sum;
            }
        }
    }
}

}  // namespace

struct InklingSession::CpuPool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    bool stop = false;
    std::function<void(int)> task;
    int next = 0;
    int total = 0;
    int active = 0;
    uint64_t gen = 0;

    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv.notify_all();
        for (std::thread& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void ensure_started() {
        if (!workers.empty()) return;
        const unsigned hw = std::thread::hardware_concurrency();
        const int n = std::clamp<int>(hw > 0 ? (int) (hw / 2) : 4, 2, 8);
        workers.reserve((size_t) n);
        for (int i = 0; i < n; ++i) {
            workers.emplace_back([this] {
                uint64_t my_gen = 0;
                for (;;) {
                    int idx = -1;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop || (gen != my_gen && next < total); });
                        if (stop) return;
                        if (gen != my_gen && next >= total) {
                            my_gen = gen;
                            continue;
                        }
                        idx = next++;
                        ++active;
                    }
                    task(idx);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        --active;
                        if (active == 0 && next >= total) done_cv.notify_one();
                    }
                }
            });
        }
    }

    void run(int count, const std::function<void(int)>& fn) {
        if (count <= 0) return;
        if (count == 1) {
            fn(0);
            return;
        }
        ensure_started();
        {
            std::lock_guard<std::mutex> lk(mu);
            task = fn;
            next = 0;
            total = count;
            ++gen;
        }
        cv.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return next >= total && active == 0; });
        task = nullptr;
    }
};

InklingSession::InklingSession() = default;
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
    cpu_pool_.reset();
    foreign_.reset();
    primary_cache_.close();
    primary_active_ = false;
    adapt_every_ = 0;
    adapt_swaps_ = 64;
    adapt_decay_ = 0.7f;
    adapt_min_gain_ = 1.5f;
    forward_calls_ = 0;
    primary_resident_count_ = 0;
    primary_swaps_ = 0;
    primary_res_.clear();
    block_slot_bytes_.clear();
    layer_free_slots_.clear();
    layer_resident_experts_.clear();
    layer_slot_quotas_.clear();
    layer_slot_starts_.clear();
    expert_heat_.clear();
    primary_profile_.clear();
    if (h_stage_blob_ != nullptr) {
        (void) cudaFreeHost(h_stage_blob_);
        h_stage_blob_ = nullptr;
        h_stage_blob_bytes_ = 0;
    }
    primary_expert_evals_ = 0;
    helper_expert_evals_ = 0;
    cpu_expert_evals_ = 0;
    ms_dense_attn_ = ms_moe_primary_ = ms_moe_helper_ = ms_moe_cpu_ = ms_head_ = 0.0;
    h_helper_rows_.clear();
    h_helper_sum_.clear();
    h_skip_mask_.clear();
    h_mix_states_.clear();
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
    d_primary_hidden_ = d_primary_out_rows_ = d_moe_extra_ = nullptr;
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

bool InklingSession::build_expert_blob_into(int32_t phys_block, int32_t expert, uint8_t* dst, size_t dst_bytes,
                                          std::string& err) const {
    if (phys_block < 0 || phys_block >= geom_.n_phys || expert < 0 || expert >= geom_.n_expert) {
        err = "inkling_session: out-of-range expert coordinate";
        return false;
    }
    const PhysBlockWeights& pb = blocks_[(size_t) phys_block];
    size_t gu_row = 0, dn_row = 0;
    if (!row_byte_size(pb.ffn_gate_up_exps->type, geom_.n_embd, gu_row, err) ||
        !row_byte_size(pb.ffn_down_exps->type, geom_.n_ff, dn_row, err)) {
        return false;
    }
    const size_t gu_bytes = (size_t) (2 * geom_.n_ff) * gu_row;
    const size_t dn_bytes = (size_t) geom_.n_embd * dn_row;
    const size_t need = gu_bytes + dn_bytes + 2 * sizeof(float);
    if (dst == nullptr || dst_bytes < need) {
        err = "inkling_session: expert blob destination buffer too small";
        return false;
    }
    const uint8_t* gu_ptr = gguf_->tensor_data(*pb.ffn_gate_up_exps) + (size_t) expert * gu_bytes;
    const uint8_t* dn_ptr = gguf_->tensor_data(*pb.ffn_down_exps) + (size_t) expert * dn_bytes;
    const float* gs_arr = pb.ffn_gate_up_exps_scale
                              ? reinterpret_cast<const float*>(gguf_->tensor_data(*pb.ffn_gate_up_exps_scale))
                              : nullptr;
    const float* ds_arr = pb.ffn_down_exps_scale
                              ? reinterpret_cast<const float*>(gguf_->tensor_data(*pb.ffn_down_exps_scale))
                              : nullptr;
    const float scales[2] = {gs_arr ? gs_arr[expert] : 1.0f, ds_arr ? ds_arr[expert] : 1.0f};
    std::memcpy(dst, gu_ptr, gu_bytes);
    std::memcpy(dst + gu_bytes, dn_ptr, dn_bytes);
    std::memcpy(dst + gu_bytes + dn_bytes, scales, sizeof scales);
    return true;
}

bool InklingSession::build_expert_blob(int32_t phys_block, int32_t expert, std::vector<uint8_t>& dst,
                                       std::string& err) const {
    if (phys_block < 0 || phys_block >= geom_.n_phys) {
        err = "inkling_session: out-of-range physical block";
        return false;
    }
    const PhysBlockWeights& pb = blocks_[(size_t) phys_block];
    size_t gu_row = 0, dn_row = 0;
    if (!row_byte_size(pb.ffn_gate_up_exps->type, geom_.n_embd, gu_row, err) ||
        !row_byte_size(pb.ffn_down_exps->type, geom_.n_ff, dn_row, err)) {
        return false;
    }
    const size_t need = (size_t) (2 * geom_.n_ff) * gu_row + (size_t) geom_.n_embd * dn_row + 2 * sizeof(float);
    dst.resize(need);
    return build_expert_blob_into(phys_block, expert, dst.data(), dst.size(), err);
}

bool InklingSession::admit_primary_expert(int32_t phys_block, int32_t expert, void* stream, std::string& err) {
    if (!primary_active_ || phys_block < 0 || phys_block >= geom_.n_phys || expert < 0 || expert >= geom_.n_expert) {
        return true;
    }
    const size_t coord = (size_t) phys_block * (size_t) geom_.n_expert + (size_t) expert;
    if (primary_res_[coord] >= 0 || layer_free_slots_[(size_t) phys_block].empty()) return true;

    const int64_t bytes = block_slot_bytes_[(size_t) phys_block];
    if (bytes <= 0 || (size_t) bytes > h_stage_blob_bytes_ || h_stage_blob_ == nullptr) {
        err = "inkling_session: invalid primary staging blob buffer";
        return false;
    }
    if (!build_expert_blob_into(phys_block, expert, h_stage_blob_, (size_t) bytes, err)) return false;

    const int32_t slot = layer_free_slots_[(size_t) phys_block].back();
    layer_free_slots_[(size_t) phys_block].pop_back();
    if (!primary_cache_.fill_slot(slot, h_stage_blob_, stream, err, bytes)) return false;
    if (stream != nullptr) {
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("inkling_session: primary admit sync failed: ") + cudaGetErrorString(se);
            return false;
        }
    }
    primary_res_[coord] = slot;
    layer_resident_experts_[(size_t) phys_block].push_back(expert);
    ++primary_resident_count_;
    if (foreign_ != nullptr) foreign_->set_primary_slot(phys_block, expert, slot);
    return true;
}

bool InklingSession::adapt_primary_cache(void* stream, std::string& err) {
    if (!primary_active_ || adapt_swaps_ <= 0) return true;
    struct Swap {
        float gain;
        int32_t layer;
        int32_t in_exp;
        int32_t out_exp;
    };
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cands, victims;
    const int64_t ne = geom_.n_expert;

    for (int32_t b = 0; b < (int32_t) geom_.n_phys; ++b) {
        if (!layer_free_slots_[(size_t) b].empty() || layer_resident_experts_[(size_t) b].empty()) continue;
        cands.clear();
        victims.clear();
        const size_t base = (size_t) b * (size_t) ne;
        for (int32_t e = 0; e < (int32_t) ne; ++e) {
            const float u = expert_heat_[base + (size_t) e];
            if (primary_res_[base + (size_t) e] >= 0) victims.emplace_back(u, e);
            else if (u >= 2.0f) cands.emplace_back(u, e);
        }
        const size_t n = std::min(cands.size(), victims.size());
        if (n == 0) continue;
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::partial_sort(victims.begin(), victims.begin() + (ptrdiff_t) n, victims.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < n; ++i) {
            if (cands[i].first < victims[i].first + adapt_min_gain_) break;
            swaps.push_back(Swap{cands[i].first - victims[i].first, b, cands[i].second, victims[i].second});
        }
    }

    if (!swaps.empty()) {
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        if ((int) swaps.size() > adapt_swaps_) swaps.resize((size_t) adapt_swaps_);
        for (const Swap& s : swaps) {
            const int64_t bytes = block_slot_bytes_[(size_t) s.layer];
            if (!build_expert_blob_into(s.layer, s.in_exp, h_stage_blob_, (size_t) bytes, err)) return false;
            const size_t base = (size_t) s.layer * (size_t) ne;
            const int32_t slot = primary_res_[base + (size_t) s.out_exp];
            if (slot < 0) continue;
            if (!primary_cache_.fill_slot(slot, h_stage_blob_, stream, err, bytes)) return false;
            if (stream != nullptr) {
                const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
                if (se != cudaSuccess) {
                    err = std::string("inkling_session: adaptive swap sync failed: ") + cudaGetErrorString(se);
                    return false;
                }
            }
            primary_res_[base + (size_t) s.out_exp] = -1;
            primary_res_[base + (size_t) s.in_exp] = slot;
            auto& res_list = layer_resident_experts_[(size_t) s.layer];
            for (int32_t& re : res_list) {
                if (re == s.out_exp) {
                    re = s.in_exp;
                    break;
                }
            }
            if (foreign_ != nullptr) {
                foreign_->set_primary_slot(s.layer, s.out_exp, -1);
                foreign_->set_primary_slot(s.layer, s.in_exp, slot);
            }
            ++primary_swaps_;
        }
    }

    for (float& h : expert_heat_) h *= adapt_decay_;
    return true;
}

bool InklingSession::eval_moe_cpu(const PhysBlockWeights& pb, int n_tokens, const std::vector<uint8_t>& skip_mask,
                                  std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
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

    struct CpuGroup {
        int32_t expert = 0;
        std::vector<int32_t> entries;
    };
    std::vector<CpuGroup> groups;
    const int total_entries = n_tokens * k;
    int64_t total_cpu = 0;
    for (int idx = 0; idx < total_entries; ++idx) {
        if (skip_mask[(size_t) idx] != 0) continue;
        const int32_t e = h_rids_[(size_t) idx];
        if (e < 0 || e >= n_expert) {
            err = "inkling_session: routed expert index out of range";
            return false;
        }
        ++total_cpu;
        int found = -1;
        for (size_t g = 0; g < groups.size(); ++g) {
            if (groups[g].expert == e) {
                found = (int) g;
                break;
            }
        }
        if (found < 0) {
            found = (int) groups.size();
            groups.push_back(CpuGroup{e, {}});
        }
        groups[(size_t) found].entries.push_back(idx);
    }
    if (groups.empty()) return true;

    const float* f16_table = fp16_lut().data();
    const float* u_table = ue4m3_lut().data();
    std::string worker_err;
    std::mutex err_mu;
    if (!cpu_pool_) cpu_pool_ = std::make_unique<CpuPool>();

    cpu_pool_->run((int) groups.size(), [&](int gi) {
        const CpuGroup& grp = groups[(size_t) gi];
        const int cnt = (int) grp.entries.size();
        const int e = grp.expert;
        const float gs = gu_scales ? gu_scales[e] : 1.0f;
        const float ds = dn_scales ? dn_scales[e] : 1.0f;
        const uint8_t* gu_exp = gu_base + (size_t) e * (size_t) (2 * n_ff) * gu_row_bytes;
        const uint8_t* dn_exp = dn_base + (size_t) e * (size_t) n_embd * dn_row_bytes;

        std::vector<const float*> x_ptrs((size_t) cnt);
        std::vector<float> hidden((size_t) cnt * (size_t) n_ff);
        std::vector<const float*> h_ptrs((size_t) cnt);
        for (int m = 0; m < cnt; ++m) {
            const int tok = grp.entries[(size_t) m] / k;
            x_ptrs[(size_t) m] = h_moe_in_.data() + (size_t) tok * (size_t) n_embd;
            h_ptrs[(size_t) m] = hidden.data() + (size_t) m * (size_t) n_ff;
        }

        std::vector<double> dg((size_t) cnt), du((size_t) cnt), dd((size_t) cnt);
        std::vector<float> tmp_w;

        for (int64_t i = 0; i < n_ff; ++i) {
            const uint8_t* g_row = gu_exp + (size_t) i * gu_row_bytes;
            const uint8_t* u_row = gu_exp + (size_t) (n_ff + i) * gu_row_bytes;
            if (gu_ti->type == kTypeQ8_0) {
                dot_q8_0_row_multi(g_row, n_embd, x_ptrs.data(), cnt, f16_table, dg.data());
                dot_q8_0_row_multi(u_row, n_embd, x_ptrs.data(), cnt, f16_table, du.data());
            } else if (gu_ti->type == kTypeNVFP4) {
                dot_nvfp4_row_multi(g_row, n_embd, x_ptrs.data(), cnt, u_table, dg.data());
                dot_nvfp4_row_multi(u_row, n_embd, x_ptrs.data(), cnt, u_table, du.data());
            } else {
                if ((int64_t) tmp_w.size() < n_embd) tmp_w.resize((size_t) n_embd);
                std::string lerr;
                if (!dequantize_row_host(g_row, gu_ti->type, n_embd, tmp_w.data(), lerr)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (worker_err.empty()) worker_err = lerr;
                    return;
                }
                for (int m = 0; m < cnt; ++m) {
                    double s = 0.0;
                    for (int64_t c = 0; c < n_embd; ++c) s += (double) x_ptrs[(size_t) m][c] * (double) tmp_w[(size_t) c];
                    dg[(size_t) m] = s;
                }
                if (!dequantize_row_host(u_row, gu_ti->type, n_embd, tmp_w.data(), lerr)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (worker_err.empty()) worker_err = lerr;
                    return;
                }
                for (int m = 0; m < cnt; ++m) {
                    double s = 0.0;
                    for (int64_t c = 0; c < n_embd; ++c) s += (double) x_ptrs[(size_t) m][c] * (double) tmp_w[(size_t) c];
                    du[(size_t) m] = s;
                }
            }
            for (int m = 0; m < cnt; ++m) {
                hidden[(size_t) m * (size_t) n_ff + (size_t) i] =
                    situ_scalar((float) dg[(size_t) m] * gs, (float) du[(size_t) m] * gs, geom_.situ_beta,
                                geom_.situ_linear_beta);
            }
        }

        for (int64_t o = 0; o < n_embd; ++o) {
            const uint8_t* d_row = dn_exp + (size_t) o * dn_row_bytes;
            if (dn_ti->type == kTypeQ8_0) {
                dot_q8_0_row_multi(d_row, n_ff, h_ptrs.data(), cnt, f16_table, dd.data());
            } else if (dn_ti->type == kTypeNVFP4) {
                dot_nvfp4_row_multi(d_row, n_ff, h_ptrs.data(), cnt, u_table, dd.data());
            } else {
                if ((int64_t) tmp_w.size() < n_ff) tmp_w.resize((size_t) n_ff);
                std::string lerr;
                if (!dequantize_row_host(d_row, dn_ti->type, n_ff, tmp_w.data(), lerr)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (worker_err.empty()) worker_err = lerr;
                    return;
                }
                for (int m = 0; m < cnt; ++m) {
                    double s = 0.0;
                    for (int64_t i = 0; i < n_ff; ++i) s += (double) h_ptrs[(size_t) m][i] * (double) tmp_w[(size_t) i];
                    dd[(size_t) m] = s;
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const int idx = grp.entries[(size_t) m];
                h_helper_rows_[(size_t) idx * (size_t) n_embd + (size_t) o] = (float) dd[(size_t) m] * ds;
            }
        }
    });

    if (!worker_err.empty()) {
        err = worker_err;
        return false;
    }
    cpu_expert_evals_ += total_cpu;
    ms_moe_cpu_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool InklingSession::eval_moe(const PhysBlockWeights& pb, int32_t phys_block, int n_tokens, void* stream,
                              std::string& err, bool moe_in_staged) {
    const int64_t n_embd = geom_.n_embd;
    const int k = (int) geom_.expert_used_count;
    const int total_entries = n_tokens * k;
    const size_t cur_bytes = (size_t) n_tokens * (size_t) n_embd * sizeof(float);

    if (primary_active_) {
        const size_t base = (size_t) phys_block * (size_t) geom_.n_expert;
        for (int idx = 0; idx < total_entries; ++idx) {
            const int32_t e = h_rids_[(size_t) idx];
            if (e >= 0 && e < geom_.n_expert) {
                expert_heat_[base + (size_t) e] += 1.0f;
                if (!layer_free_slots_[(size_t) phys_block].empty() && primary_res_[base + (size_t) e] < 0) {
                    if (!admit_primary_expert(phys_block, e, stream, err)) return false;
                }
            }
        }
    }

    if (h_skip_mask_.size() < (size_t) total_entries) h_skip_mask_.resize((size_t) total_entries);
    bool has_primary = false;
    bool has_non_primary = false;
    for (int idx = 0; idx < total_entries; ++idx) {
        const int32_t e = h_rids_[(size_t) idx];
        const bool on_primary = primary_active_ && e >= 0 && e < geom_.n_expert &&
                                primary_res_[(size_t) phys_block * (size_t) geom_.n_expert + (size_t) e] >= 0;
        h_skip_mask_[(size_t) idx] = on_primary ? 1 : 0;
        if (on_primary) has_primary = true;
        else has_non_primary = true;
    }

    InklingPrimaryBatch batch{};
    // Without a helper, the host activation is needed only for CPU-computed experts.  With a helper the caller
    // staged it beside the router payload, under the router's single stream sync.
    bool need_cpu = false;
    if (has_non_primary && foreign_ == nullptr)
        for (int idx = 0; idx < total_entries; ++idx)
            if (h_skip_mask_[(size_t) idx] == 0) { need_cpu = true; break; }
    auto build_primary_batch = [&]() -> bool {
        batch = InklingPrimaryBatch{};
        batch.n_tokens = n_tokens;
        batch.k = k;
        batch.n_embd = (int32_t) n_embd;
        batch.n_ff = (int32_t) geom_.n_ff;
        batch.gu_type = pb.ffn_gate_up_exps->type;
        batch.d_type = pb.ffn_down_exps->type;
        batch.situ_beta = geom_.situ_beta;
        batch.situ_linear_beta = geom_.situ_linear_beta;

        int32_t group_experts[kInklingPrimaryMaxEntries];
        std::vector<int32_t> group_entries[kInklingPrimaryMaxEntries];
        for (int idx = 0; idx < total_entries; ++idx) {
            batch.weights[idx] = h_rw_[(size_t) idx];
            batch.entry_mask[idx] = h_skip_mask_[(size_t) idx];
            if (h_skip_mask_[(size_t) idx] == 0) continue;
            const int32_t e = h_rids_[(size_t) idx];
            int g = -1;
            for (int gi = 0; gi < batch.n_groups; ++gi) {
                if (group_experts[gi] == e) {
                    g = gi;
                    break;
                }
            }
            if (g < 0) {
                if (batch.n_groups >= kInklingPrimaryMaxEntries) {
                    err = "inkling_session: primary expert group limit exceeded";
                    return false;
                }
                g = batch.n_groups++;
                group_experts[g] = e;
                const int32_t slot = primary_res_[(size_t) phys_block * (size_t) geom_.n_expert + (size_t) e];
                batch.blob_ptrs[g] = primary_cache_.device_slot(slot);
                if (batch.blob_ptrs[g] == nullptr) {
                    err = "inkling_session: primary slot has no device blob";
                    return false;
                }
            }
            group_entries[g].push_back(idx);
        }

        int32_t off = 0;
        for (int g = 0; g < batch.n_groups; ++g) {
            batch.start[g] = off;
            for (int32_t idx : group_entries[g]) {
                batch.tok[off] = idx / k;
                batch.out_slot[off] = idx;
                ++off;
            }
        }
        batch.start[batch.n_groups] = off;
        batch.n_entries = off;
        return batch.n_entries > 0;
    };

    // Misses take a helper/CPU path. Hot hits project on CUDA0 in parallel with that roundtrip, then the
    // reduction adds the helper partial once it is back on the device.
    bool began_helper = false;
    bool helper_layer = false;
    std::vector<uint8_t> cpu_skip;
    if (has_non_primary) {
        if (!moe_in_staged && need_cpu) {
            if (!copy_d2h(h_moe_in_.data(), d_cur_, cur_bytes, err, stream)) return false;
            const cudaError_t se = stream ? cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) : cudaDeviceSynchronize();
            if (se != cudaSuccess) {
                err = std::string("inkling_session: D2H activation sync failed: ") + cudaGetErrorString(se);
                return false;
            }
        }
        std::fill(h_moe_out_.begin(), h_moe_out_.begin() + (size_t) n_tokens * (size_t) n_embd, 0.0f);

        if (foreign_ != nullptr) {
            // A worker that can reduce takes the window's routing weights and returns one row per token
            // instead of one per routed expert (the Thunderbolt link carries ~1/k the bytes).
            if (foreign_->supports_reduce()) foreign_->set_reduce_weights(h_rw_.data());
            const auto h0 = std::chrono::steady_clock::now();
            if (!foreign_->begin(phys_block, h_moe_in_.data(), h_rids_.data(), n_tokens, k, nullptr,
                                 primary_res_.empty() ? nullptr : primary_res_.data(), err)) {
                return false;
            }
            ms_moe_helper_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h0).count();
            began_helper = true;
            helper_layer = foreign_->table().layer_present(phys_block);
        }

        cpu_skip.assign((size_t) total_entries, 0);
        for (int idx = 0; idx < total_entries; ++idx) {
            const bool owned_by_primary = h_skip_mask_[(size_t) idx] != 0;
            const bool owned_by_helper = helper_layer && foreign_->owns(idx);
            cpu_skip[(size_t) idx] = (owned_by_primary || owned_by_helper) ? 1 : 0;
            if (!cpu_skip[(size_t) idx]) need_cpu = true;
        }
    }

    auto abandon_helper = [&]() {
        if (!began_helper) return;
        std::string ignore;
        (void) foreign_->finish(h_helper_rows_.data(), ignore);
        began_helper = false;
    };

    const auto p0 = std::chrono::steady_clock::now();
    if (has_primary) {
        if (!build_primary_batch()) {
            abandon_helper();
            return false;
        }
        if (!launch_inkling_primary_experts(batch, d_cur_, d_primary_hidden_, d_primary_out_rows_, nullptr, d_moe_out_,
                                            stream, err, InklingPrimaryPhase::Project)) {
            abandon_helper();
            return false;
        }
    }

    if (has_non_primary) {
        if (need_cpu && !eval_moe_cpu(pb, n_tokens, cpu_skip, err)) return false;
        // A reducing worker returns n_tokens weighted rows (already scaled by the routing weights) instead of
        // one row per routed expert; CPU rows still arrive per-entry in h_helper_rows_.
        const bool helper_reduced = began_helper && foreign_->reduced_launch();
        if (began_helper) {
            const auto h1 = std::chrono::steady_clock::now();
            float* dst = helper_reduced ? h_helper_sum_.data() : h_helper_rows_.data();
            if (!foreign_->finish(dst, err)) return false;
            ms_moe_helper_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h1).count();
        }

        for (int t = 0; t < n_tokens; ++t) {
            float* y_t = h_moe_out_.data() + (size_t) t * (size_t) n_embd;
            if (helper_reduced) {
                const float* row = h_helper_sum_.data() + (size_t) t * (size_t) n_embd;
                for (int64_t o = 0; o < n_embd; ++o) y_t[o] += row[o];
            }
            for (int r = 0; r < k; ++r) {
                const int idx = t * k + r;
                if (h_skip_mask_[(size_t) idx] != 0) continue;
                const bool owned_by_helper = helper_layer && foreign_->owns(idx);
                if (owned_by_helper) ++helper_expert_evals_;
                if (helper_reduced && owned_by_helper) continue;  // already weighted into the reduced row
                const float w = h_rw_[(size_t) idx];
                const float* row = h_helper_rows_.data() + (size_t) idx * (size_t) n_embd;
                for (int64_t o = 0; o < n_embd; ++o) y_t[o] += w * row[o];
            }
        }

        float* dst = has_primary ? d_moe_extra_ : d_moe_out_;
        if (!copy_h2d(dst, h_moe_out_.data(), cur_bytes, err, stream)) return false;
    }

    if (has_primary) {
        if (!launch_inkling_primary_experts(batch, d_cur_, d_primary_hidden_, d_primary_out_rows_,
                                            has_non_primary ? d_moe_extra_ : nullptr, d_moe_out_, stream, err,
                                            InklingPrimaryPhase::Reduce)) {
            return false;
        }
        if (stream != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            if (se != cudaSuccess) {
                err = std::string("inkling_session: primary kernel sync failed: ") + cudaGetErrorString(se);
                return false;
            }
        }
        primary_expert_evals_ += batch.n_entries;
        ms_moe_primary_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
    }

    return true;
}

bool InklingSession::open(const std::string& gguf_path, int64_t max_context, int64_t swa_kv_cap, bool kv_q8,
                          std::string& err, int max_batch) {
    return open(gguf_path, max_context, swa_kv_cap, kv_q8, err, max_batch, nullptr, nullptr);
}

bool InklingSession::open(const std::string& gguf_path, int64_t max_context, int64_t swa_kv_cap, bool kv_q8,
                          std::string& err, int max_batch, const InklingHelperConfig* helper) {
    return open(gguf_path, max_context, swa_kv_cap, kv_q8, err, max_batch, helper, nullptr);
}

bool InklingSession::open(const std::string& gguf_path, int64_t max_context, int64_t swa_kv_cap, bool kv_q8,
                          std::string& err, int max_batch, const InklingHelperConfig* helper,
                          const InklingPrimaryConfig* primary) {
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

        // Stratified admission: spread experts across all blocks for partial coverage
        // instead of filling early blocks completely and leaving later blocks empty.
        uint64_t planned_bytes = 0;
        const bool capped = helper->max_slots > 0;

        // First pass: set up layout types for all blocks
        for (int64_t b = 0; b < g.n_phys; ++b) {
            const PhysBlockWeights& pb = blocks_[(size_t) b];
            cl.gu_types[(size_t) b] = (int32_t) pb.ffn_gate_up_exps->type;
            cl.d_types[(size_t) b] = (int32_t) pb.ffn_down_exps->type;
        }

        // Second pass: round-robin admission — one expert per block per pass
        for (int64_t e = 0; e < g.n_expert; ++e) {
            for (int64_t b = 0; b < g.n_phys; ++b) {
                if (capped && (int64_t) slot_specs.size() >= helper->max_slots) break;
                if (block_slot_bytes[(size_t) b] == 0) continue;  // Unsupported type

                const uint64_t aligned_slot = ((uint64_t) block_slot_bytes[(size_t) b] + 255u) / 256u * 256u;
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
    h_helper_rows_.resize((size_t) max_batch_ * (size_t) g.expert_used_count * (size_t) g.n_embd);
    h_helper_sum_.resize(tok_embd_elems);
    h_skip_mask_.resize((size_t) max_batch_ * (size_t) g.expert_used_count);
    h_logits_full_.resize((size_t) max_batch_ * (size_t) g.vocab_padded);

    cudaStream_t created_stream = nullptr;
    if (const cudaError_t e = cudaStreamCreateWithFlags(&created_stream, cudaStreamNonBlocking); e != cudaSuccess) {
        err = std::string("inkling_session: failed creating CUDA stream: ") + cudaGetErrorString(e);
        close();
        return false;
    }
    own_stream_ = created_stream;

    // Optional CUDA0 primary expert cache (allocated after dense/KV/scratch so free VRAM is accurate).
    if (primary != nullptr && primary->max_slots != 0) {
        block_slot_bytes_.assign((size_t) g.n_phys, 0);
        std::vector<uint8_t> block_eligible((size_t) g.n_phys, 0);
        int64_t max_slot_bytes = 0;
        for (int64_t b = 0; b < g.n_phys; ++b) {
            const PhysBlockWeights& pb = blocks_[(size_t) b];
            const uint32_t gt = pb.ffn_gate_up_exps->type;
            const uint32_t dt = pb.ffn_down_exps->type;
            if (!inkling_primary_types_supported(gt, dt, g.n_embd, g.n_ff)) continue;
            const bool is_nvfp4 = (gt == kTypeNVFP4 && dt == kTypeNVFP4);
            if (!is_nvfp4 && !primary->include_q8_0 && foreign_ != nullptr) continue;
            size_t gu_row = 0, dn_row = 0;
            if (!row_byte_size(gt, g.n_embd, gu_row, err) || !row_byte_size(dt, g.n_ff, dn_row, err)) {
                close();
                return false;
            }
            const int64_t sb =
                (int64_t) ((size_t) (2 * g.n_ff) * gu_row + (size_t) g.n_embd * dn_row + 2 * sizeof(float));
            block_slot_bytes_[(size_t) b] = sb;
            block_eligible[(size_t) b] = 1;
            max_slot_bytes = std::max(max_slot_bytes, sb);
        }

        const size_t free_b = device_free_bytes();
        const uint64_t reserve = (uint64_t) std::max(128, primary->reserve_mib) << 20;
        const size_t scratch_reserve =
            (size_t) kInklingPrimaryMaxEntries * ((size_t) g.n_ff + (size_t) g.n_embd) * sizeof(float) +
            (size_t) max_batch_ * (size_t) g.n_embd * sizeof(float);
        const uint64_t budget =
            free_b > reserve + scratch_reserve ? (uint64_t) (free_b - reserve - scratch_reserve) : 0;
        const int64_t slot_cap = primary->max_slots > 0 ? (int64_t) primary->max_slots : INT64_MAX;

        std::vector<int64_t> quotas((size_t) g.n_phys, 0);
        uint64_t used_bytes = 0;
        int64_t total_slots = 0;

        auto assign_tier = [&](const std::vector<int32_t>& tier_blocks) {
            if (tier_blocks.empty()) return;
            bool progressed = true;
            while (progressed && total_slots < slot_cap) {
                progressed = false;
                for (int32_t b : tier_blocks) {
                    if (total_slots >= slot_cap) break;
                    if (quotas[(size_t) b] >= g.n_expert) continue;
                    const uint64_t aligned = ((uint64_t) block_slot_bytes_[(size_t) b] + 255u) / 256u * 256u;
                    if (used_bytes + aligned > budget) continue;
                    ++quotas[(size_t) b];
                    used_bytes += aligned;
                    ++total_slots;
                    progressed = true;
                }
            }
        };

        std::vector<int32_t> loop_nvfp4, nonloop_nvfp4, q8_blocks;
        for (int32_t b = 0; b < (int32_t) g.n_phys; ++b) {
            if (!block_eligible[(size_t) b]) continue;
            const bool is_nvfp4 = blocks_[(size_t) b].ffn_gate_up_exps->type == kTypeNVFP4;
            const bool in_loop = (b >= g.loop_start && b < g.loop_end);
            if (is_nvfp4 && in_loop) loop_nvfp4.push_back(b);
            else if (is_nvfp4) nonloop_nvfp4.push_back(b);
            else q8_blocks.push_back(b);
        }

        // Prioritize loop-core NVFP4 experts (3 visits per token!), then non-loop NVFP4 / Q8_0 if room remains.
        assign_tier(loop_nvfp4);
        if (primary->include_non_loop || foreign_ == nullptr || total_slots < slot_cap) assign_tier(nonloop_nvfp4);
        if (primary->include_q8_0 || foreign_ == nullptr) assign_tier(q8_blocks);

        if (total_slots > 0) {
            std::vector<int64_t> slot_sizes;
            slot_sizes.reserve((size_t) total_slots);
            layer_free_slots_.assign((size_t) g.n_phys, {});
            layer_resident_experts_.assign((size_t) g.n_phys, {});
            layer_slot_quotas_.assign((size_t) g.n_phys, 0);
            layer_slot_starts_.assign((size_t) g.n_phys, -1);
            for (int32_t b = 0; b < (int32_t) g.n_phys; ++b) {
                const int64_t q = quotas[(size_t) b];
                if (q <= 0) continue;
                const int32_t first_slot = (int32_t) slot_sizes.size();
                for (int64_t i = 0; i < q; ++i) slot_sizes.push_back(block_slot_bytes_[(size_t) b]);
                layer_free_slots_[(size_t) b].reserve((size_t) q);
                for (int64_t i = q - 1; i >= 0; --i) layer_free_slots_[(size_t) b].push_back(first_slot + (int32_t) i);
                layer_slot_quotas_[(size_t) b] = (int32_t) q;
                layer_slot_starts_[(size_t) b] = first_slot;
            }

            if (!primary_cache_.open_sized(slot_sizes, g.n_phys, g.n_expert, err)) {
                close();
                return false;
            }
            if (!alloc_dev(dev_allocs_, d_primary_hidden_, (size_t) kInklingPrimaryMaxEntries * (size_t) g.n_ff, err) ||
                !alloc_dev(dev_allocs_, d_primary_out_rows_, (size_t) kInklingPrimaryMaxEntries * (size_t) g.n_embd,
                           err) ||
                !alloc_dev(dev_allocs_, d_moe_extra_, tok_embd_elems, err)) {
                close();
                return false;
            }
            if (const cudaError_t pe = cudaHostAlloc((void**) &h_stage_blob_, (size_t) max_slot_bytes, cudaHostAllocPortable);
                pe != cudaSuccess) {
                err = std::string("inkling_session: cudaHostAlloc staging failed: ") + cudaGetErrorString(pe);
                close();
                return false;
            }
            h_stage_blob_bytes_ = (size_t) max_slot_bytes;

            primary_active_ = true;
            adapt_every_ = primary->adapt_every;
            adapt_swaps_ = primary->adapt_swaps;
            adapt_decay_ = primary->adapt_decay;
            adapt_min_gain_ = primary->adapt_min_gain;
            primary_res_.assign((size_t) g.n_phys * (size_t) g.n_expert, -1);
            expert_heat_.assign((size_t) g.n_phys * (size_t) g.n_expert, 0.0f);
            if (foreign_ != nullptr) foreign_->configure_primary(g.n_phys, g.n_expert);

            if (!primary->profile_path.empty()) {
                int64_t prof_slots = 0;
                if (!read_expert_profile(primary->profile_path, g.n_phys, g.n_expert, primary_profile_, prof_slots,
                                        err)) {
                    close();
                    return false;
                }
            }
        }
    }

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
    // Reset primary cache adaptive state while keeping the device arena intact.
    // Routing-history residency is cleared; a static profile is admitted again.
    if (primary_active_) {
        forward_calls_ = 0;
        std::fill(expert_heat_.begin(), expert_heat_.end(), 0.0f);
        std::fill(primary_res_.begin(), primary_res_.end(), -1);
        primary_resident_count_ = 0;
        primary_swaps_ = 0;
        layer_resident_experts_.assign(layer_resident_experts_.size(), {});
        // Rebuild free-slot lists from the stored quotas (all slots become free).
        for (size_t b = 0; b < layer_free_slots_.size(); ++b) {
            layer_free_slots_[b].clear();
            if (b < layer_slot_quotas_.size() && layer_slot_quotas_[b] > 0) {
                const int32_t quota = layer_slot_quotas_[b];
                const int32_t start = layer_slot_starts_[b];
                layer_free_slots_[b].reserve((size_t) quota);
                // Push in reverse order so back() returns the first slot (matching open() behavior).
                for (int32_t i = quota - 1; i >= 0; --i) {
                    layer_free_slots_[b].push_back(start + i);
                }
            }
        }
        if (foreign_ != nullptr) foreign_->configure_primary(geom_.n_phys, geom_.n_expert);
        for (const auto& pair : primary_profile_) {
            if (!admit_primary_expert(pair.first, pair.second, stream, err)) return false;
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
    return forward_tokens_mode(tokens, n_tokens, pos0, logits_out, InklingLogitsMode::All, err, stream);
}

bool InklingSession::forward_tokens_mode(const int32_t* tokens, int n_tokens, int64_t pos0,
                                         std::vector<float>& logits_out, InklingLogitsMode logits_mode,
                                         std::string& err, void* stream) {
    if (gguf_ == nullptr || tokens == nullptr || n_tokens <= 0 || n_tokens > max_batch_ || pos0 < 0) {
        err = "inkling_session: invalid forward_tokens arguments";
        return false;
    }
    if (pos0 + n_tokens > max_context_) {
        err = "inkling_session: sequence position exceeds max_context";
        return false;
    }
    if (stream == nullptr) stream = own_stream_;

    const auto t_fwd0 = std::chrono::steady_clock::now();
    const double h0_ms = ms_moe_helper_;
    const double p0_ms = ms_moe_primary_;
    const double c0_ms = ms_moe_cpu_;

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

    auto upload_and_mix_n = [&](const std::vector<const float*>& ptrs, const DevTensor& query, float* out,
                                int n_queries, int mix_tokens) -> bool {
        if (ptrs.size() > 32) {
            err = "inkling_session: depth_mix exceeds 32 state pointers";
            return false;
        }
        if (!copy_h2d(d_state_ptrs_, ptrs.data(), ptrs.size() * sizeof(const float*), err, stream)) return false;
        kernels::inkling_depth_mix(d_state_ptrs_, static_cast<const float*>(query.dev), out, (int) ptrs.size(),
                                   n_queries, mix_tokens, (int) n_embd, 0, geom_.rms_eps, stream);
        return true;
    };
    auto upload_and_mix = [&](const std::vector<const float*>& ptrs, const DevTensor& query, float* out,
                              int n_queries) -> bool {
        return upload_and_mix_n(ptrs, query, out, n_queries, n_tokens);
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
        // One stream sync covers the router payload AND the activation the helper/CPU experts need.  eval_moe()
        // used to issue its own D2H + cudaStreamSynchronize after this one, on every MoE visit.
        const bool moe_in_staged = foreign_ != nullptr;
        if (moe_in_staged && !copy_d2h(h_moe_in_.data(), d_cur_, cur_bytes, err, stream)) return false;
        if (!copy_d2h(h_rids_.data(), d_router_ids_, k_cnt * sizeof(int32_t), err, stream) ||
            !copy_d2h(h_rw_.data(), d_router_w_, k_cnt * sizeof(float), err, stream)) {
            return false;
        }
        const cudaError_t se = stream ? cudaStreamSynchronize((cudaStream_t) stream) : cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            err = std::string("inkling_session: D2H sync failed: ") + cudaGetErrorString(se);
            return false;
        }

        if (!eval_moe(pb, v.physical, n_tokens, stream, err, moe_in_staged)) return false;

        kernels::inkling_shortconv(ring, d_moe_out_, static_cast<const float*>(pb.ffn_post_conv.dev), nullptr, d_cur_,
                                   n_tokens, (int) n_embd, ring_ch, (int) (2 * kv_dim + n_embd),
                                   (int) geom_.head_dim, stream);
        kernels::add_inplace(d_cur_, d_ffn_inp_, (int64_t) n_tokens * n_embd, stream);
    }

    const double body_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fwd0).count();
    const double moe_ms = (ms_moe_helper_ - h0_ms) + (ms_moe_primary_ - p0_ms) + (ms_moe_cpu_ - c0_ms);
    if (body_ms > moe_ms) ms_dense_attn_ += (body_ms - moe_ms);

    // 3. Output mix + norm + head + softcap(30.0) + unpadded slice
    if (logits_mode == InklingLogitsMode::None) {
        logits_out.clear();
        if (stream != nullptr) {
            const cudaError_t se = cudaStreamSynchronize((cudaStream_t) stream);
            if (se != cudaSuccess) {
                err = std::string("inkling_session: chunk stream sync failed: ") + cudaGetErrorString(se);
                return false;
            }
        }
    } else {
        const auto t_head0 = std::chrono::steady_clock::now();
        const bool last_only = (logits_mode == InklingLogitsMode::LastOnly && n_tokens > 1);
        const int out_tokens = last_only ? 1 : n_tokens;
        const size_t row_off = last_only ? (size_t) (n_tokens - 1) * (size_t) n_embd : 0;

        h_mix_states_.clear();
        h_mix_states_.reserve(blocks_ptrs.size() + 1);
        for (const float* p : blocks_ptrs) h_mix_states_.push_back(p + row_off);
        h_mix_states_.push_back(d_cur_ + row_off);
        if (!upload_and_mix_n(h_mix_states_, output_res_query_, d_in_[0], 1, out_tokens)) return false;

        kernels::rms_norm_weighted(d_in_[0], static_cast<const float*>(output_norm_.dev), out_tokens, n_embd,
                                   geom_.rms_eps, stream);
        if (!linear_gpu(output_, d_in_[0], d_logits_padded_, out_tokens, err, stream)) return false;
        kernels::inkling_logit_softcap(d_logits_padded_, (int64_t) out_tokens * geom_.vocab_padded,
                                       geom_.final_logit_softcap, stream);

        const size_t pad_bytes = (size_t) out_tokens * (size_t) geom_.vocab_padded * sizeof(float);
        if (!copy_d2h(h_logits_full_.data(), d_logits_padded_, pad_bytes, err, stream)) return false;
        const cudaError_t se = stream ? cudaStreamSynchronize((cudaStream_t) stream) : cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            err = std::string("inkling_session: output D2H sync failed: ") + cudaGetErrorString(se);
            return false;
        }

        logits_out.resize((size_t) out_tokens * (size_t) geom_.vocab_unpadded);
        for (int t = 0; t < out_tokens; ++t) {
            std::memcpy(logits_out.data() + (size_t) t * (size_t) geom_.vocab_unpadded,
                        h_logits_full_.data() + (size_t) t * (size_t) geom_.vocab_padded,
                        (size_t) geom_.vocab_unpadded * sizeof(float));
        }
        ms_head_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_head0).count();
    }

    ++forward_calls_;
    if (primary_active_ && adapt_every_ > 0 && (forward_calls_ % adapt_every_) == 0) {
        if (!adapt_primary_cache(stream, err)) return false;
    }
    return true;
}

}  // namespace strata::core
