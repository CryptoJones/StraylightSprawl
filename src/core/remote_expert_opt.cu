#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/expert_helper.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstring>

namespace strata::core {
namespace {
bool check(cudaError_t status, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("remote expert decode optimization: ") + cudaGetErrorString(status);
    return false;
}

__global__ void reduce_experts(const float* parts, const int32_t* row, const float* weight, float* sum,
                               int width, int k) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float v = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int i = t * k + j, r = row[i];
        if (r >= 0) v += parts[(int64_t) r * width + c] * weight[i];
    }
    sum[(int64_t) t * width + c] = v;
}

// Like the upstream mapped-row copy, also skip rows returned in the remote sum.
__global__ void copy_cpu_rows(float4* dst, const volatile float4* src, const int32_t* mask,
                              const int32_t* hit_rows, const int32_t* count, int width) {
    const int row = blockIdx.x;
    __shared__ int skip;
    if (threadIdx.x == 0) {
        int s = mask[row];
        for (int i = 0; i < *count; ++i) s |= hit_rows[i] == row;
        skip = s;
    }
    __syncthreads();
    const int64_t start = (int64_t) row * (width / 4);
    for (int i = threadIdx.x; i < width / 4; i += blockDim.x)
        dst[start + i] = skip ? make_float4(0, 0, 0, 0) : const_cast<const float4*>(src)[start + i];
}
} // namespace

void RemoteExpertOpt::attach(RemoteExperts& remote) {
    remote.remote_opt_ = this;
    peers_.push_back({&remote});
}

void RemoteExpertOpt::attach_external(IExpertHelper& helper) {
    externals_.push_back(&helper);
}

bool RemoteExpertOpt::init(std::string& err) {
    if (!geom_.valid()) { err = "remote expert decode optimization: invalid expert geometry"; return false; }
    const int64_t width = geom_.n_embd, k = geom_.k, tokens = geom_.max_tokens;
    void* mapped = nullptr;
    if (!check(cudaHostAlloc((void**) &h_sum_, (size_t) tokens * (size_t) (width + k) * sizeof(float),
                             cudaHostAllocPortable | cudaHostAllocMapped), err) ||
        !check(cudaHostGetDevicePointer(&mapped, h_sum_, 0), err)) return false;
    m_sum_ = (float*) mapped;
    h_mask_ = reinterpret_cast<int32_t*>(h_sum_ + tokens * width);
    m_mask_ = reinterpret_cast<int32_t*>(m_sum_ + tokens * width);
    for (auto& p : peers_) {
        const OnDevice on(p.remote->device_);
        if (!check(cudaMalloc((void**) &p.sum, (size_t) tokens * (size_t) width * sizeof(float)), err)) return false;
    }
    return true;
}

RemoteExpertOpt::~RemoteExpertOpt() {
    for (auto& p : peers_) {
        const OnDevice on(p.remote->device_);
        if (p.remote->stream_) cudaStreamSynchronize(p.remote->stream_);
        if (p.sum) cudaFree(p.sum);
        p.remote->remote_opt_ = nullptr;
    }
    if (h_sum_) cudaFreeHost(h_sum_);
}

size_t RemoteExpertOpt::metadata_bytes() const { return reduce_meta_bytes(geom_.cap()); }

void RemoteExpertOpt::begin(const float* weights, int token_begin, int tokens) {
    weights_ = weights;
    token_begin_ = token_begin;
    tokens_ = tokens;
    const int64_t width = geom_.n_embd, k = geom_.k;
    std::memset(h_sum_ + token_begin * width, 0, (size_t) tokens * (size_t) width * sizeof(float));
    std::memset(h_mask_ + token_begin * k, 0, (size_t) tokens * (size_t) k * sizeof(int32_t));
}

void RemoteExpertOpt::prepare(const RemoteExperts& remote, void* metadata) const {
    const int64_t k = geom_.k;
    auto* row = static_cast<int32_t*>(metadata);
    auto* weight = reinterpret_cast<float*>(row + geom_.cap());
    std::fill(row, row + tokens_ * k, -1);
    for (size_t i = 0; i < remote.original_row_.size(); ++i)
        row[remote.original_row_[i]] = (int32_t) i;
    std::memcpy(weight, weights_, (size_t) tokens_ * (size_t) k * sizeof(float));
}

bool RemoteExpertOpt::reduce(RemoteExperts& remote, const void* metadata, std::string& err) {
    const auto& p = *std::find_if(peers_.begin(), peers_.end(), [&](const Peer& p) { return p.remote == &remote; });
    const int width = (int) geom_.n_embd;
    const int k = (int) geom_.k;
    const auto* row = static_cast<const int32_t*>(metadata);
    const auto* weight = reinterpret_cast<const float*>(row + geom_.cap());
    reduce_experts<<<dim3((width + 255) / 256, tokens_), 256, 0, remote.stream_>>>(
        remote.d_out_, row, weight, p.sum, width, k);
    return check(cudaMemcpyAsync(remote.h_out_, p.sum, (size_t) tokens_ * (size_t) width * sizeof(float),
                                  cudaMemcpyDeviceToHost, remote.stream_), err);
}

void RemoteExpertOpt::accumulate_host(const float* rows, int tokens, const uint8_t* owned) {
    if (!rows || !owned || tokens <= 0 || !h_sum_ || !h_mask_) return;
    const int64_t width = geom_.n_embd, k = geom_.k;
    for (int64_t i = 0; i < (int64_t) tokens * width; ++i) h_sum_[token_begin_ * width + i] += rows[i];
    for (int i = 0; i < tokens * k; ++i)
        h_mask_[token_begin_ * k + i] |= owned[(size_t) i] != 0;
}

void RemoteExpertOpt::accumulate(const RemoteExperts& remote) {
    accumulate_host(remote.h_out_, tokens_, remote.owned_.data());
}

void RemoteExpertOpt::copy_rows(float* dst, const float* src, int token_begin, int tokens,
                         const int32_t* hit_rows, const int32_t* count, void* stream) const {
    copy_cpu_rows<<<tokens * (int) geom_.k, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, m_mask_ + token_begin * geom_.k, hit_rows, count,
        (int) geom_.n_embd);
}

void RemoteExpertOpt::combine(float* dst, float* scratch, int token_begin, int tokens,
                       const uint32_t* skip, uint32_t ring, void* stream) const {
    const int64_t width = geom_.n_embd;
    const float* sum = m_sum_ + token_begin * width;
    if (skip) {
        // An all-primary device-planned group bypasses the host: ignore its stale sum.
        strata::kernels::copy_rows_or_zero_from_mapped(scratch, sum, tokens, width, skip, ring, nullptr, nullptr, stream);
        sum = scratch;
    }
    strata::kernels::add_inplace(dst, sum, tokens * width, stream);
}

bool RemoteExpertOpt::owns(int64_t layer, int32_t expert) const {
    for (const auto& p : peers_)
        if (p.remote->cache_.slot_of(layer, expert) >= 0) return true;
    for (const IExpertHelper* ext : externals_)
        if (ext->holds(layer, expert)) return true;
    return false;
}

bool RemoteExpertOpt::adapt(const std::vector<float>& usage, const std::vector<int32_t>& primary,
                     const std::vector<std::pair<int32_t, int32_t>>& pending, int max_swaps,
                     ExpertSource& source) {
    if (max_swaps <= 0 || peers_.empty()) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<uint8_t> resident(primary.size(), 0);
    for (size_t i = 0; i < primary.size(); ++i) resident[i] = primary[i] >= 0;
    for (const auto& [i, slot] : pending) resident[(size_t) i] = 1;
    for (const auto& p : peers_) {
        const auto& r = *p.remote;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l)
            for (int32_t e = 0; e < r.n_expert_; ++e)
                if (r.cache_.slot_of(l, e) >= 0) resident[(size_t) l * r.n_expert_ + e] = 1;
    }
    if (!externals_.empty()) {
        const int32_t n_layers = (int32_t) peers_.front().remote->layers_present_.size();
        const int64_t n_expert = peers_.front().remote->n_expert_;
        for (const IExpertHelper* ext : externals_)
            for (int32_t l = 0; l < n_layers; ++l)
                for (int32_t e = 0; e < (int32_t) n_expert; ++e)
                    if (ext->holds(l, e)) resident[(size_t) l * (size_t) n_expert + (size_t) e] = 1;
    }
    struct Swap { float gain; int32_t layer, in, out; };
    std::string err;
    for (auto& p : peers_) {
        auto& r = *p.remote;
        std::vector<Swap> swaps;
        std::vector<std::pair<float, int32_t>> candidates, victims;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l) {
            candidates.clear(); victims.clear();
            const size_t base = (size_t) l * r.n_expert_;
            float primary_cold = 1.0e30f;
            for (int32_t e = 0; e < r.n_expert_; ++e) {
                const float u = usage[base + e];
                if (primary[base + e] >= 0) primary_cold = std::min(primary_cold, u);
                if (r.cache_.slot_of(l, e) >= 0) victims.emplace_back(u, e);
                else if (!resident[base + e] && u >= 2.0f) candidates.emplace_back(u, e);
            }
            const size_t n = std::min(candidates.size(), victims.size());
            if (!n) continue;
            std::sort(candidates.begin(), candidates.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::partial_sort(victims.begin(), victims.begin() + n, victims.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ++i) {
                if (victims[i].first > primary_cold) break;
                if (candidates[i].first < victims[i].first + 1.5f) break;
                swaps.push_back({candidates[i].first - victims[i].first, l, candidates[i].second, victims[i].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](auto& a, auto& b) { return a.gain > b.gain; });
        if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
        if (swaps.empty()) continue;
        const OnDevice on(r.device_);
        for (const auto& s : swaps) {
            const uint8_t* in_blob = source.blob(s.layer, s.in);
            if (!r.cache_.fill_slot(r.cache_.slot_of(s.layer, s.out), in_blob,
                                    r.stream_, err, (int64_t) lay.blob_bytes(s.layer))) return false;
            source.note_async_read(in_blob, r.stream_);   // #1237
        }
        if (!check(cudaStreamSynchronize(r.stream_), err)) return false;
        for (const auto& s : swaps) {
            r.cache_.replace(s.layer, s.out, s.in);
            const size_t base = (size_t) s.layer * r.n_expert_;
            resident[base + s.out] = 0;
            resident[base + s.in] = 1;
        }
    }
    return true;
}
} // namespace strata::core
