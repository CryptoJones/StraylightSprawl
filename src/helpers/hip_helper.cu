// src/helpers/hip_helper.cu - Frankenstein: the HIP helper worker for an AMD card beside the CUDA cards.
//
// The device side of RemoteExperts (src/core/remote_experts.cpp), lifted behind the worker C ABI
// (strata/helper/strata_helper_abi.h) and compiled as HIP: this file is written in Strata's CUDA shape and the
// force-included hip_compat/cuda_runtime.h renames every cuda* call to hip*, exactly as the rest of the HIP build.
// It lives in its own shared library with every symbol hidden but the entry, so the CUDA engine that dlopens it
// never sees a second copy of the kernels or the HIP runtime's types.
//
// Per layer: the engine hands grouped slot work (slot, start, tok per group); this stages the activation rows, the
// group metadata and runs the same grouped expert kernels the CUDA helper runs, then copies the packed output rows
// back into its pinned host buffer.  finish() waits for the stream and hands that buffer to the engine.
//
// What is deliberately NOT here: zero-copy mapped host buffers (RemoteExperts' STRATA_REMOTE_ZEROCOPY), because the
// mapped path on gfx1030 is unmeasured (the fork note), and the engine's pinned arena, which belongs to the CUDA
// runtime - blobs arrive as pageable host pointers and are staged by hipMemcpy.
#include "strata/helper/strata_helper_abi.h"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/q8_1_host.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
#if defined(STRATA_USE_HIP)
constexpr const char* kBackend = "hip";
#else
constexpr const char* kBackend = "cuda-worker";   // the same file built with nvcc: a CUDA worker for the loader's tests
#endif
struct Meta {   // one contiguous upload per layer, as RemoteMeta
    unsigned long long* ptr;
    int32_t* start;
    int32_t* dst;
    int32_t* tok;
    int32_t* count;
};

int fail(char* err, size_t cap, const std::string& msg, int code = 1) {
    if (err && cap) std::snprintf(err, cap, "%s", msg.c_str());
    return code;
}

bool check(cudaError_t st, const char* what, char* err, size_t cap) {
    if (st == cudaSuccess) return true;
    fail(err, cap, std::string(kBackend) + " worker: " + what + ": " + cudaGetErrorString(st));
    return false;
}

struct DeviceScope {
    int previous = -1; bool ok = false; cudaError_t status = cudaSuccess;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status != cudaSuccess) { previous = -1; return; }
        status = cudaSetDevice(device);
        ok = status == cudaSuccess;
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
};
}  // namespace

struct strata_helper_device {
    int device = -1;
    int64_t n_embd = 0, n_ff = 0, max_entries = 0, max_tokens = 0;
    bool native = false;
    // the slot arena
    uint8_t* arena = nullptr;
    std::vector<uint64_t> slot_off;      // n_slots + 1
    std::vector<int64_t> slot_bytes;
    uint64_t arena_bytes = 0;
    // Independent launch slots: each has its own stream and staging buffers, so a slot may be in flight
    // while another is started or finished.  Slot 0 is the legacy begin()/finish() launch.
    static constexpr int32_t kSlots = 2;
    static constexpr int32_t kFillStages = 4;
    struct LaunchSlot {
        cudaStream_t stream = nullptr;
        float* h_x = nullptr;                // pinned: max_tokens * n_embd
        uint8_t* h_q8_x = nullptr;           // pinned: max_tokens * (n_embd / 32) * 36
        float* h_out = nullptr;              // pinned: max(max_entries, max_tokens) * n_embd
        float* h_reduced = nullptr;          // pinned: max_tokens * n_embd, reduced D2H prefix only
        float* d_x = nullptr;
        float* d_out = nullptr;
        float* d_sum = nullptr;              // reduced output: max_tokens * n_embd
        uint8_t* d_q8 = nullptr;
        float* d_scales = nullptr;
        void* d_scratch = nullptr;
        void* d_meta = nullptr; size_t meta_bytes = 0;
        void* h_meta = nullptr;              // pinned staging of the metadata
        Meta dm{}, hm{};
        int64_t cap = 0;                     // max_entries
        int64_t red_cap = 0;                 // capacity in (n_tok * k) entries for reduction metadata
        int32_t n_entries = 0;
        bool pending = false;
        bool reduced = false;
        cudaEvent_t ev[4] = {};
        double stage_us = 0.0;
        int32_t timed_tok = 0;
    };
    LaunchSlot slots[kSlots];
    cudaStream_t fill_stream = nullptr;
    uint8_t* h_fill[kFillStages] = {};
    cudaEvent_t fill_ev[kFillStages] = {};
    int32_t fill_next = 0;
    std::vector<uint8_t> staging;        // verify read-back
    // STRATA_HELPER_TIMING=1: per-launch phase times on stderr (events around the copies and the kernels)
    bool timing = false;
};

namespace {
using LaunchSlot = strata_helper_device::LaunchSlot;
constexpr int32_t kFillStages = strata_helper_device::kFillStages;

size_t align256(size_t bytes) { return (bytes + 255) / 256 * 256; }

size_t meta_layout(int64_t cap, Meta& m, uint8_t* base) {
    size_t off = 0;
    auto take = [&](size_t bytes) { uint8_t* p = base + off; off += align256(bytes); return p; };
    m.ptr = (unsigned long long*) take((size_t) cap * sizeof(unsigned long long));
    m.start = (int32_t*) take((size_t) (cap + 1) * sizeof(int32_t));
    m.dst = (int32_t*) take((size_t) cap * sizeof(int32_t));
    m.tok = (int32_t*) take((size_t) cap * sizeof(int32_t));
    m.count = (int32_t*) take(sizeof(int32_t));
    return off;
}

size_t red_meta_bytes(int64_t nk) {
    return align256((size_t) nk * sizeof(int32_t)) + (size_t) nk * sizeof(float);
}

__global__ void reduce_experts_kernel(const float* parts, const int32_t* row, const float* weights,
                                      int32_t n_tok, int32_t k, int64_t n_embd, float* sum) {
    const int t = (int) blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || c >= n_embd) return;
    float v = 0.0f;
    const int64_t base = (int64_t) t * k;
    for (int32_t j = 0; j < k; ++j) {
        const int32_t r = row[base + j];
        if (r >= 0) v += parts[(int64_t) r * n_embd + c] * weights[base + j];
    }
    sum[(int64_t) t * n_embd + c] = v;
}

int w_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { cudaGetLastError(); return 0; }
    return n;
}

int w_device_name(int device, char* name, size_t cap) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) { cudaGetLastError(); return 1; }
    std::snprintf(name, cap, "%s", prop.name);
    return 0;
}

int w_device_pci_bus_id(int device, char* bus_id, size_t cap) {
    if (!bus_id || cap == 0) return 1;
    if (cudaDeviceGetPCIBusId(bus_id, (int) cap, device) != cudaSuccess) { cudaGetLastError(); return 1; }
    return 0;
}

int w_preflight(int device, double* free_gib, char* err, size_t cap) {
    int n = 0;
    if (!check(cudaGetDeviceCount(&n), "cudaGetDeviceCount", err, cap)) return 1;
    if (device < 0 || device >= n) return fail(err, cap, std::string(kBackend) + " worker: device " + std::to_string(device) + " is not visible");
    DeviceScope scope(device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: cudaSetDevice: " + cudaGetErrorString(scope.status));
    size_t free_b = 0, total_b = 0;
    if (!check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err, cap)) return 1;
    if (free_gib) *free_gib = (double) free_b / 1073741824.0;
    return 0;
}

void release(strata_helper_device* d) {
    if (!d) return;
    DeviceScope scope(d->device);
    if (scope.ok) {
        if (d->fill_stream) cudaStreamSynchronize(d->fill_stream);
        for (auto& s : d->slots)
            if (s.stream) cudaStreamSynchronize(s.stream);
        if (d->arena) cudaFree(d->arena);
        for (auto& s : d->slots) {
            if (s.d_x) cudaFree(s.d_x);
            if (s.d_out) cudaFree(s.d_out);
            if (s.d_sum) cudaFree(s.d_sum);
            if (s.d_q8) cudaFree(s.d_q8);
            if (s.d_scales) cudaFree(s.d_scales);
            if (s.d_scratch) cudaFree(s.d_scratch);
            if (s.d_meta) cudaFree(s.d_meta);
            if (s.h_x) cudaFreeHost(s.h_x);
            if (s.h_q8_x) cudaFreeHost(s.h_q8_x);
            if (s.h_out) cudaFreeHost(s.h_out);
            if (s.h_reduced) cudaFreeHost(s.h_reduced);
            if (s.h_meta) cudaFreeHost(s.h_meta);
            for (cudaEvent_t& e : s.ev) if (e) cudaEventDestroy(e);
            if (s.stream) cudaStreamDestroy(s.stream);
        }
        for (int32_t i = 0; i < kFillStages; ++i) {
            if (d->h_fill[i]) cudaFreeHost(d->h_fill[i]);
            if (d->fill_ev[i]) cudaEventDestroy(d->fill_ev[i]);
        }
        if (d->fill_stream) cudaStreamDestroy(d->fill_stream);
    }
    delete d;
}

int w_open(int device, const strata_helper_open_params* p, strata_helper_device** out, char* err, size_t cap) {
    if (!p || !out || p->n_slots <= 0 || !p->slot_bytes || p->max_entries <= 0 || p->max_tokens <= 0 || p->n_embd <= 0 || p->n_ff <= 0)
        return fail(err, cap, std::string(kBackend) + " worker: bad open parameters");
    int n = 0;
    if (!check(cudaGetDeviceCount(&n), "cudaGetDeviceCount", err, cap)) return 1;
    if (device < 0 || device >= n) return fail(err, cap, std::string(kBackend) + " worker: device is not visible");
    auto d = std::unique_ptr<strata_helper_device, void (*)(strata_helper_device*)>(new strata_helper_device(), release);
    d->device = device;
    d->n_embd = p->n_embd; d->n_ff = p->n_ff; d->max_entries = p->max_entries; d->max_tokens = p->max_tokens;
    d->native = p->native != 0;
    for (auto& s : d->slots) s.cap = p->max_entries;
    DeviceScope scope(device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: cudaSetDevice: " + cudaGetErrorString(scope.status));
    d->slot_off.resize((size_t) p->n_slots + 1);
    d->slot_bytes.assign(p->slot_bytes, p->slot_bytes + p->n_slots);
    uint64_t off = 0;
    for (int64_t s = 0; s < p->n_slots; ++s) {
        if (p->slot_bytes[s] <= 0) return fail(err, cap, std::string(kBackend) + " worker: a slot of no bytes");
        d->slot_off[(size_t) s] = off;
        off += ((uint64_t) p->slot_bytes[s] + 255) / 256 * 256;
    }
    d->slot_off[(size_t) p->n_slots] = off;
    d->arena_bytes = off;
    size_t free_b = 0, total_b = 0;
    if (!check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err, cap)) return 1;
    if (off + (512ull << 20) > free_b)
        return fail(err, cap, std::string(kBackend) + " worker: " + std::to_string(off >> 20) + " MiB of slots leave less than 512 MiB free");
    const size_t H = (size_t) p->n_embd, FF = (size_t) p->n_ff, CAP = (size_t) p->max_entries, T = (size_t) p->max_tokens;
    const size_t scratch = std::max<size_t>((size_t) strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) CAP, (int64_t) H, (int64_t) FF),
                                            strata::kernels::native_expert_scratch_bytes((int64_t) CAP, (int64_t) FF));
    Meta probe{};
    const size_t meta_bytes = meta_layout((int64_t) CAP, probe, nullptr);
    const int64_t red_cap = std::max<int64_t>((int64_t) CAP, (int64_t) T * 16);
    const size_t total_meta_bytes = meta_bytes + red_meta_bytes(red_cap);
    const size_t out_rows = std::max(CAP, T);
    bool ok = check(cudaMalloc((void**) &d->arena, off), "slot arena", err, cap);
    for (auto& s : d->slots) {
        if (!ok) break;
        s.meta_bytes = meta_bytes;
        s.red_cap = red_cap;
        ok = check(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "stream", err, cap) &&
             check(cudaHostAlloc((void**) &s.h_x, T * H * sizeof(float), cudaHostAllocPortable), "input staging", err, cap) &&
             check(cudaHostAlloc((void**) &s.h_q8_x, T * (H / 32) * 36, cudaHostAllocPortable), "input q8_1 staging", err, cap) &&
             check(cudaHostAlloc((void**) &s.h_out, out_rows * H * sizeof(float), cudaHostAllocPortable), "result staging", err, cap) &&
             check(cudaHostAlloc((void**) &s.h_reduced, T * H * sizeof(float), cudaHostAllocPortable), "reduced result staging", err, cap) &&
             check(cudaHostAlloc(&s.h_meta, total_meta_bytes, cudaHostAllocPortable), "metadata staging", err, cap) &&
             check(cudaMalloc((void**) &s.d_x, T * H * sizeof(float)), "input", err, cap) &&
             check(cudaMalloc((void**) &s.d_out, CAP * H * sizeof(float)), "result", err, cap) &&
             check(cudaMalloc((void**) &s.d_sum, T * H * sizeof(float)), "reduced result", err, cap) &&
             check(cudaMalloc((void**) &s.d_q8, CAP * (H / 32) * 36), "activation", err, cap) &&
             check(cudaMalloc((void**) &s.d_scales, CAP * (H / 32) * sizeof(float)), "activation scales", err, cap) &&
             check(cudaMalloc(&s.d_scratch, scratch), "scratch", err, cap) &&
             check(cudaMalloc(&s.d_meta, total_meta_bytes), "group metadata", err, cap);
        if (!ok) return 1;
    }
    if (const char* t = std::getenv("STRATA_HELPER_TIMING"); t && t[0] == '1') {
        d->timing = true;
        for (auto& s : d->slots)
            for (cudaEvent_t& e : s.ev)
                if (!check(cudaEventCreate(&e), "timing event", err, cap)) return 1;
    }
    for (auto& s : d->slots) {
        meta_layout((int64_t) CAP, s.dm, (uint8_t*) s.d_meta);
        meta_layout((int64_t) CAP, s.hm, (uint8_t*) s.h_meta);
    }
    if (!check(cudaStreamCreateWithFlags(&d->fill_stream, cudaStreamNonBlocking), "fill stream", err, cap)) return 1;
    const size_t max_slot = (size_t) *std::max_element(d->slot_bytes.begin(), d->slot_bytes.end());
    for (int32_t i = 0; i < kFillStages; ++i) {
        if (!check(cudaHostAlloc((void**) &d->h_fill[i], max_slot, cudaHostAllocPortable), "fill staging", err, cap) ||
            !check(cudaEventCreate(&d->fill_ev[i]), "fill event", err, cap))
            return 1;
    }
    *out = d.release();
    return 0;
}

void w_close(strata_helper_device* d) { release(d); }

bool slot_ok(const strata_helper_device* d, int32_t slot, int64_t bytes) {
    return d && slot >= 0 && (size_t) slot < d->slot_bytes.size() && bytes > 0 && bytes <= d->slot_bytes[(size_t) slot];
}

bool drain_fills(strata_helper_device* d, char* err, size_t cap) {
    return !d->fill_stream || check(cudaStreamSynchronize(d->fill_stream), "fill drain", err, cap);
}

int w_fill_slot(strata_helper_device* d, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(d, slot, bytes) || !blob) return fail(err, cap, std::string(kBackend) + " worker: fill of a bad slot or size");
    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
    for (auto& s : d->slots)
        if (s.pending && !check(cudaStreamSynchronize(s.stream), "fill wait", err, cap)) return 1;
    // Pinned staging + async H2D: the engine can build the next blob while this one crosses the link.
    const int32_t stage = d->fill_next++ % kFillStages;
    if (!check(cudaEventSynchronize(d->fill_ev[stage]), "fill stage wait", err, cap)) return 1;
    std::memcpy(d->h_fill[stage], blob, (size_t) bytes);
    if (!check(cudaMemcpyAsync(d->arena + d->slot_off[(size_t) slot], d->h_fill[stage], (size_t) bytes,
                               cudaMemcpyHostToDevice, d->fill_stream), "fill", err, cap) ||
        !check(cudaEventRecord(d->fill_ev[stage], d->fill_stream), "fill event", err, cap))
        return 1;
    return 0;
}

int w_read_slot(strata_helper_device* d, int32_t slot, uint8_t* dst, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(d, slot, bytes) || !dst) return fail(err, cap, std::string(kBackend) + " worker: read of a bad slot or size");
    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
    for (auto& s : d->slots)
        if (s.pending && !check(cudaStreamSynchronize(s.stream), "read wait", err, cap)) return 1;
    if (!drain_fills(d, err, cap)) return 1;
    return check(cudaMemcpy(dst, d->arena + d->slot_off[(size_t) slot], (size_t) bytes, cudaMemcpyDeviceToHost), "read", err, cap) ? 0 : 1;
}

int w_verify_slot(strata_helper_device* d, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(d, slot, bytes) || !blob) return fail(err, cap, std::string(kBackend) + " worker: verify of a bad slot or size");
    d->staging.resize((size_t) bytes);
    const int rc = w_read_slot(d, slot, d->staging.data(), bytes, err, cap);
    if (rc) return rc;
    for (int64_t i = 0; i < bytes; ++i)
        if (d->staging[(size_t) i] != blob[i])
            return fail(err, cap, std::string(kBackend) + " worker: slot " + std::to_string(slot) + " differs from the arena at byte " + std::to_string(i), 2);
    return 0;
}

bool ensure_red_meta(strata_helper_device* d, LaunchSlot& s, int64_t nk, char* err, size_t cap) {
    if (nk <= s.red_cap) return true;
    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed"), false;
    if (!check(cudaStreamSynchronize(s.stream), "sync before meta grow", err, cap)) return false;
    const size_t total = s.meta_bytes + red_meta_bytes(nk);
    void* nh = nullptr;
    void* nd = nullptr;
    if (!check(cudaHostAlloc(&nh, total, cudaHostAllocPortable), "metadata staging grow", err, cap) ||
        !check(cudaMalloc(&nd, total), "group metadata grow", err, cap)) {
        if (nh) cudaFreeHost(nh);
        return false;
    }
    if (s.h_meta) cudaFreeHost(s.h_meta);
    if (s.d_meta) cudaFree(s.d_meta);
    s.h_meta = nh;
    s.d_meta = nd;
    s.red_cap = nk;
    meta_layout((int64_t) s.cap, s.dm, (uint8_t*) s.d_meta);
    meta_layout((int64_t) s.cap, s.hm, (uint8_t*) s.h_meta);
    return true;
}

int launch_grouped(strata_helper_device* d, LaunchSlot& s, const strata_helper_launch* L, const float* weights,
                   const int32_t* orig_row, int32_t k, bool reduced, char* err, size_t cap) {
    if (!d || !L || (!L->x && !L->q8_x) || L->n_tok <= 0 || L->n_tok > d->max_tokens || L->n_entries < 0 || L->n_entries > d->max_entries ||
        L->n_groups < 0 || L->n_groups > d->max_entries)
        return fail(err, cap, std::string(kBackend) + " worker: a launch outside the opened bounds");
    if (reduced && (k <= 0 || !weights || (L->n_entries > 0 && !orig_row)))
        return fail(err, cap, std::string(kBackend) + " worker: bad begin_reduced arguments");
    s.n_entries = L->n_entries;
    s.pending = false;
    s.reduced = reduced;
    const size_t H = (size_t) d->n_embd;
    if (L->n_entries == 0) {
        if (reduced) std::memset(s.h_reduced, 0, (size_t) L->n_tok * H * sizeof(float));
        s.pending = true;
        return 0;
    }
    const int64_t nk = reduced ? L->n_tok * (int64_t) k : 0;
    const size_t red_row_off = reduced ? align256((size_t) nk * sizeof(int32_t)) : 0;
    if (reduced && !ensure_red_meta(d, s, nk, err, cap)) return 1;
    const size_t q8_row = strata::kernels::q8_1_row_bytes((int64_t) H);
    const bool q8_upload = d->native && L->q8_x != nullptr;
    if (q8_upload && (q8_row == 0 || L->q8_x_bytes != (int64_t) L->n_tok * (int64_t) q8_row))
        return fail(err, cap, std::string(kBackend) + " worker: bad Q8_1 activation upload");
    const auto t_stage = std::chrono::steady_clock::now();
    if (q8_upload) std::memcpy(s.h_q8_x, L->q8_x, (size_t) L->q8_x_bytes);
    else std::memcpy(s.h_x, L->x, (size_t) L->n_tok * H * sizeof(float));
    // The S2 grouped kernels keep at most GMAX = 8 entries of a group and drop the rest without a word
    // (s2_expert_grouped.cu); the engine never sends more (a verify window is <= 8 tokens), but a longer window
    // must not come back with stale rows, so an S2 group is cut into runs of 8 here, the same slot repeated.
    // Each entry's arithmetic does not depend on its run, so the rows are those of the 8-token windows.
    constexpr int32_t kS2GroupMax = 8;
    int32_t n_groups = 0;
    if (L->start[0] != 0 || L->start[L->n_groups] != L->n_entries)
        return fail(err, cap, std::string(kBackend) + " worker: the groups do not cover the launch's entries");
    for (int32_t g = 0; g < L->n_groups; ++g) {
        const int32_t slot = L->slot[g];
        if (slot < 0 || (size_t) slot >= d->slot_bytes.size()) return fail(err, cap, std::string(kBackend) + " worker: a launch names a slot that does not exist");
        if (L->start[g + 1] < L->start[g]) return fail(err, cap, std::string(kBackend) + " worker: group starts out of order");
        const unsigned long long ptr = (unsigned long long) (d->arena + d->slot_off[(size_t) slot]);
        const int32_t run = d->native ? std::max<int32_t>(1, L->start[g + 1] - L->start[g]) : kS2GroupMax;
        for (int32_t at = L->start[g]; at < L->start[g + 1] || at == L->start[g]; at += run) {
            if (n_groups >= s.cap) return fail(err, cap, std::string(kBackend) + " worker: more groups than the opened entries");
            s.hm.ptr[n_groups] = ptr;
            s.hm.start[n_groups] = at;
            ++n_groups;
            if (at + run >= L->start[g + 1]) break;
        }
    }
    s.hm.start[n_groups] = L->n_entries;
    for (int32_t i = 0; i < L->n_entries; ++i) {
        if (L->tok[i] < 0 || L->tok[i] >= L->n_tok) return fail(err, cap, std::string(kBackend) + " worker: a launch entry names a token outside the window");
        s.hm.dst[i] = i;   // packed output rows, in entry order
        s.hm.tok[i] = L->tok[i];
    }
    *s.hm.count = n_groups;
    if (reduced) {
        auto* h_row = (int32_t*) ((uint8_t*) s.h_meta + s.meta_bytes);
        auto* h_w = (float*) ((uint8_t*) s.h_meta + s.meta_bytes + red_row_off);
        std::fill(h_row, h_row + nk, -1);
        for (int32_t i = 0; i < L->n_entries; ++i) {
            const int32_t r = orig_row[i];
            if (r < 0 || r >= nk) return fail(err, cap, std::string(kBackend) + " worker: orig_row index out of range");
            h_row[r] = i;
        }
        std::memcpy(h_w, weights, (size_t) nk * sizeof(float));
    }
    DeviceScope scope(d->device);
    if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
    if (!drain_fills(d, err, cap)) return 1;
    const cudaStream_t stream = s.stream;
    if (d->timing) {
        s.stage_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_stage).count();
        s.timed_tok = (int32_t) L->n_tok;
        cudaEventRecord(s.ev[0], stream);
    }
    const cudaError_t x_copy = q8_upload
        ? cudaMemcpyAsync(s.d_q8, s.h_q8_x, (size_t) L->q8_x_bytes, cudaMemcpyHostToDevice, stream)
        : cudaMemcpyAsync(s.d_x, s.h_x, (size_t) L->n_tok * H * sizeof(float), cudaMemcpyHostToDevice, stream);
    // Used-prefix metadata: only the groups, entries and reduced rows this launch actually uses,
    // instead of the full-capacity tables.  Slot pointers live in the worker's device arena and
    // the count is one int, so nothing persistent has to ride along again.
    if (!check(x_copy, "copy input", err, cap) ||
        !check(cudaMemcpyAsync(s.dm.ptr, s.hm.ptr, (size_t) n_groups * sizeof(unsigned long long), cudaMemcpyHostToDevice, stream), "copy group ptr", err, cap) ||
        !check(cudaMemcpyAsync(s.dm.start, s.hm.start, (size_t) (n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy group start", err, cap) ||
        !check(cudaMemcpyAsync(s.dm.dst, s.hm.dst, (size_t) L->n_entries * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy entry dst", err, cap) ||
        !check(cudaMemcpyAsync(s.dm.tok, s.hm.tok, (size_t) L->n_entries * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy entry tok", err, cap) ||
        !check(cudaMemcpyAsync(s.dm.count, s.hm.count, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy group count", err, cap))
        return 1;
    if (reduced) {
        const auto* h_row = (const int32_t*) ((const uint8_t*) s.h_meta + s.meta_bytes);
        const auto* h_w = (const float*) ((const uint8_t*) s.h_meta + s.meta_bytes + red_row_off);
        const auto* d_row = (const int32_t*) ((const uint8_t*) s.d_meta + s.meta_bytes);
        const auto* d_w = (const float*) ((const uint8_t*) s.d_meta + s.meta_bytes + red_row_off);
        if (!check(cudaMemcpyAsync((void*) d_row, h_row, (size_t) nk * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy reduce rows", err, cap) ||
            !check(cudaMemcpyAsync((void*) d_w, h_w, (size_t) nk * sizeof(float), cudaMemcpyHostToDevice, stream), "copy reduce weights", err, cap))
            return 1;
    }
    if (d->timing) cudaEventRecord(s.ev[1], stream);
    if (d->native) {
        if (!q8_upload) strata::kernels::quantize_q8_1_rows(s.d_x, L->n_tok, (int64_t) H, s.d_q8, stream);
        auto lay = strata::kernels::native_expert_layout(L->gu_type, L->d_type, d->n_embd, d->n_ff);
        strata::kernels::native_expert_grouped(lay, s.dm.ptr, s.dm.start, s.dm.count, s.dm.dst, s.dm.tok,
                                               n_groups, (int64_t) L->n_entries, s.d_q8, s.d_scratch, s.d_out, stream);
    } else {
        strata::kernels::quantize_q8_0_scaled(s.d_x, s.d_q8, s.d_scales, L->n_tok * (int64_t) H, stream);
        strata::kernels::moe_grouped_s2(s.dm.ptr, s.dm.start, s.dm.count, s.dm.dst, s.dm.tok,
                                        n_groups, (int64_t) L->n_entries, s.d_q8, s.d_scales, s.d_scratch, s.d_out, stream);
    }
    if (!check(cudaGetLastError(), "expert kernels", err, cap)) return 1;
    if (reduced) {
        const auto* d_row = (const int32_t*) ((const uint8_t*) s.d_meta + s.meta_bytes);
        const auto* d_w = (const float*) ((const uint8_t*) s.d_meta + s.meta_bytes + red_row_off);
        reduce_experts_kernel<<<dim3((unsigned) ((H + 255) / 256), (unsigned) L->n_tok), 256, 0, stream>>>(
            s.d_out, d_row, d_w, (int32_t) L->n_tok, k, (int64_t) H, s.d_sum);
        if (!check(cudaGetLastError(), "reduce kernel", err, cap)) return 1;
        if (d->timing) cudaEventRecord(s.ev[2], stream);
        if (!check(cudaMemcpyAsync(s.h_reduced, s.d_sum, (size_t) L->n_tok * H * sizeof(float), cudaMemcpyDeviceToHost, stream),
                   "copy reduced results", err, cap))
            return 1;
    } else {
        if (d->timing) cudaEventRecord(s.ev[2], stream);
        if (!check(cudaMemcpyAsync(s.h_out, s.d_out, (size_t) L->n_entries * H * sizeof(float), cudaMemcpyDeviceToHost, stream),
                   "copy results", err, cap))
            return 1;
    }
    if (d->timing) cudaEventRecord(s.ev[3], stream);
    s.pending = true;
    return 0;
}

LaunchSlot* launch_of(strata_helper_device* d, int32_t slot) {
    if (!d || slot < 0 || slot >= strata_helper_device::kSlots) return nullptr;
    return &d->slots[slot];
}

int w_begin(strata_helper_device* d, const strata_helper_launch* L, char* err, size_t cap) {
    LaunchSlot* s = launch_of(d, 0);
    return s ? launch_grouped(d, *s, L, nullptr, nullptr, 0, false, err, cap)
             : fail(err, cap, std::string(kBackend) + " worker: no launch slot 0");
}

int w_begin_slot(strata_helper_device* d, int32_t slot, const strata_helper_launch* L, char* err, size_t cap) {
    LaunchSlot* s = launch_of(d, slot);
    return s ? launch_grouped(d, *s, L, nullptr, nullptr, 0, false, err, cap)
             : fail(err, cap, std::string(kBackend) + " worker: bad launch slot");
}

int w_begin_reduced(strata_helper_device* d, const strata_helper_launch* L, const float* weights,
                    const int32_t* orig_row, int32_t k, char* err, size_t cap) {
    LaunchSlot* s = launch_of(d, 0);
    return s ? launch_grouped(d, *s, L, weights, orig_row, k, true, err, cap)
             : fail(err, cap, std::string(kBackend) + " worker: no launch slot 0");
}

int w_begin_reduced_slot(strata_helper_device* d, int32_t slot, const strata_helper_launch* L, const float* weights,
                         const int32_t* orig_row, int32_t k, char* err, size_t cap) {
    LaunchSlot* s = launch_of(d, slot);
    return s ? launch_grouped(d, *s, L, weights, orig_row, k, true, err, cap)
             : fail(err, cap, std::string(kBackend) + " worker: bad launch slot");
}

int finish_impl(strata_helper_device* d, LaunchSlot& s, const float** rows, char* err, size_t cap) {
    if (!d || !rows) return fail(err, cap, std::string(kBackend) + " worker: bad finish arguments");
    if (!s.pending) return fail(err, cap, std::string(kBackend) + " worker: finish without a begin");
    s.pending = false;
    if (s.n_entries > 0) {
        DeviceScope scope(d->device);
        if (!scope.ok) return fail(err, cap, std::string(kBackend) + " worker: device switch failed");
        if (!check(cudaStreamSynchronize(s.stream), "finish", err, cap)) return 1;
        if (d->timing) {
            float ms[3] = {};
            for (int i = 0; i < 3; ++i) cudaEventElapsedTime(&ms[i], s.ev[i], s.ev[i + 1]);
            std::fprintf(stderr, "helper-timing backend=%s n_tok=%d entries=%d stage_us=%.1f h2d_us=%.1f kernel_us=%.1f d2h_us=%.1f\n",
                         kBackend, (int) s.timed_tok, (int) s.n_entries, s.stage_us, 1e3 * ms[0], 1e3 * ms[1], 1e3 * ms[2]);
        }
    }
    *rows = s.reduced ? s.h_reduced : s.h_out;
    return 0;
}

int w_finish(strata_helper_device* d, const float** rows, char* err, size_t cap) {
    LaunchSlot* s = launch_of(d, 0);
    return s ? finish_impl(d, *s, rows, err, cap)
             : fail(err, cap, std::string(kBackend) + " worker: no launch slot 0");
}

int w_finish_slot(strata_helper_device* d, int32_t slot, const float** rows, char* err, size_t cap) {
    LaunchSlot* s = launch_of(d, slot);
    return s ? finish_impl(d, *s, rows, err, cap)
             : fail(err, cap, std::string(kBackend) + " worker: bad launch slot");
}

double w_gib(strata_helper_device* d) { return d ? (double) d->arena_bytes / 1073741824.0 : 0.0; }

const strata_helper_api kApi = {
    STRATA_HELPER_ABI_VERSION, (uint32_t) sizeof(strata_helper_api), kBackend,
    w_device_count, w_device_name, w_preflight, w_open, w_close,
    w_fill_slot, w_verify_slot, w_read_slot, w_begin, w_finish, w_gib,
    STRATA_HELPER_CAP_REDUCE | STRATA_HELPER_CAP_PIPELINE | STRATA_HELPER_CAP_Q8_1_X |
    STRATA_HELPER_CAP_USED_PREFIX | STRATA_HELPER_CAP_ASYNC_FILL,
    w_begin_reduced,
    strata_helper_device::kSlots, w_begin_slot, w_begin_reduced_slot, w_finish_slot,
    w_device_pci_bus_id,
};
}  // namespace

extern "C"
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const strata_helper_api* strata_helper_api_v1(void) { return &kApi; }
