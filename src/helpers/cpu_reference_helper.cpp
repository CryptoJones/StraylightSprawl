// src/helpers/cpu_reference_helper.cpp - Frankenstein: the CPU reference worker.
//
// A helper worker library (strata/helper/strata_helper_abi.h) whose "device" is host memory and whose compute is
// the engine's own CPU expert kernels, one entry at a time.  It exists so the engine side of a foreign helper -
// the loader, the slot table, the grouping, the row return - can be run and compared on a machine with no second
// GPU at all: with this worker enabled under --helper-shadow, every token must be BIT-IDENTICAL to a run without
// it, because the rows it computes are the rows the CPU pool would otherwise have computed with the same functions.
// (Without --helper-shadow the worker is a helper like CUDA1: it is striped with the CUDA helpers' experts and its
// experts leave the GPU plan's PCIe share, so the run legitimately computes other experts on other devices.)  Slow by design
// (no threads, no overlap): a correctness instrument, not a tier anyone should serve from.
#include "strata/helper/strata_helper_abi.h"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/q8_1_host.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels::cpu;

constexpr int kVisible = 1;   // one "device": this process's memory
constexpr int32_t kPipelineSlots = 2;   // independent launch states; the CPU reference has no streams

struct Slot {
    std::unique_ptr<uint8_t[]> bytes;
    int64_t size = 0;
};

int fail(char* err, size_t cap, const std::string& msg, int code = 1) {
    if (err && cap) std::snprintf(err, cap, "%s", msg.c_str());
    return code;
}
}  // namespace

struct Launch {
    std::vector<float> rows;          // n_entries * n_embd, the packed result
    std::vector<float> reduced_rows;  // n_tok * n_embd, the reduced result
    std::vector<int32_t> red_row;     // scratch: n_tok * k -> packed row index
    std::vector<float> x;             // the activation rows, copied at begin
    int64_t n_embd = 0, n_ff = 0;
    // native scratch, one row per token of the window: an expert is applied to ALL its tokens in one call, as the
    // pool's ExpertJobMulti does - some gate/up types take a multi-token kernel from native_gu_mt_min tokens on,
    // which is not bit-equal to the per-token kernel (#152), so one entry at a time would not match the pool
    NativeFmt fmt{};
    int fmt_gu = -1, fmt_d = -1;
    std::vector<uint8_t> act, hq;        // max_tokens * kNativeActBytes / kNativeHBytes
    std::vector<float> ff;               // max_tokens * n_ff
    std::vector<uint8_t> act_done;       // per token of this launch: activation already quantized
    // a native Q2_0 layer (q2_native_kernels): the pool's Q2_0 activations instead of the packed native ones
    std::vector<ActQ> act_q2, h_q2;      // max_tokens each
    std::vector<float> gbuf, ubuf;       // max_tokens * n_ff, the Q2_0 gate and up rows before SwiGLU
    // S2 scratch
    ActQ act_q{};
    ExpertScratch ws{};
    bool pending = false;
    bool reduced = false;
    std::string pending_err;
};

struct strata_helper_device {
    std::vector<Slot> slots;
    std::vector<Launch> launches;
    struct PendingFill { int32_t slot; std::vector<uint8_t> bytes; };
    std::vector<PendingFill> fills;
    int64_t total = 0;
    int64_t n_embd = 0, n_ff = 0, max_entries = 0, max_tokens = 0;
    bool native = false;
};

namespace {
int w_device_count(void) { return kVisible; }

int w_device_name(int device, char* name, size_t cap) {
    if (device != 0) return 1;
    std::snprintf(name, cap, "cpu-reference (host memory)");
    return 0;
}

int w_preflight(int device, double* free_gib, char* err, size_t cap) {
    if (device != 0) return fail(err, cap, "cpu-reference: only device 0 exists");
    if (free_gib) *free_gib = 64.0;   // a notional budget: the engine sizes an `auto` tier against this
    return 0;
}

int w_open(int device, const strata_helper_open_params* p, strata_helper_device** out, char* err, size_t cap) {
    if (device != 0 || !p || !out) return fail(err, cap, "cpu-reference: bad open arguments");
    if (p->n_embd != H || p->n_ff != FF) return fail(err, cap, "cpu-reference: the CPU kernels are built for H=2560, FF=640");
    auto dev = std::make_unique<strata_helper_device>();
    dev->n_embd = p->n_embd; dev->n_ff = p->n_ff;
    dev->max_entries = p->max_entries; dev->max_tokens = p->max_tokens;
    dev->native = p->native != 0;
    dev->slots.resize((size_t) p->n_slots);
    for (int64_t s = 0; s < p->n_slots; ++s) {
        const int64_t bytes = p->slot_bytes[s];
        if (bytes <= 0) return fail(err, cap, "cpu-reference: a slot of no bytes");
        dev->slots[(size_t) s].bytes.reset(new (std::nothrow) uint8_t[(size_t) bytes]);
        if (!dev->slots[(size_t) s].bytes) return fail(err, cap, "cpu-reference: out of host memory for slot " + std::to_string(s));
        dev->slots[(size_t) s].size = bytes;
        dev->total += bytes;
    }
    dev->launches.resize((size_t) kPipelineSlots);
    for (Launch& l : dev->launches) {
        l.n_embd = p->n_embd; l.n_ff = p->n_ff;
        l.rows.assign((size_t) (p->max_entries * p->n_embd), 0.0f);
        l.reduced_rows.assign((size_t) (p->max_tokens * p->n_embd), 0.0f);
        l.x.assign((size_t) (p->max_tokens * p->n_embd), 0.0f);
        l.act.assign((size_t) p->max_tokens * kNativeActBytes, 0);
        l.hq.assign((size_t) p->max_tokens * kNativeHBytes, 0);
        l.ff.assign((size_t) p->max_tokens * (size_t) p->n_ff, 0.0f);
        l.act_done.assign((size_t) p->max_tokens, 0);
        l.act_q2.resize((size_t) p->max_tokens);
        l.h_q2.resize((size_t) p->max_tokens);
        l.gbuf.assign((size_t) p->max_tokens * (size_t) p->n_ff, 0.0f);
        l.ubuf.assign((size_t) p->max_tokens * (size_t) p->n_ff, 0.0f);
    }
    *out = dev.release();
    return 0;
}

// The CPU worker's "fill stream": queued blobs become visible to a verify, read or launch in order,
// exactly as the GPU workers' pinned async fills do once their fill stream is drained.
void apply_fills(strata_helper_device* dev) {
    if (!dev) return;
    for (auto& f : dev->fills)
        if (f.slot >= 0 && (size_t) f.slot < dev->slots.size())
            std::memcpy(dev->slots[(size_t) f.slot].bytes.get(), f.bytes.data(), f.bytes.size());
    dev->fills.clear();
}

void w_close(strata_helper_device* dev) { apply_fills(dev); delete dev; }

bool slot_ok(const strata_helper_device* dev, int32_t slot, int64_t bytes) {
    return dev && slot >= 0 && (size_t) slot < dev->slots.size() && bytes > 0 && bytes <= dev->slots[(size_t) slot].size;
}

int w_fill_slot(strata_helper_device* dev, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(dev, slot, bytes) || !blob) return fail(err, cap, "cpu-reference: fill of a bad slot or size");
    dev->fills.push_back({slot, std::vector<uint8_t>(blob, blob + bytes)});
    return 0;
}

int w_verify_slot(strata_helper_device* dev, int32_t slot, const uint8_t* blob, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(dev, slot, bytes) || !blob) return fail(err, cap, "cpu-reference: verify of a bad slot or size");
    apply_fills(dev);
    const uint8_t* have = dev->slots[(size_t) slot].bytes.get();
    for (int64_t i = 0; i < bytes; ++i)
        if (have[i] != blob[i]) return fail(err, cap, "cpu-reference: slot " + std::to_string(slot) + " differs at byte " + std::to_string(i), 2);
    return 0;
}

int w_read_slot(strata_helper_device* dev, int32_t slot, uint8_t* dst, int64_t bytes, char* err, size_t cap) {
    if (!slot_ok(dev, slot, bytes) || !dst) return fail(err, cap, "cpu-reference: read of a bad slot or size");
    apply_fills(dev);
    std::memcpy(dst, dev->slots[(size_t) slot].bytes.get(), (size_t) bytes);
    return 0;
}

// One expert for the `nt` tokens routed to it, native pack: the pool's row functions over every row, composed as
// run_split_multi_native composes them for one ExpertJobMulti (pool.cpp, phases 5 and 6) - gate/up rows for all the
// tokens, each token's intermediate quantized, down rows for all the tokens.  A Q2_0 layer on an AVX-2 CPU takes the
// pool's Q2_0 branch (q2_native_kernels): act_quant_any activations, q2_rows_any rows, SwiGLU after.  Bitwise the
// pool's result for the same (expert, tokens): every kernel here computes a row independently of the row range the
// pool's tasks split it into.
void native_group(Launch& d, const uint8_t* blob, const int32_t* toks, int nt, float* const* out_rows) {
    const NativeFmt& f = d.fmt;
    const bool q2_gu = q2_native_kernels(f.gu_type), q2_d = q2_native_kernels(f.d_type);
    const void* acts[MAXT]; const ActQ* acts_q2[MAXT]; float* ffs[MAXT];
    for (int t = 0; t < nt; ++t) {
        const int32_t tok = toks[t];
        uint8_t* a = d.act.data() + (size_t) tok * kNativeActBytes;
        if (!d.act_done[(size_t) tok]) {
            if (q2_gu) act_quant_any(d.x.data() + (size_t) tok * d.n_embd, (int) d.n_embd, d.act_q2[(size_t) tok]);
            else native_quant_act(f, d.x.data() + (size_t) tok * d.n_embd, a);
            d.act_done[(size_t) tok] = 1;
        }
        acts[t] = a;
        acts_q2[t] = &d.act_q2[(size_t) tok];
        ffs[t] = d.ff.data() + (size_t) t * d.n_ff;
    }
    if (q2_gu) {
        float* gp[MAXT]; float* up[MAXT];
        for (int t = 0; t < nt; ++t) {
            gp[t] = d.gbuf.data() + (size_t) t * d.n_ff;
            up[t] = d.ubuf.data() + (size_t) t * d.n_ff;
        }
        const int nbk = (int) (f.n_embd / 64);
        q2_rows_any(blob, f.gu_row, nbk, acts_q2, nt, gp, 0, (int) d.n_ff);
        q2_rows_any(blob + f.up_off, f.gu_row, nbk, acts_q2, nt, up, 0, (int) d.n_ff);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < (int) d.n_ff; ++r)
                ffs[t][r] = (gp[t][r] / (1.f + std::exp(-gp[t][r]))) * up[t][r];
    } else {
        native_gu_rows(f, blob, acts, nt, ffs, 0, (int) d.n_ff);
    }
    if (q2_d) {
        const ActQ* a2[MAXT];
        for (int t = 0; t < nt; ++t) { act_quant_any(ffs[t], (int) d.n_ff, d.h_q2[(size_t) t]); a2[t] = &d.h_q2[(size_t) t]; }
        q2_rows_any(blob + f.down_off, f.d_row, (int) (f.n_ff / 64), a2, nt, out_rows, 0, (int) d.n_embd);
    } else {
        const void* hqs[MAXT];
        for (int t = 0; t < nt; ++t) {
            uint8_t* h = d.hq.data() + (size_t) t * kNativeHBytes;
            native_quant_h(f, ffs[t], h);
            hqs[t] = h;
        }
        native_down_rows(f, blob, hqs, nt, out_rows, 0, (int) d.n_embd);
    }
}

Launch* launch_of(strata_helper_device* dev, int32_t slot) {
    if (!dev || slot < 0 || (size_t) slot >= dev->launches.size()) return nullptr;
    return &dev->launches[(size_t) slot];
}

int begin_impl(strata_helper_device* dev, Launch& s, const strata_helper_launch* L, char* err, size_t cap) {
    if (!dev || !L) return fail(err, cap, "cpu-reference: bad begin arguments");
    apply_fills(dev);
    if (L->n_entries < 0 || L->n_entries > dev->max_entries || L->n_tok <= 0 || L->n_tok > dev->max_tokens ||
        (!L->x && !L->q8_x))
        return fail(err, cap, "cpu-reference: a launch outside the opened bounds");
    const size_t q8_row = strata::kernels::q8_1_row_bytes(dev->n_embd);
    if (L->q8_x) {
        if (q8_row == 0 || L->q8_x_bytes != (int64_t) L->n_tok * (int64_t) q8_row)
            return fail(err, cap, "cpu-reference: bad Q8_1 activation upload");
        strata::kernels::dequant_q8_1_rows_host(L->q8_x, L->n_tok, dev->n_embd, s.x.data());
    } else {
        std::memcpy(s.x.data(), L->x, (size_t) (L->n_tok * dev->n_embd) * sizeof(float));
    }
    if (dev->native) {
        if (L->gu_type != s.fmt_gu || L->d_type != s.fmt_d) {
            std::string why;
            if (!native_fmt(L->gu_type, L->d_type, dev->n_embd, dev->n_ff, s.fmt, why))
                return fail(err, cap, "cpu-reference: " + why);
            s.fmt_gu = L->gu_type; s.fmt_d = L->d_type;
        }
    } else {
        // the S2 pack: one quantized activation per token would be shared across experts in the pool; here each
        // entry quantizes its own, which is the same bytes (the quantizer is a pure function of the row)
    }
    std::fill(s.act_done.begin(), s.act_done.end(), 0);
    for (int32_t g = 0; g < L->n_groups; ++g) {
        const int32_t slot = L->slot[g];
        if (slot < 0 || (size_t) slot >= dev->slots.size()) return fail(err, cap, "cpu-reference: a launch names a slot that does not exist");
        const uint8_t* blob = dev->slots[(size_t) slot].bytes.get();
        const int32_t first = L->start[g], last = L->start[g + 1];
        if (last - first > MAXT || last < first) return fail(err, cap, "cpu-reference: a group with more tokens than a window holds");
        for (int32_t i = first; i < last; ++i)
            if (L->tok[i] < 0 || L->tok[i] >= L->n_tok) return fail(err, cap, "cpu-reference: a launch entry names a token outside the window");
        if (dev->native) {
            float* outs[MAXT];
            for (int32_t i = first; i < last; ++i) outs[i - first] = s.rows.data() + (size_t) i * dev->n_embd;
            native_group(s, blob, L->tok + first, (int) (last - first), outs);
        } else {
            for (int32_t i = first; i < last; ++i) {
                act_quant_q8_1(s.x.data() + (size_t) L->tok[i] * dev->n_embd, (int) dev->n_embd, s.act_q);
                s2_expert_vnni_q(blob, s.act_q, s.rows.data() + (size_t) i * dev->n_embd, s.ws);
            }
        }
    }
    s.reduced = false;
    s.pending = true;
    return 0;
}

int begin_reduced_impl(strata_helper_device* dev, Launch& s, const strata_helper_launch* L, const float* weights,
                       const int32_t* orig_row, int32_t k, char* err, size_t cap) {
    if (!dev || !L || k <= 0 || !weights || (L->n_entries > 0 && !orig_row))
        return fail(err, cap, "cpu-reference: bad begin_reduced arguments");
    if (L->n_entries < 0 || L->n_entries > dev->max_entries || L->n_tok <= 0 || L->n_tok > dev->max_tokens)
        return fail(err, cap, "cpu-reference: a launch outside the opened bounds");
    const int64_t nk = L->n_tok * (int64_t) k;
    s.red_row.assign((size_t) nk, -1);
    for (int32_t i = 0; i < L->n_entries; ++i) {
        const int32_t r = orig_row[i];
        if (r < 0 || r >= nk) return fail(err, cap, "cpu-reference: orig_row index out of range");
        s.red_row[(size_t) r] = i;
    }
    const int rc = begin_impl(dev, s, L, err, cap);
    if (rc != 0) return rc;
    const int64_t embd = dev->n_embd;
    for (int64_t t = 0; t < L->n_tok; ++t) {
        const int64_t base = t * (int64_t) k;
        for (int64_t c = 0; c < embd; ++c) {
            float v = 0.0f;
            for (int32_t j = 0; j < k; ++j) {
                const int32_t r = s.red_row[(size_t) (base + j)];
                if (r >= 0) v += s.rows[(size_t) r * (size_t) embd + (size_t) c] * weights[(size_t) (base + j)];
            }
            s.reduced_rows[(size_t) t * (size_t) embd + (size_t) c] = v;
        }
    }
    s.reduced = true;
    return 0;
}

int finish_impl(Launch& s, const float** rows, char* err, size_t cap) {
    if (!rows) return fail(err, cap, "cpu-reference: bad finish arguments");
    if (!s.pending) return fail(err, cap, "cpu-reference: finish without a begin");
    s.pending = false;
    *rows = s.reduced ? s.reduced_rows.data() : s.rows.data();
    return 0;
}

int w_begin(strata_helper_device* dev, const strata_helper_launch* L, char* err, size_t cap) {
    Launch* s = launch_of(dev, 0);
    return s ? begin_impl(dev, *s, L, err, cap) : fail(err, cap, "cpu-reference: no launch slot 0");
}

int w_begin_slot(strata_helper_device* dev, int32_t slot, const strata_helper_launch* L, char* err, size_t cap) {
    Launch* s = launch_of(dev, slot);
    return s ? begin_impl(dev, *s, L, err, cap) : fail(err, cap, "cpu-reference: bad launch slot");
}

int w_begin_reduced(strata_helper_device* dev, const strata_helper_launch* L, const float* weights,
                    const int32_t* orig_row, int32_t k, char* err, size_t cap) {
    Launch* s = launch_of(dev, 0);
    return s ? begin_reduced_impl(dev, *s, L, weights, orig_row, k, err, cap)
             : fail(err, cap, "cpu-reference: no launch slot 0");
}

int w_begin_reduced_slot(strata_helper_device* dev, int32_t slot, const strata_helper_launch* L, const float* weights,
                         const int32_t* orig_row, int32_t k, char* err, size_t cap) {
    Launch* s = launch_of(dev, slot);
    return s ? begin_reduced_impl(dev, *s, L, weights, orig_row, k, err, cap)
             : fail(err, cap, "cpu-reference: bad launch slot");
}

int w_finish(strata_helper_device* dev, const float** rows, char* err, size_t cap) {
    Launch* s = launch_of(dev, 0);
    return s ? finish_impl(*s, rows, err, cap) : fail(err, cap, "cpu-reference: no launch slot 0");
}

int w_finish_slot(strata_helper_device* dev, int32_t slot, const float** rows, char* err, size_t cap) {
    Launch* s = launch_of(dev, slot);
    return s ? finish_impl(*s, rows, err, cap) : fail(err, cap, "cpu-reference: bad launch slot");
}

double w_gib(strata_helper_device* dev) { return dev ? (double) dev->total / 1073741824.0 : 0.0; }

const strata_helper_api kApi = {
    STRATA_HELPER_ABI_VERSION, (uint32_t) sizeof(strata_helper_api), "cpu-reference",
    w_device_count, w_device_name, w_preflight, w_open, w_close,
    w_fill_slot, w_verify_slot, w_read_slot, w_begin, w_finish, w_gib,
    STRATA_HELPER_CAP_REDUCE | STRATA_HELPER_CAP_PIPELINE | STRATA_HELPER_CAP_Q8_1_X |
    STRATA_HELPER_CAP_USED_PREFIX | STRATA_HELPER_CAP_ASYNC_FILL,
    w_begin_reduced,
    kPipelineSlots, w_begin_slot, w_begin_reduced_slot, w_finish_slot,
    nullptr,
};
}  // namespace

extern "C"
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const strata_helper_api* strata_helper_api_v1(void) { return &kApi; }
