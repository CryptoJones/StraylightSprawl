// Session expert geometry for the helper path. The CPU Q2_0 kernels keep the
// compile-time constants in expert.hpp. This struct is what ForeignExperts,
// RemoteExperts, PeerExperts, and RemoteExpertOpt size from. The default is
// the Qwen3.8 pack, and the metadata layouts below match that pack's blobs.
#pragma once

#include "strata/kernels/cpu/expert.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::core {

struct ExpertGeom {
    int64_t n_embd = strata::kernels::cpu::H;
    int64_t n_ff = strata::kernels::cpu::FF;
    int64_t k = 10;
    int64_t max_tokens = strata::kernels::cpu::MAXT;

    int64_t cap() const { return max_tokens * k; }
    // Q8 rows and the float4 reduce copy both need these alignments.
    bool valid() const {
        return n_embd > 0 && n_ff > 0 && k > 0 && max_tokens > 0 && (n_embd % 32) == 0;
    }
    bool canonical() const {
        return n_embd == strata::kernels::cpu::H && n_ff == strata::kernels::cpu::FF && k == 10 &&
               max_tokens == strata::kernels::cpu::MAXT;
    }
};

// RemoteExperts packs this, then the reduce blob. Field order is the historical
// compile-time struct, so a canonical cap keeps the same offsets and sizeof.
constexpr size_t remote_meta_bytes(int64_t cap) {
    const size_t raw = (size_t) cap * sizeof(unsigned long long) + (size_t) (cap + 1) * sizeof(int32_t) +
                       (size_t) cap * sizeof(int32_t) + (size_t) cap * sizeof(int32_t) + sizeof(int32_t);
    return (raw + alignof(unsigned long long) - 1) & ~(alignof(unsigned long long) - 1);
}

// int32 row[cap] then float weight[cap]. RemoteExpertOpt's reduce kernel reads that order.
constexpr size_t reduce_meta_bytes(int64_t cap) {
    return (size_t) cap * (sizeof(int32_t) + sizeof(float));
}

// PeerExperts plan: ptr, start, dst, tok, count[4], out_row.
constexpr size_t peer_meta_bytes(int64_t cap) {
    const size_t raw = (size_t) cap * sizeof(unsigned long long) + (size_t) (cap + 1) * sizeof(int32_t) +
                       (size_t) cap * sizeof(int32_t) + (size_t) cap * sizeof(int32_t) + 4 * sizeof(int32_t) +
                       (size_t) cap * sizeof(int32_t);
    return (raw + alignof(unsigned long long) - 1) & ~(alignof(unsigned long long) - 1);
}

namespace detail {

inline constexpr int64_t kCanonCap = (int64_t) strata::kernels::cpu::MAXT * 10;

struct RemoteMetaCanon {
    unsigned long long ptr[kCanonCap];
    int32_t start[kCanonCap + 1];
    int32_t dst[kCanonCap];
    int32_t tok[kCanonCap];
    int32_t count;
};
struct ReduceMetaCanon {
    int32_t row[kCanonCap];
    float weight[kCanonCap];
};
struct PeerMetaCanon {
    unsigned long long ptr[kCanonCap];
    int32_t start[kCanonCap + 1];
    int32_t dst[kCanonCap];
    int32_t tok[kCanonCap];
    int32_t count[4];
    int32_t out_row[kCanonCap];
};

static_assert(kCanonCap == 80, "Qwen3.8 helper window is MAXT * 10");
static_assert(remote_meta_bytes(kCanonCap) == sizeof(RemoteMetaCanon), "canonical remote metadata blob changed");
static_assert(reduce_meta_bytes(kCanonCap) == sizeof(ReduceMetaCanon), "canonical ReduceMeta blob changed");
static_assert(peer_meta_bytes(kCanonCap) == sizeof(PeerMetaCanon), "canonical peer metadata blob changed");
static_assert(offsetof(RemoteMetaCanon, start) == kCanonCap * sizeof(unsigned long long), "remote meta start");
static_assert(offsetof(RemoteMetaCanon, count) ==
                  offsetof(RemoteMetaCanon, start) + ((kCanonCap + 1) + kCanonCap + kCanonCap) * sizeof(int32_t),
              "remote meta count");
static_assert(offsetof(PeerMetaCanon, out_row) ==
                  offsetof(PeerMetaCanon, start) + ((kCanonCap + 1) + kCanonCap + kCanonCap + 4) * sizeof(int32_t),
              "peer meta out_row");

}  // namespace detail
}  // namespace strata::core
