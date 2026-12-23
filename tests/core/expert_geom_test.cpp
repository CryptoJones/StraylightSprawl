// Canonical helper geometry stays the Qwen3.8 blob: cap 80, and the remote,
// reduce, and peer metadata structs keep their historical sizes. No GPU.
#include "strata/core/expert_geom.hpp"

#include <cstdio>

int main() {
    int fail = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
        if (!ok) ++fail;
    };

    const strata::core::ExpertGeom g;
    check(g.canonical(), "default geom is the Qwen3.8 pack");
    check(g.n_embd == 2560 && g.n_ff == 640 && g.k == 10 && g.max_tokens == 8, "default fields are H/FF/k/MAXT");
    check(g.cap() == 80, "canonical window is 80 entries");
    check(g.valid(), "canonical geom is valid");
    check(strata::core::reduce_meta_bytes(g.cap()) == 640, "ReduceMeta blob stays 640 bytes");
    check(strata::core::remote_meta_bytes(g.cap()) == sizeof(strata::core::detail::RemoteMetaCanon),
          "remote metadata blob stays the canonical sizeof");
    check(strata::core::peer_meta_bytes(g.cap()) == sizeof(strata::core::detail::PeerMetaCanon),
          "peer metadata blob stays the canonical sizeof");

    strata::core::ExpertGeom used = g;
    used.k = 6;
    check(!used.canonical() && used.valid() && used.cap() == 48, "expert_used_count 6 is a smaller valid window");
    used.n_embd = 100;
    check(!used.valid(), "a width that is not a multiple of 32 is refused");

    std::printf("expert_geom_test: %s\n", fail ? "FAILED" : "ok");
    return fail ? 1 : 0;
}
