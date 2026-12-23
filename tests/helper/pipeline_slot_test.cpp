// tests/helper/pipeline_slot_test.cpp - the optional ABI launch slots on the CPU reference worker.
//
// No GPU: loads the worker the build produced, checks CAP_PIPELINE's tail, then keeps one launch in flight on
// each of the two slots and verifies that finishing one slot leaves the other's rows untouched.
#include "strata/helper/strata_helper_abi.h"

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef STRATA_HELPER_CPU_REFERENCE_PATH
#define STRATA_HELPER_CPU_REFERENCE_PATH ""
#endif

namespace {
constexpr int64_t kH = 2560, kFF = 640, kQ8Type = 8;
constexpr int32_t kNTok = 2, kK = 2;
constexpr int64_t kGuRow = (kH / 32) * 34, kDRow = (kFF / 32) * 34;
constexpr int64_t kBlobBytes = 2 * kFF * kGuRow + kH * kDRow;
int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
    else std::fprintf(stderr, "ok: %s\n", what);
}

std::vector<uint8_t> make_q8_blob(uint32_t seed) {
    std::vector<uint8_t> blob((size_t) kBlobBytes);
    auto fill_blocks = [&](size_t off, int64_t rows, int64_t cols) {
        const int64_t nb = cols / 32;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < nb; ++b) {
                uint8_t* blk = blob.data() + off + (size_t) (r * nb + b) * 34;
                const uint16_t d = ((r + b + seed) & 1) ? 0x2c00u : 0xac00u;
                std::memcpy(blk, &d, 2);
                for (int q = 0; q < 32; ++q)
                    blk[2 + q] = (uint8_t) (int8_t) (((seed * 17 + r * 31 + b * 13 + q * 7) % 19) - 9);
            }
    };
    fill_blocks(0, 2 * kFF, kH);
    fill_blocks((size_t) (2 * kFF * kGuRow), kH, kFF);
    return blob;
}
}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : STRATA_HELPER_CPU_REFERENCE_PATH;
    void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return 1; }
    auto entry = (strata_helper_entry_fn) dlsym(handle, STRATA_HELPER_ENTRY_SYMBOL);
    if (!entry) { std::fprintf(stderr, "no %s\n", STRATA_HELPER_ENTRY_SYMBOL); return 1; }
    const strata_helper_api* api = entry();
    check(api != nullptr && api->abi_version == STRATA_HELPER_ABI_VERSION, "ABI version");
    if (!api) return 1;
    check(api->struct_size >= offsetof(strata_helper_api, finish_slot) + sizeof(api->finish_slot), "pipeline tail present");
    check((api->caps & STRATA_HELPER_CAP_PIPELINE) != 0 && api->pipeline_slots >= 2, "CAP_PIPELINE, >= 2 slots");
    check(api->begin_slot && api->begin_reduced_slot && api->finish_slot, "slot functions populated");
    if (!api->begin_slot || !api->begin_reduced_slot || !api->finish_slot) return 1;

    const std::vector<int64_t> sizes{kBlobBytes, kBlobBytes};
    strata_helper_open_params p{};
    p.n_slots = (int64_t) sizes.size(); p.slot_bytes = sizes.data();
    p.max_entries = 8; p.max_tokens = 8; p.n_embd = kH; p.n_ff = kFF; p.native = 1;
    strata_helper_device* dev = nullptr;
    char err[512] = {};
    check(api->open(0, &p, &dev, err, sizeof err) == 0 && dev != nullptr, "open");
    if (!dev) return 1;
    for (int32_t s = 0; s < 2; ++s) {
        auto blob = make_q8_blob((uint32_t) (s + 1));
        check(api->fill_slot(dev, s, blob.data(), kBlobBytes, err, sizeof err) == 0, "fill slot");
    }
    std::vector<float> x((size_t) (kNTok * kH)), weights((size_t) (kNTok * kK));
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i % 29) - 14) * 0.05f;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.05f + 0.03f * (float) ((i * 5) % 7);
    const int32_t g_slot[2] = {0, 1}, g_start[3] = {0, 1, 2}, g_tok[2] = {0, 1};
    const int32_t orig_row[2] = {1, 2};
    strata_helper_launch la{};
    la.layer = 0; la.n_tok = kNTok; la.x = x.data();
    la.n_groups = 2; la.slot = g_slot; la.start = g_start; la.tok = g_tok;
    la.n_entries = 2; la.gu_type = kQ8Type; la.d_type = kQ8Type;

    check(api->begin(dev, &la, err, sizeof err) == 0, "legacy begin on slot 0");
    check(api->begin_reduced_slot(dev, 1, &la, weights.data(), orig_row, kK, err, sizeof err) == 0,
          "begin_reduced_slot on slot 1 while slot 0 is pending");
    check(api->finish_slot(dev, 2, nullptr, err, sizeof err) != 0, "finish_slot refuses an unknown slot");
    const float* red = nullptr;
    check(api->finish_slot(dev, 1, &red, err, sizeof err) == 0 && red != nullptr, "finish_slot 1");
    check(api->finish_slot(dev, 1, &red, err, sizeof err) != 0, "finish_slot refuses a drained slot");
    const float* raw = nullptr;
    check(api->finish(dev, &raw, err, sizeof err) == 0 && raw != nullptr, "legacy finish after slot 1");
    check(api->finish(dev, &raw, err, sizeof err) != 0, "legacy finish refuses a drained slot 0");

    // The reduced rows of slot 1 are the weighted sum of slot 0's packed rows; recompute the oracle from a
    // fresh unreduced launch on slot 1 so both slots' row lifetimes are exercised.
    check(api->begin_slot(dev, 1, &la, err, sizeof err) == 0, "begin_slot on slot 1");
    const float* slot1 = nullptr;
    check(api->finish_slot(dev, 1, &slot1, err, sizeof err) == 0 && slot1 != nullptr, "finish_slot 1 unreduced");
    check(slot1 && raw && std::memcmp(slot1, raw, (size_t) la.n_entries * kH * sizeof(float)) == 0,
          "both slots return the same rows for the same launch");
    std::vector<float> oracle((size_t) (kNTok * kH), 0.0f);
    int32_t map[kNTok * kK];
    std::fill(map, map + kNTok * kK, -1);
    for (int32_t i = 0; i < la.n_entries; ++i) map[orig_row[i]] = i;
    for (int32_t t = 0; t < kNTok; ++t)
        for (int64_t c = 0; c < kH; ++c) {
            float v = 0.0f;
            for (int32_t j = 0; j < kK; ++j) {
                const int32_t r = map[t * kK + j];
                if (r >= 0) v += raw[(size_t) r * kH + (size_t) c] * weights[(size_t) (t * kK + j)];
            }
            oracle[(size_t) t * kH + (size_t) c] = v;
        }
    check(red && std::memcmp(red, oracle.data(), oracle.size() * sizeof(float)) == 0,
          "slot 1's reduced rows match the FP32 oracle");
    api->close(dev);
    dlclose(handle);
    std::fprintf(stderr, "%s\n", fails ? "pipeline_slot_test: FAILED" : "pipeline_slot_test: all checks passed");
    return fails ? 1 : 0;
}
