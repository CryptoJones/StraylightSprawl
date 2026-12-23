// tests/core/helper_abi_test.cpp - Frankenstein: the worker ABI through the engine's loader, on the CPU reference worker.
//
// No model, no GPU: the test loads the worker library the build produced, opens a few slots of known sizes, fills
// them with known bytes, verifies through the worker's own compare, reads them back, and checks the slot table.
// A launch with real experts is the engine's end-to-end check (bit-identical tokens with the worker enabled).
#include "strata/core/foreign_experts.hpp"
#include "strata/kernels/q8_1_host.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef STRATA_HELPER_CPU_REFERENCE_PATH
#define STRATA_HELPER_CPU_REFERENCE_PATH ""
#endif

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
    else std::fprintf(stderr, "ok: %s\n", what);
}
}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : STRATA_HELPER_CPU_REFERENCE_PATH;
    std::string err;
    auto lib = strata::core::HelperWorkerLibrary::load(path, err);
    check(lib != nullptr, ("load " + path + (lib ? "" : ": " + err)).c_str());
    if (!lib) return 1;
    check(lib->backend() == "cpu-reference", "backend name");
    const strata_helper_api& api = lib->api();
    check(api.abi_version == STRATA_HELPER_ABI_VERSION, "abi version");
    check(offsetof(strata_helper_api, gib) + sizeof(api.gib) < sizeof(strata_helper_api),
          "optional v1 tail extends beyond base v1 table");
    check(lib->supports_reduce(), "cpu-reference supports_reduce");
    check((lib->caps() & STRATA_HELPER_CAP_REDUCE) != 0 && lib->begin_reduced_fn() != nullptr,
          "cpu-reference CAP_REDUCE and begin_reduced populated");
    check(lib->supports_pipeline() && lib->pipeline_slots() >= 2, "cpu-reference supports independent launch slots");
    check((lib->caps() & STRATA_HELPER_CAP_PIPELINE) != 0 && lib->begin_slot_fn() != nullptr &&
          lib->begin_reduced_slot_fn() != nullptr && lib->finish_slot_fn() != nullptr,
          "cpu-reference CAP_PIPELINE and slot functions populated");
    check((lib->caps() & STRATA_HELPER_CAP_Q8_1_X) != 0, "cpu-reference CAP_Q8_1_X");
    check((lib->caps() & STRATA_HELPER_CAP_USED_PREFIX) != 0, "cpu-reference CAP_USED_PREFIX");
    check((lib->caps() & STRATA_HELPER_CAP_ASYNC_FILL) != 0, "cpu-reference CAP_ASYNC_FILL");
    std::string pci_bus;
    check(!lib->device_pci_bus_id(0, pci_bus) && pci_bus.empty(),
          "cpu-reference reports no PCIe bus ID");
    check(api.device_count() == 1, "one device");
    double free_gib = 0;
    check(strata::core::ForeignExperts::preflight(*lib, 0, free_gib, err), "preflight device 0");
    check(!strata::core::ForeignExperts::preflight(*lib, 7, free_gib, err), "preflight refuses device 7");
#if !defined(_WIN32)
    unsetenv("STRATA_HELPER_VERIFY_SLOT");
    check(!strata::core::ForeignExperts::verify_slot_enabled(), "verify_slot off by default");
    setenv("STRATA_HELPER_VERIFY_SLOT", "1", 1);
    check(strata::core::ForeignExperts::verify_slot_enabled(), "verify_slot enabled by debug flag");
    setenv("STRATA_HELPER_VERIFY_SLOT", "0", 1);
    check(!strata::core::ForeignExperts::verify_slot_enabled(), "verify_slot stays off for 0");
    unsetenv("STRATA_HELPER_VERIFY_SLOT");
#endif

    // open three slots of different sizes, as a native pack's layers would ask
    const std::vector<int64_t> sizes{4096, 8192, 4096};
    strata_helper_open_params p{};
    p.n_slots = (int64_t) sizes.size(); p.slot_bytes = sizes.data();
    p.max_entries = 80; p.max_tokens = 8; p.n_embd = 2560; p.n_ff = 640; p.native = 1;
    strata_helper_device* dev = nullptr;
    char buf[256] = {};
    check(api.open(0, &p, &dev, buf, sizeof buf) == 0 && dev != nullptr, "open");
    if (!dev) return 1;
    std::vector<uint8_t> a(4096), b(8192), back(8192);
    for (size_t i = 0; i < a.size(); ++i) a[i] = (uint8_t) (i * 7 + 1);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t) (i * 13 + 5);
    check(api.fill_slot(dev, 0, a.data(), 4096, buf, sizeof buf) == 0, "fill slot 0");
    check(api.fill_slot(dev, 1, b.data(), 8192, buf, sizeof buf) == 0, "fill slot 1");
    check(api.fill_slot(dev, 1, b.data(), 9000, buf, sizeof buf) != 0, "fill refuses more bytes than the slot");
    check(api.fill_slot(dev, 5, a.data(), 4096, buf, sizeof buf) != 0, "fill refuses a slot that does not exist");
    check(api.verify_slot(dev, 1, b.data(), 8192, buf, sizeof buf) == 0, "verify slot 1 matches");
    b[100] ^= 0xFF;
    check(api.verify_slot(dev, 1, b.data(), 8192, buf, sizeof buf) != 0, "verify detects a changed byte");
    b[100] ^= 0xFF;
    check(api.read_slot(dev, 1, back.data(), 8192, buf, sizeof buf) == 0 && std::memcmp(back.data(), b.data(), 8192) == 0,
          "read slot 1 back");
    check(api.gib(dev) > 0.0, "gib reports the slots");
    const float* rows = nullptr;
    check(api.finish(dev, &rows, buf, sizeof buf) != 0, "finish without begin is refused");
    api.close(dev);

    // begin_reduced vs j=0..k-1 FP32 oracle over unreduced begin() output (native Q8_0 blobs)
    {
        constexpr int64_t kH = 2560, kFF = 640;
        constexpr int32_t kNTok = 3, kK = 10, kQ8Type = 8;
        constexpr int64_t kGuRow = (kH / 32) * 34, kDRow = (kFF / 32) * 34;
        constexpr int64_t kBlobBytes = 2 * kFF * kGuRow + kH * kDRow;
        auto make_q8_blob = [&](uint32_t seed) {
            std::vector<uint8_t> blob((size_t) kBlobBytes);
            auto fill_blocks = [&](size_t off, int64_t rows, int64_t cols) {
                const int64_t nb = cols / 32;
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t b = 0; b < nb; ++b) {
                        uint8_t* blk = blob.data() + off + (size_t) (r * nb + b) * 34;
                        const uint16_t d = ((r + b + seed) & 1) ? 0x2c00u : 0xac00u; // +/- 0.0625
                        std::memcpy(blk, &d, 2);
                        for (int q = 0; q < 32; ++q) {
                            const int32_t v = (int32_t) (((seed * 17 + r * 31 + b * 13 + q * 7) % 19) - 9);
                            blk[2 + q] = (uint8_t) (int8_t) v;
                        }
                    }
                }
            };
            fill_blocks(0, kFF, kH);
            fill_blocks((size_t) (kFF * kGuRow), kFF, kH);
            fill_blocks((size_t) (2 * kFF * kGuRow), kH, kFF);
            return blob;
        };
        const std::vector<int64_t> r_sizes{kBlobBytes, kBlobBytes, kBlobBytes};
        strata_helper_open_params rp{};
        rp.n_slots = 3; rp.slot_bytes = r_sizes.data();
        rp.max_entries = kNTok * kK; rp.max_tokens = kNTok; rp.n_embd = kH; rp.n_ff = kFF; rp.native = 1;
        strata_helper_device* rdev = nullptr;
        check(api.open(0, &rp, &rdev, buf, sizeof buf) == 0 && rdev != nullptr, "open native Q8_0 for reduce test");
        if (rdev) {
            for (int32_t s = 0; s < 3; ++s) {
                auto blob = make_q8_blob((uint32_t) (s + 1));
                check(api.fill_slot(rdev, s, blob.data(), kBlobBytes, buf, sizeof buf) == 0, "fill Q8_0 slot");
            }
            std::vector<float> x((size_t) (kNTok * kH));
            for (size_t i = 0; i < x.size(); ++i)
                x[i] = (float) ((int) (i % 29) - 14) * 0.05f;
            std::vector<float> weights((size_t) (kNTok * kK));
            for (size_t i = 0; i < weights.size(); ++i)
                weights[i] = 0.05f + 0.03f * (float) ((i * 5) % 7);

            // Token 0 has 3 entries (slots 0, 2, 1); Token 1 has 0 entries; Token 2 has 2 entries (slots 0, 1).
            const int32_t g_slot[3] = {0, 1, 2};
            const int32_t g_start[4] = {0, 2, 4, 5};
            const int32_t g_tok[5] = {0, 2, 0, 2, 0};
            const int32_t orig_row[5] = {1, 20, 8, 29, 4};

            strata_helper_launch la{};
            la.layer = 0; la.n_tok = kNTok; la.x = x.data();
            la.n_groups = 3; la.slot = g_slot; la.start = g_start; la.tok = g_tok;
            la.n_entries = 5; la.gu_type = kQ8Type; la.d_type = kQ8Type;

            check(api.begin(rdev, &la, buf, sizeof buf) == 0, "unreduced begin for oracle");
            const float* raw = nullptr;
            check(api.finish(rdev, &raw, buf, sizeof buf) == 0 && raw != nullptr, "unreduced finish for oracle");
            std::vector<float> unreduced(raw, raw + (size_t) la.n_entries * (size_t) kH);

            int32_t map[kNTok * kK];
            std::fill(map, map + kNTok * kK, -1);
            for (int32_t i = 0; i < la.n_entries; ++i) map[orig_row[i]] = i;
            std::vector<float> oracle((size_t) (kNTok * kH), 0.0f);
            for (int32_t t = 0; t < kNTok; ++t) {
                for (int64_t c = 0; c < kH; ++c) {
                    float v = 0.0f;
                    for (int32_t j = 0; j < kK; ++j) {
                        const int32_t r = map[t * kK + j];
                        if (r >= 0) v += unreduced[(size_t) r * (size_t) kH + (size_t) c] * weights[(size_t) (t * kK + j)];
                    }
                    oracle[(size_t) t * (size_t) kH + (size_t) c] = v;
                }
            }

            check(api.begin_reduced(rdev, &la, weights.data(), orig_row, kK, buf, sizeof buf) == 0, "begin_reduced");
            const float* red = nullptr;
            check(api.finish(rdev, &red, buf, sizeof buf) == 0 && red != nullptr, "reduced finish");
            check(red != nullptr && std::memcmp(red, oracle.data(), oracle.size() * sizeof(float)) == 0,
                  "CPU begin_reduced matches j=0..k-1 FP32 oracle byte-for-byte");

            // Two independent launch slots: starting/finishing slot 1 must not disturb slot 0's rows.
            check(api.begin(rdev, &la, buf, sizeof buf) == 0, "unreduced begin on legacy slot 0");
            check(api.begin_reduced_slot(rdev, 1, &la, weights.data(), orig_row, kK, buf, sizeof buf) == 0,
                  "begin_reduced_slot on slot 1 while slot 0 is pending");
            const float* slot1 = nullptr;
            check(api.finish_slot(rdev, 1, &slot1, buf, sizeof buf) == 0 && slot1 != nullptr, "finish_slot 1");
            check(slot1 != nullptr && std::memcmp(slot1, oracle.data(), oracle.size() * sizeof(float)) == 0,
                  "slot 1's reduced rows match the FP32 oracle");
            const float* slot0 = nullptr;
            check(api.finish(rdev, &slot0, buf, sizeof buf) == 0 && slot0 != nullptr, "legacy finish after slot 1");
            check(slot0 != nullptr && std::memcmp(slot0, unreduced.data(), unreduced.size() * sizeof(float)) == 0,
                  "slot 0's rows survive slot 1's begin/finish");
            check(api.finish_slot(rdev, 1, &slot1, buf, sizeof buf) != 0, "finish_slot refuses a drained slot");
            check(api.begin_slot(rdev, 2, &la, buf, sizeof buf) != 0, "begin_slot refuses an unknown slot");
            check(api.begin_slot(rdev, 1, &la, buf, sizeof buf) == 0, "begin_slot on slot 1");
            check(api.finish_slot(rdev, 1, &slot1, buf, sizeof buf) == 0 && slot1 != nullptr,
                  "finish_slot 1 unreduced");
            check(slot1 != nullptr && std::memcmp(slot1, unreduced.data(), unreduced.size() * sizeof(float)) == 0,
                  "slot 1's unreduced rows match slot 0's oracle rows");

            // Q8_1 activation upload: the worker dequantizes the host blocks instead of copying FP32 x.
            std::vector<uint8_t> q8_x((size_t) kNTok * strata::kernels::q8_1_row_bytes(kH));
            strata::kernels::quantize_q8_1_rows_host(x.data(), kNTok, kH, q8_x.data());
            strata_helper_launch q8_la = la;
            q8_la.q8_x = q8_x.data();
            q8_la.q8_x_bytes = (int64_t) q8_x.size();
            check(api.begin(rdev, &q8_la, buf, sizeof buf) == 0, "begin with Q8_1 x upload");
            const float* q8_rows = nullptr;
            check(api.finish(rdev, &q8_rows, buf, sizeof buf) == 0 && q8_rows != nullptr,
                  "finish after Q8_1 x upload");
            double diff2 = 0.0, ref2 = 0.0;
            if (q8_rows) {
                for (size_t i = 0; i < unreduced.size(); ++i) {
                    diff2 += (double) (q8_rows[i] - unreduced[i]) * (q8_rows[i] - unreduced[i]);
                    ref2 += (double) unreduced[i] * unreduced[i];
                }
            }
            const double q8_l2 = std::sqrt(diff2 / (ref2 > 0.0 ? ref2 : 1.0));
            std::fprintf(stderr, "Q8_1 upload vs FP32 rows L2=%.6f\n", q8_l2);
            check(q8_rows != nullptr && q8_l2 < 0.02, "Q8_1 upload rows near FP32 oracle");

            // Zero-entry reduced launch must return zeroed n_tok * n_embd floats.
            strata_helper_launch empty_la = la;
            empty_la.n_groups = 0; empty_la.n_entries = 0;
            const int32_t zero_start[1] = {0};
            empty_la.start = zero_start;
            check(api.begin_reduced(rdev, &empty_la, weights.data(), nullptr, kK, buf, sizeof buf) == 0,
                  "begin_reduced with 0 entries");
            const float* red_zero = nullptr;
            check(api.finish(rdev, &red_zero, buf, sizeof buf) == 0 && red_zero != nullptr,
                  "reduced finish with 0 entries");
            const std::vector<float> zeros((size_t) (kNTok * kH), 0.0f);
            check(red_zero != nullptr && std::memcmp(red_zero, zeros.data(), zeros.size() * sizeof(float)) == 0,
                  "begin_reduced 0 entries returns zeros");

            // Bad arguments are rejected.
            const int32_t bad_orig[5] = {1, 20, 8, kNTok * kK, 4};
            check(api.begin_reduced(rdev, &la, weights.data(), bad_orig, kK, buf, sizeof buf) != 0,
                  "begin_reduced rejects out-of-range orig_row");
            check(api.begin_reduced(rdev, &la, weights.data(), orig_row, 0, buf, sizeof buf) != 0,
                  "begin_reduced rejects k <= 0");
            api.close(rdev);
        }
    }

    // the host slot table: admission, lookup, layer presence
    strata::core::HelperSlotTable t;
    t.open(4, 16, sizes);
    check(t.slot_of(1, 3) < 0, "empty table: not resident");
    check(t.admit(1, 3) == 0 && t.admit(2, 9) == 1 && t.admit(1, 4) == 2, "admit in order");
    check(t.admit(3, 0) < 0, "admit refuses when full");
    check(t.slot_of(1, 3) == 0 && t.slot_of(2, 9) == 1 && t.slot_of(1, 4) == 2 && t.slot_of(3, 0) < 0, "slot_of");
    check(t.layer_present(1) && t.layer_present(2) && !t.layer_present(0) && !t.layer_present(3), "layer presence");
    check(t.slot_of(99, 0) < 0 && t.slot_of(0, 99) < 0, "bounds");
    check(t.resident() == 3 && t.total_bytes() == 16384 && t.slot_bytes(1) == 8192, "sizes");
    std::fprintf(stderr, "%s\n", fails ? "helper_abi_test: FAILED" : "helper_abi_test: all checks passed");
    return fails ? 1 : 0;
}
