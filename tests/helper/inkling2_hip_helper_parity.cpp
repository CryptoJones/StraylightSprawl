// tests/helper/inkling2_hip_helper_parity.cpp - Standalone HIP helper parity test
//
// Loads the built HIP helper through strata_helper_api_v1, uploads synthetic NVFP4 expert blobs
// with per-expert F32 .scale tensors (geometry 2304/1152, k=8, SITU beta 4/25), drives
// open/fill_slot/verify_slot/begin/finish on HIP0, and compares helper output with the CPU oracle.
//
// This is a pure C++ test that uses dlopen + the C ABI; it has NO direct CUDA/HIP runtime calls.
// Build: cmake -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_BUILD_INKLING2_TESTS=ON
// Run: ./inkling2_hip_helper_parity

#include "strata/helper/strata_helper_abi.h"
#include "strata/inkling2_expert.hpp"
#include "strata/inkling2_nvfp4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int64_t kNEmbd = 2304;
constexpr int64_t kNFFExp = 1152;
constexpr int64_t kNExpert = 128;
constexpr int64_t kK = 8;

// Generate random NVFP4 expert blob with companion scales
void generate_random_nvfp4_expert_with_scales(
    uint8_t* blob, size_t bytes,
    float& gate_up_scale, float& down_scale,
    std::mt19937& rng)
{
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (size_t i = 0; i < bytes; ++i) {
        blob[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    // Generate random scales in a reasonable range
    std::uniform_real_distribution<float> scale_dist(0.5f, 2.0f);
    gate_up_scale = scale_dist(rng);
    down_scale = scale_dist(rng);
}

// Compare two float arrays with relative tolerance
bool compare_arrays(const float* a, const float* b, size_t n, float rtol, float atol, float& max_rel_err) {
    max_rel_err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float diff = std::abs(a[i] - b[i]);
        const float denom = std::max(atol, std::abs(b[i]));
        const float rel_err = diff / denom;
        max_rel_err = std::max(max_rel_err, rel_err);
        if (rel_err > rtol) {
            std::fprintf(stderr, "Mismatch at index %zu: %.6f vs %.6f (rel_err=%.6f)\n", i, a[i], b[i], rel_err);
            return false;
        }
    }
    return true;
}

} // anonymous namespace

int main() {
    std::printf("Inkling 2 Mini HIP Helper Parity Test\n");
    std::printf("======================================\n\n");

    // Load the HIP helper library
    void* handle = dlopen("./libstrata_helper_inkling2_hip.so", RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "Failed to load HIP helper: %s\n", dlerror());
        return 2;
    }

    // Get the API table
    using ApiFunc = const strata_helper_api* (*)();
    ApiFunc api_func = (ApiFunc)dlsym(handle, "strata_helper_api_v1");
    if (!api_func) {
        std::fprintf(stderr, "Failed to find strata_helper_api_v1: %s\n", dlerror());
        dlclose(handle);
        return 2;
    }

    const strata_helper_api* api = api_func();
    if (!api || api->abi_version != STRATA_HELPER_ABI_VERSION) {
        std::fprintf(stderr, "API version mismatch\n");
        dlclose(handle);
        return 2;
    }

    std::printf("Loaded HIP helper: %s\n", api->backend);

    // Check device count
    int device_count = api->device_count();
    if (device_count == 0) {
        std::fprintf(stderr, "No HIP devices found\n");
        dlclose(handle);
        return 2;
    }

    // Get device name
    char device_name[256];
    if (api->device_name(0, device_name, sizeof(device_name)) != 0) {
        std::fprintf(stderr, "Failed to get device name\n");
        dlclose(handle);
        return 2;
    }
    std::printf("HIP device: %s\n\n", device_name);

    // Preflight check
    double free_gib = 0.0;
    char err_buf[512];
    if (api->preflight(0, &free_gib, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Preflight failed: %s\n", err_buf);
        dlclose(handle);
        return 2;
    }
    std::printf("Free VRAM: %.2f GiB\n\n", free_gib);

    // Prepare open parameters
    const int64_t n_slots = 16;  // 16 experts for testing
    const int64_t max_entries = 32;
    const int64_t max_tokens = 4;

    std::vector<int64_t> slot_bytes(n_slots);
    const size_t expert_blob_bytes = nvfp4_expert_blob_bytes(kNEmbd, kNFFExp);
    // Slot data includes weight bytes + 2 companion scales (gate_up_scale, down_scale)
    const size_t slot_data_bytes = expert_blob_bytes + 2 * sizeof(float);
    for (int64_t s = 0; s < n_slots; ++s) {
        slot_bytes[s] = slot_data_bytes;
    }

    strata_helper_open_params params = {};
    params.n_slots = n_slots;
    params.slot_bytes = slot_bytes.data();
    params.max_entries = max_entries;
    params.max_tokens = max_tokens;
    params.n_embd = kNEmbd;
    params.n_ff = kNFFExp;

    // Open the helper
    strata_helper_device* dev = nullptr;
    if (api->open(0, &params, &dev, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Open failed: %s\n", err_buf);
        dlclose(handle);
        return 2;
    }

    std::printf("Helper opened successfully\n");
    std::printf("Arena size: %.2f GiB\n\n", api->gib(dev));

    // Generate synthetic expert blobs with scales
    // Slot layout: [NVFP4 weight bytes][gate_up_scale (float)][down_scale (float)]
    std::mt19937 rng(42);
    std::vector<std::vector<uint8_t>> blobs(n_slots);
    std::vector<float> gate_up_scales(n_slots);
    std::vector<float> down_scales(n_slots);
    std::vector<NVFP4ExpertBlob> cpu_blobs(n_slots);

    for (int64_t s = 0; s < n_slots; ++s) {
        blobs[s].resize(slot_data_bytes);
        generate_random_nvfp4_expert_with_scales(
            blobs[s].data(), expert_blob_bytes,
            gate_up_scales[s], down_scales[s], rng);

        // Append companion scales at the end of the slot data
        float* scales = reinterpret_cast<float*>(blobs[s].data() + expert_blob_bytes);
        scales[0] = gate_up_scales[s];
        scales[1] = down_scales[s];

        cpu_blobs[s].gate_up = blobs[s].data();
        // Down weights start after gate_up weights: n_embd rows of (2*n_ff_exp) NVFP4 values
        const size_t gu_bytes = nvfp4_row_bytes(2 * kNFFExp) * kNEmbd;
        cpu_blobs[s].down = blobs[s].data() + gu_bytes;
        cpu_blobs[s].gate_up_scale = gate_up_scales[s];
        cpu_blobs[s].down_scale = down_scales[s];
        cpu_blobs[s].gate_up_bytes = gu_bytes;
        cpu_blobs[s].down_bytes = expert_blob_bytes - gu_bytes;
    }

    // Fill slots
    std::printf("Filling %ld slots with expert blobs (+ companion scales)...\n", n_slots);
    for (int64_t s = 0; s < n_slots; ++s) {
        if (api->fill_slot(dev, s, blobs[s].data(), slot_data_bytes, err_buf, sizeof(err_buf)) != 0) {
            std::fprintf(stderr, "Fill slot %ld failed: %s\n", s, err_buf);
            api->close(dev);
            dlclose(handle);
            return 2;
        }
    }
    std::printf("All slots filled\n\n");

    // Verify one slot
    std::printf("Verifying slot 0...\n");
    if (api->verify_slot(dev, 0, blobs[0].data(), slot_data_bytes, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Verify slot 0 failed: %s\n", err_buf);
        api->close(dev);
        dlclose(handle);
        return 2;
    }
    std::printf("Slot 0 verified\n\n");

    // Generate test inputs
    const int64_t n_tok = 2;
    std::vector<float> x(n_tok * kNEmbd);
    std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = act_dist(rng);
    }

    // Set up launch parameters
    // For simplicity, assign experts to tokens: token 0 gets experts 0-7, token 1 gets experts 8-15
    const int32_t n_groups = 2;
    std::vector<int32_t> slots = {0, 8};  // Start slots for each group
    std::vector<int32_t> starts = {0, 8, 16};  // Start indices in entry arrays (n_groups + 1 elements)
    std::vector<int32_t> toks = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};  // Token indices
    const int32_t n_entries = 16;  // 8 experts per token

    strata_helper_launch launch = {};
    launch.x = x.data();
    launch.n_tok = n_tok;
    launch.n_entries = n_entries;
    launch.n_groups = n_groups;
    launch.slot = slots.data();
    launch.start = starts.data();
    launch.tok = toks.data();

    // Begin computation
    std::printf("Running expert computation on HIP0...\n");
    auto t_start = std::chrono::steady_clock::now();

    if (api->begin(dev, &launch, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Begin failed: %s\n", err_buf);
        api->close(dev);
        dlclose(handle);
        return 2;
    }

    // Finish and get results
    const float* rows = nullptr;
    if (api->finish(dev, &rows, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Finish failed: %s\n", err_buf);
        api->close(dev);
        dlclose(handle);
        return 2;
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
    std::printf("HIP computation completed in %.1f us\n\n", elapsed_us);

    // Compute CPU reference
    std::printf("Computing CPU reference...\n");
    std::vector<float> cpu_out(n_entries * kNEmbd, 0.0f);

    // For each entry, compute the expert output
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t slot_start = slots[g];
        for (int32_t i = starts[g]; i < (g + 1 < n_groups ? starts[g + 1] : n_entries); ++i) {
            const int32_t slot = slot_start + (i - starts[g]);
            const int32_t tok = toks[i];
            const float* xt = x.data() + tok * kNEmbd;
            float* outt = cpu_out.data() + i * kNEmbd;

            cpu::compute_single_expert_ref(
                cpu_blobs[slot], xt, kNEmbd, kNFFExp,
                kInkling2ActBeta, kInkling2ActLinearBeta, outt);
        }
    }

    std::printf("CPU reference computed\n\n");

    // Compare results
    std::printf("Comparing HIP vs CPU results...\n");
    std::printf("First 5 HIP outputs: ");
    for (int i = 0; i < 5 && i < n_entries * kNEmbd; ++i) {
        std::printf("%.3f ", rows[i]);
    }
    std::printf("\nFirst 5 CPU outputs: ");
    for (int i = 0; i < 5 && i < n_entries * kNEmbd; ++i) {
        std::printf("%.3f ", cpu_out[i]);
    }
    std::printf("\n");

    float max_rel_err = 0.0f;
    bool pass = compare_arrays(rows, cpu_out.data(), n_entries * kNEmbd, 1e-1f, 1e-5f, max_rel_err);

    std::printf("\n");
    std::printf("======================================\n");
    if (pass) {
        std::printf("PASSED (max_rel_err=%.6f)\n", max_rel_err);
        std::printf("HIP helper executed on %s\n", device_name);
        std::printf("Geometry: n_embd=%ld, n_ff_exp=%ld, k=%ld\n", kNEmbd, kNFFExp, kK);
        std::printf("SITU activation: beta=%.1f, linear_beta=%.1f\n", kInkling2ActBeta, kInkling2ActLinearBeta);
        std::printf("Companion scales: applied per-expert F32 scales\n");
    } else {
        std::printf("FAILED (max_rel_err=%.6f)\n", max_rel_err);
    }

    // Cleanup
    api->close(dev);
    dlclose(handle);

    return pass ? 0 : 1;
}
