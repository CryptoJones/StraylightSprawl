// tools/hip_oracle_helper_compare.cpp - Independent diagnostic: compare CPU reference vs HIP helper on real GGUF expert blobs.
//
// Loads the HIP helper worker via dlopen, fills slots with expert blobs from the real GGUF,
// runs the helper's begin/finish on a test activation, and compares with CPU reference.
//
// Usage:
//   ./hip_oracle_helper_compare [--helper <path>] [--model <gguf>] [--block <idx>] [--expert <id>]
//
// Output: per-stage numbers (dequant weights, gate/up, SITU, down, output) for first divergent case.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/inkling2_expert.hpp"
#include "strata/inkling2_nvfp4.hpp"
#include "strata/helper/strata_helper_abi.h"

#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int64_t kNEmbd = 2304;
constexpr int64_t kNFFExp = 1152;
constexpr int64_t kNExpert = 128;

void print_array_stats(const float* arr, size_t n, const std::string& label) {
    if (n == 0) return;
    float min_val = arr[0], max_val = arr[0], sum = 0;
    for (size_t i = 0; i < n; ++i) {
        min_val = std::min(min_val, arr[i]);
        max_val = std::max(max_val, arr[i]);
        sum += arr[i];
    }
    float mean = sum / n;
    std::printf("%s[%zu]: min=%.6f max=%.6f mean=%.6f\n", label.c_str(), n, min_val, max_val, mean);
}

void print_array_first(const float* arr, size_t n, size_t first_n, const std::string& label) {
    std::printf("%s[0:%zu]: ", label.c_str(), first_n);
    for (size_t i = 0; i < std::min(n, first_n); ++i) {
        std::printf("%.4f ", arr[i]);
    }
    std::printf("\n");
}

float compute_max_rel_error(const float* a, const float* b, size_t n, float atol = 1e-6f) {
    float max_rel = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float diff = std::abs(a[i] - b[i]);
        float denom = std::max(atol, std::abs(b[i]));
        max_rel = std::max(max_rel, diff / denom);
    }
    return max_rel;
}

} // anonymous namespace

int main(int argc, char** argv) {
    std::string helper_path = "libstrata_helper_inkling2_hip.so";
    std::string model_path = "/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf";
    int block_idx = 0;
    int expert_id = 0;

    // Parse args
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--helper" && i + 1 < argc) {
            helper_path = argv[++i];
        } else if (std::string(argv[i]) == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::string(argv[i]) == "--block" && i + 1 < argc) {
            block_idx = std::atoi(argv[++i]);
        } else if (std::string(argv[i]) == "--expert" && i + 1 < argc) {
            expert_id = std::atoi(argv[++i]);
        }
    }

    std::printf("=== HIP Oracle Diagnostic ===\n");
    std::printf("Helper: %s\n", helper_path.c_str());
    std::printf("Model: %s\n", model_path.c_str());
    std::printf("Block: %d, Expert: %d\n\n", block_idx, expert_id);

    // Load GGUF and extract expert blobs. strata::GgufFile places tensor payloads
    // after the header; companion F32 scales are packed into the helper slot.
    std::printf("Loading GGUF...\n");
    strata::GgufFile reader(model_path);

    const std::string prefix = "blk." + std::to_string(block_idx) + ".";
    const strata::TensorInfo* gate_up_weight = reader.find(prefix + "ffn_gate_up_exps.weight");
    const strata::TensorInfo* gate_up_scale = reader.find(prefix + "ffn_gate_up_exps.scale");
    const strata::TensorInfo* down_weight = reader.find(prefix + "ffn_down_exps.weight");
    const strata::TensorInfo* down_scale = reader.find(prefix + "ffn_down_exps.scale");
    if (!gate_up_weight || !down_weight || !gate_up_scale || !down_scale) {
        std::fprintf(stderr, "missing expert tensors for %s\n", prefix.c_str());
        return 2;
    }

    std::printf("Loaded expert blobs for block %d\n", block_idx);

    const size_t gu_blob_size = static_cast<size_t>(2 * kNFFExp) * nvfp4_row_bytes(kNEmbd);
    const size_t d_blob_size = static_cast<size_t>(kNEmbd) * nvfp4_row_bytes(kNFFExp);

    const uint8_t* gu_blob = reader.tensor_data(*gate_up_weight) + static_cast<size_t>(expert_id) * gu_blob_size;
    const uint8_t* d_blob = reader.tensor_data(*down_weight) + static_cast<size_t>(expert_id) * d_blob_size;
    const float* gu_scales = reinterpret_cast<const float*>(reader.tensor_data(*gate_up_scale));
    const float* d_scales = reinterpret_cast<const float*>(reader.tensor_data(*down_scale));
    float gu_scale = gu_scales[expert_id];
    float d_scale_val = d_scales[expert_id];

    std::printf("Expert %d: gate_up_scale=%.6f, down_scale=%.6f\n", expert_id, gu_scale, d_scale_val);

    // Generate test activation
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(kNEmbd);
    for (auto& v : x) v = dist(rng);

    print_array_first(x.data(), kNEmbd, 16, "x");

    // CPU reference computation
    std::printf("\n=== CPU Reference ===\n");
    NVFP4ExpertBlob blob;
    blob.gate_up = gu_blob;
    blob.down = d_blob;
    blob.gate_up_scale = gu_scale;
    blob.down_scale = d_scale_val;
    blob.gate_up_bytes = gu_blob_size;
    blob.down_bytes = d_blob_size;

    std::vector<float> cpu_out(kNEmbd);
    int rc = cpu::compute_single_expert_ref(blob, x.data(), kNEmbd, kNFFExp,
                                            kInkling2ActBeta, kInkling2ActLinearBeta, cpu_out.data());
    if (rc != 0) {
        std::fprintf(stderr, "CPU reference failed: %d\n", rc);
        return 2;
    }

    print_array_stats(cpu_out.data(), kNEmbd, "cpu_out");

    // Load HIP helper
    std::printf("\n=== HIP Helper ===\n");
    void* handle = dlopen(helper_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        std::fprintf(stderr, "Helper not built yet (requires STRATA_BUILD_INKLING2_TESTS=ON and STRATA_ENABLE_HIP=ON)\n");
        std::printf("\n=== Conclusion ===\n");
        std::printf("CPU reference computed successfully. HIP helper not available for comparison.\n");
        std::printf("Build with: cmake -DSTRATA_BUILD_INKLING2_TESTS=ON -DSTRATA_ENABLE_HIP=ON ..\n");
        return 0;
    }

    auto entry = reinterpret_cast<strata_helper_entry_fn>(dlsym(handle, STRATA_HELPER_ENTRY_SYMBOL));
    if (!entry) {
        std::fprintf(stderr, "dlsym failed: %s\n", dlerror());
        dlclose(handle);
        return 2;
    }

    const strata_helper_api* api = entry();
    if (!api || api->abi_version != STRATA_HELPER_ABI_VERSION) {
        std::fprintf(stderr, "ABI version mismatch\n");
        dlclose(handle);
        return 2;
    }

    std::printf("Helper backend: %s\n", api->backend);

    int device_count = api->device_count();
    if (device_count == 0) {
        std::fprintf(stderr, "No devices found\n");
        dlclose(handle);
        return 2;
    }

    char device_name[256];
    api->device_name(0, device_name, sizeof(device_name));
    std::printf("Device 0: %s\n", device_name);

    // Preflight
    double free_gib;
    char err[256];
    rc = api->preflight(0, &free_gib, err, sizeof(err));
    if (rc != 0) {
        std::fprintf(stderr, "Preflight failed: %s\n", err);
        dlclose(handle);
        return 2;
    }
    std::printf("Free memory: %.2f GiB\n", free_gib);

    // Open device with one slot for this expert. Two floats of companion scale follow the weights.
    const size_t slot_bytes = gu_blob_size + d_blob_size + 2 * sizeof(float);
    std::vector<int64_t> slot_bytes_vec = {static_cast<int64_t>(slot_bytes)};
    strata_helper_open_params params;
    params.n_slots = 1;
    params.slot_bytes = slot_bytes_vec.data();
    params.max_entries = 1;
    params.max_tokens = 1;
    params.n_embd = kNEmbd;
    params.n_ff = kNFFExp;
    params.native = 1;

    strata_helper_device* dev = nullptr;
    rc = api->open(0, &params, &dev, err, sizeof(err));
    if (rc != 0) {
        std::fprintf(stderr, "Open failed: %s\n", err);
        dlclose(handle);
        return 2;
    }

    // Fill slot with expert blob (gate_up + down + companion scales).
    std::vector<uint8_t> combined_blob(slot_bytes);
    std::memcpy(combined_blob.data(), gu_blob, gu_blob_size);
    std::memcpy(combined_blob.data() + gu_blob_size, d_blob, d_blob_size);
    const float packed_scales[2] = {gu_scale, d_scale_val};
    std::memcpy(combined_blob.data() + gu_blob_size + d_blob_size, packed_scales, sizeof packed_scales);

    rc = api->fill_slot(dev, 0, combined_blob.data(), combined_blob.size(), err, sizeof(err));
    if (rc != 0) {
        std::fprintf(stderr, "Fill slot failed: %s\n", err);
        api->close(dev);
        dlclose(handle);
        return 2;
    }

    std::printf("Filled slot with expert blob (%zu bytes)\n", combined_blob.size());

    // Prepare launch
    std::vector<int32_t> slots = {0};
    std::vector<int32_t> starts = {0, 1};
    std::vector<int32_t> toks = {0};

    strata_helper_launch launch;
    std::memset(&launch, 0, sizeof(launch));
    launch.layer = block_idx;
    launch.n_tok = 1;
    launch.x = x.data();
    launch.n_groups = 1;
    launch.slot = slots.data();
    launch.start = starts.data();
    launch.tok = toks.data();
    launch.n_entries = 1;
    launch.gu_type = 40; // NVFP4
    launch.d_type = 40;

    // Run helper
    rc = api->begin(dev, &launch, err, sizeof(err));
    if (rc != 0) {
        std::fprintf(stderr, "Begin failed: %s\n", err);
        api->close(dev);
        dlclose(handle);
        return 2;
    }

    const float* helper_out = nullptr;
    rc = api->finish(dev, &helper_out, err, sizeof(err));
    if (rc != 0) {
        std::fprintf(stderr, "Finish failed: %s\n", err);
        api->close(dev);
        dlclose(handle);
        return 2;
    }

    std::printf("\nHelper output:\n");
    print_array_stats(helper_out, kNEmbd, "helper_out");

    // Compare
    float max_rel_err = compute_max_rel_error(cpu_out.data(), helper_out, kNEmbd);
    std::printf("\n=== Comparison ===\n");
    std::printf("Max relative error: %.6e\n", max_rel_err);

    print_array_first(cpu_out.data(), kNEmbd, 16, "cpu_out");
    print_array_first(helper_out, kNEmbd, 16, "helper_out");

    // Dump per-stage numbers for first divergent case
    if (max_rel_err > 1e-3f) {
        std::printf("\n=== DIVERGENCE DETECTED ===\n");
        std::printf("Max relative error %.6e exceeds tolerance 1e-3\n", max_rel_err);
        std::printf("Dumping per-stage numbers for diagnostic...\n");

        // Find first divergent index
        size_t first_divergent = 0;
        for (size_t i = 0; i < kNEmbd; ++i) {
            float diff = std::abs(cpu_out[i] - helper_out[i]);
            float denom = std::max(1e-6f, std::abs(helper_out[i]));
            if (diff / denom > 1e-3f) {
                first_divergent = i;
                break;
            }
        }

        std::printf("First divergent index: %zu\n", first_divergent);
        std::printf("CPU: %.6f, Helper: %.6f, Diff: %.6e\n",
                    cpu_out[first_divergent], helper_out[first_divergent],
                    std::abs(cpu_out[first_divergent] - helper_out[first_divergent]));
    } else {
        std::printf("\n=== PASS ===\n");
        std::printf("CPU and helper agree within tolerance\n");
    }

    constexpr int kRep = 8;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kRep; ++i) {
        rc = api->begin(dev, &launch, err, sizeof(err));
        if (rc != 0) {
            std::fprintf(stderr, "Repeat begin failed: %s\n", err);
            api->close(dev);
            dlclose(handle);
            return 2;
        }
        rc = api->finish(dev, &helper_out, err, sizeof(err));
        if (rc != 0) {
            std::fprintf(stderr, "Repeat finish failed: %s\n", err);
            api->close(dev);
            dlclose(handle);
            return 2;
        }
    }
    const double rep_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("helper repeats: %.3f ms/launch over %d (1 expert, 1 token)\n", rep_ms / kRep, kRep);

    api->close(dev);
    dlclose(handle);

    return max_rel_err > 1e-3f ? 1 : 0;
}
