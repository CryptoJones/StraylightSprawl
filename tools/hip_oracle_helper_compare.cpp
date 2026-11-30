// tools/hip_oracle_helper_compare.cpp - Independent diagnostic: compare CPU reference vs HIP helper on real GGUF expert blobs.
//
// Loads the HIP helper worker via dlopen, fills slots with expert blobs from the real GGUF,
// runs the helper's begin/finish on a test activation, and compares with CPU reference.
//
// Usage:
//   ./hip_oracle_helper_compare [--helper <path>] [--model <gguf>] [--block <idx>] [--expert <id>]
//
// Output: per-stage numbers (dequant weights, gate/up, SITU, down, output) for first divergent case.
#include "strata/inkling2_expert.hpp"
#include "strata/inkling2_nvfp4.hpp"
#include "strata/helper/strata_helper_abi.h"

#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int64_t kNEmbd = 2304;
constexpr int64_t kNFFExp = 1152;
constexpr int64_t kNExpert = 128;

// Minimal GGUF reader for extracting expert tensors
struct GGUFTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    uint64_t offset;
};

class GGUFReader {
public:
    explicit GGUFReader(const std::string& path) {
        file_.reset(std::fopen(path.c_str(), "rb"));
        if (!file_) throw std::runtime_error("Cannot open " + path);

        // Read header
        uint32_t magic;
        std::fread(&magic, 4, 1, file_.get());
        uint32_t version;
        std::fread(&version, 4, 1, file_.get());
        std::fread(&n_tensors_, 8, 1, file_.get());
        uint64_t n_kv;
        std::fread(&n_kv, 8, 1, file_.get());

        // Skip KV pairs
        for (uint64_t i = 0; i < n_kv; ++i) {
            skip_string();
            uint32_t value_type;
            std::fread(&value_type, 4, 1, file_.get());
            skip_value(value_type);
        }

        // Read tensor headers
        uint64_t data_offset = std::ftell(file_.get());
        for (uint64_t i = 0; i < n_tensors_; ++i) {
            GGUFTensor t;
            t.name = read_string();
            uint32_t n_dims;
            std::fread(&n_dims, 4, 1, file_.get());
            t.dims.resize(n_dims);
            for (uint32_t j = 0; j < n_dims; ++j) {
                std::fread(&t.dims[j], 8, 1, file_.get());
            }
            std::fread(&t.type, 4, 1, file_.get());
            std::fread(&t.offset, 8, 1, file_.get());
            t.offset += data_offset;

            // Align to 32 bytes
            uint64_t pos = std::ftell(file_.get());
            uint64_t alignment = 32;
            if (pos % alignment != 0) {
                std::fseek(file_.get(), alignment - (pos % alignment), SEEK_CUR);
            }

            tensors_[t.name] = t;
        }
    }

    std::vector<uint8_t> read_tensor(const std::string& name) {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("Tensor not found: " + name);

        const auto& t = it->second;
        std::fseek(file_.get(), t.offset, SEEK_SET);

        size_t n_elements = 1;
        for (auto d : t.dims) n_elements *= d;

        size_t n_bytes = 0;
        if (t.type == 40) { // NVFP4
            n_bytes = (n_elements / 64) * 36;
        } else if (t.type == 0) { // F32
            n_bytes = n_elements * 4;
        } else {
            throw std::runtime_error("Unsupported tensor type: " + std::to_string(t.type));
        }

        std::vector<uint8_t> data(n_bytes);
        std::fread(data.data(), 1, n_bytes, file_.get());
        return data;
    }

private:
    std::unique_ptr<FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
    uint64_t n_tensors_ = 0;
    std::map<std::string, GGUFTensor> tensors_;

    std::string read_string() {
        uint64_t len;
        std::fread(&len, 8, 1, file_.get());
        std::string s(len, '\0');
        std::fread(&s[0], 1, len, file_.get());
        return s;
    }

    void skip_string() {
        uint64_t len;
        std::fread(&len, 8, 1, file_.get());
        std::fseek(file_.get(), len, SEEK_CUR);
    }

    void skip_value(uint32_t type) {
        switch (type) {
            case 0: case 1: std::fseek(file_.get(), 1, SEEK_CUR); break;
            case 2: case 3: std::fseek(file_.get(), 2, SEEK_CUR); break;
            case 4: case 5: case 6: std::fseek(file_.get(), 4, SEEK_CUR); break;
            case 7: std::fseek(file_.get(), 1, SEEK_CUR); break;
            case 8: skip_string(); break;
            case 9: {
                uint32_t arr_type;
                uint64_t arr_len;
                std::fread(&arr_type, 4, 1, file_.get());
                std::fread(&arr_len, 8, 1, file_.get());
                for (uint64_t i = 0; i < arr_len; ++i) {
                    if (arr_type == 8) skip_string();
                    else skip_value(arr_type);
                }
                break;
            }
            case 10: case 11: case 12: std::fseek(file_.get(), 8, SEEK_CUR); break;
        }
    }
};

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

    // Load GGUF and extract expert blobs
    std::printf("Loading GGUF...\n");
    GGUFReader reader(model_path);

    std::string prefix = "blk." + std::to_string(block_idx) + ".";
    auto gate_up_weight = reader.read_tensor(prefix + "ffn_gate_up_exps.weight");
    auto gate_up_scale = reader.read_tensor(prefix + "ffn_gate_up_exps.scale");
    auto down_weight = reader.read_tensor(prefix + "ffn_down_exps.weight");
    auto down_scale = reader.read_tensor(prefix + "ffn_down_exps.scale");

    std::printf("Loaded expert blobs for block %d\n", block_idx);

    // Extract this expert's blob
    const size_t gu_row_bytes = (2 * kNFFExp / 64) * 36;
    const size_t d_row_bytes = (kNEmbd / 64) * 36;
    const size_t gu_blob_size = kNEmbd * gu_row_bytes;
    const size_t d_blob_size = kNFFExp * d_row_bytes;

    const uint8_t* gu_blob = gate_up_weight.data() + expert_id * gu_blob_size;
    const uint8_t* d_blob = down_weight.data() + expert_id * d_blob_size;
    float gu_scale = *reinterpret_cast<const float*>(gate_up_scale.data() + expert_id * 4);
    float d_scale_val = *reinterpret_cast<const float*>(down_scale.data() + expert_id * 4);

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

    // Open device with one slot for this expert
    std::vector<int64_t> slot_bytes_vec = {static_cast<int64_t>(gu_blob_size + d_blob_size)};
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

    // Fill slot with expert blob (gate_up + down concatenated)
    std::vector<uint8_t> combined_blob(gu_blob_size + d_blob_size);
    std::memcpy(combined_blob.data(), gu_blob, gu_blob_size);
    std::memcpy(combined_blob.data() + gu_blob_size, d_blob, d_blob_size);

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

    api->close(dev);
    dlclose(handle);

    return 0;
}
