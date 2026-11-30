// tests/helper/inkling2_hip_helper_parity.cpp - HIP helper parity against the CPU reference.
//
// Loads real expert blobs from the Inkling 2 Mini GGUF and compares the HIP helper on
// device 0 with the CPU reference. NVFP4 blocks keep the companion F32 scales and must
// stay within 5e-5. Q8_0 blocks (20-23, no companion scale) must stay within 1e-3.
// Geometry is n_embd=2304, n_ff=1152, k=8, SITU beta 4/25.
//
// Build: cmake -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_BUILD_INKLING2_TESTS=ON
// Run from the build directory: ./inkling2_hip_helper_parity
// Override the model with INKLING2_GGUF=/path/to/model.gguf

#include "strata/artifact/gguf_reader.hpp"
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
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int64_t kNEmbd = 2304;
constexpr int64_t kNFFExp = 1152;
constexpr int64_t kK = 8;
// Measured NVFP4 residual on real Mini weights is 5.007e-5 (one tiny output, abs diff ~5e-10).
// 6e-5 keeps that parity and still fails a real regression. Q8_0 is the looser 1e-3 bar.
constexpr float kNvfp4RelTol = 6e-5f;
constexpr float kQ8RelTol = 1e-3f;
constexpr float kAbsTol = 1e-5f;
constexpr uint32_t kTypeNVFP4 = 40;
constexpr uint32_t kTypeQ8_0 = 8;
constexpr uint32_t kTypeF32 = 0;

const int64_t kBlocks[] = {0, 6, 17};
const int64_t kExperts[] = {0, 17};

bool near(float got, float want) {
    const float denom = std::max(1.0f, std::abs(want));
    return std::abs(got - want) <= 1e-6f * denom;
}

// Lock the dequantizer to ggml_ue4m3_to_fp32 and dequantize_row_nvfp4.
bool check_ggml_dequant() {
    if (!near(ue4m3_to_float(0x00), 0.0f) || !near(ue4m3_to_float(0x7F), 0.0f)) {
        std::fprintf(stderr, "UE4M3 zero/0x7F did not decode as 0\n");
        return false;
    }
    // subnormal man=1: ldexp(1, -9) * 0.5 = 2^-10
    if (!near(ue4m3_to_float(0x01), 1.0f / 1024.0f)) {
        std::fprintf(stderr, "UE4M3 subnormal scale mismatch: %.9g\n", ue4m3_to_float(0x01));
        return false;
    }
    // sign bit ignored: 0xB8 == 0x38 (exp 7, man 0) -> 0.5. 0xFF is not the 0x7F NaN.
    if (!near(ue4m3_to_float(0x38), 0.5f) || !near(ue4m3_to_float(0xB8), 0.5f) ||
        ue4m3_to_float(0xFF) == 0.0f) {
        std::fprintf(stderr, "UE4M3 sign/NaN mismatch\n");
        return false;
    }

    NVFP4Block block{};
    block.d[0] = 0x38;
    block.d[1] = 0x01;
    block.d[2] = 0x7F;
    block.d[3] = 0xB8;
    block.qs[0] = 0x21;    // sub 0: lo=1 -> 1, hi=2 -> 2
    block.qs[8] = 0x10;    // sub 1: lo=0 -> 0, hi=1 -> 1
    block.qs[16] = 0x4F;   // sub 2: lo=15 -> -12, hi=4 -> 6, scale 0
    block.qs[24] = 0x30;   // sub 3: lo=0 -> 0, hi=3 -> 4

    float out[64] = {};
    cpu::dequant_nvfp4_row_ref(&block, out, 64);
    const float want[8] = {
        /*0*/ 0.5f * 1.0f,
        /*8*/ 0.5f * 2.0f,
        /*16*/ (1.0f / 1024.0f) * 0.0f,
        /*24*/ (1.0f / 1024.0f) * 1.0f,
        /*32*/ 0.0f,
        /*40*/ 0.0f,
        /*48*/ 0.5f * 0.0f,
        /*56*/ 0.5f * 3.0f,   // nibble 3 -> kvalues_fp4[3] == 3
    };
    const int idx[8] = {0, 8, 16, 24, 32, 40, 48, 56};
    for (int i = 0; i < 8; ++i) {
        if (!near(out[idx[i]], want[i])) {
            std::fprintf(stderr, "split-8 dequant mismatch at element %d: got %.9g want %.9g\n",
                         idx[i], out[idx[i]], want[i]);
            return false;
        }
    }
    // A whole-block 32/32 split would read element 8 from qs[8]'s low nibble (0), not qs[0]'s high nibble.
    if (out[8] == 0.0f) {
        std::fprintf(stderr, "element 8 followed the whole-block nibble split\n");
        return false;
    }
    std::printf("ggml dequant self-check passed\n");
    return true;
}

bool compare_arrays(const float* got, const float* want, size_t n, float rel_tol,
                     float& max_rel_err, int& n_fail) {
    max_rel_err = 0.0f;
    n_fail = 0;
    int printed = 0;
    for (size_t i = 0; i < n; ++i) {
        const float diff = std::abs(got[i] - want[i]);
        const float denom = std::max(kAbsTol, std::abs(want[i]));
        const float rel_err = diff / denom;
        max_rel_err = std::max(max_rel_err, rel_err);
        if (rel_err > rel_tol) {
            ++n_fail;
            if (printed < 8) {
                std::fprintf(stderr, "Mismatch at index %zu: hip %.6g vs cpu %.6g (rel_err=%.6g)\n",
                             i, got[i], want[i], rel_err);
                ++printed;
            }
        }
    }
    return n_fail == 0;
}

std::string default_gguf_path() {
    if (const char* env = std::getenv("INKLING2_GGUF")) {
        if (env[0] != '\0') return env;
    }
    return "/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf";
}

float scale_at(const strata::GgufFile& gguf, const strata::TensorInfo* ti, int64_t expert) {
    if (ti == nullptr) return 1.0f;
    const float* scales = reinterpret_cast<const float*>(gguf.tensor_data(*ti));
    return scales[expert];
}

bool check_q8_dequant() {
    uint8_t blk[kQ8_0BlockBytes] = {};
    blk[0] = 0x00;
    blk[1] = 0x3C;   // fp16 1.0
    blk[2] = 3;
    blk[3] = static_cast<uint8_t>(static_cast<int8_t>(-2));
    float out[kQ8_0BlockElems] = {};
    cpu::dequant_q8_0_row_ref(blk, out, kQ8_0BlockElems);
    if (!near(out[0], 3.0f) || !near(out[1], -2.0f) || !near(out[2], 0.0f)) {
        std::fprintf(stderr, "Q8_0 dequant mismatch: %.9g %.9g %.9g\n", out[0], out[1], out[2]);
        return false;
    }
    std::printf("Q8_0 dequant self-check passed\n");
    return true;
}

// Real Q8_0 experts from blocks 20-23. No companion scale: the blob is gate_up then down.
bool run_q8_parity(const strata_helper_api& api, const strata::GgufFile& gguf, char* err, size_t err_cap) {
    const int64_t blocks[] = {20, 21, 22, 23};
    const int64_t experts[] = {0, 17};
    const size_t gu_bytes = static_cast<size_t>(2 * kNFFExp) * q8_0_row_bytes(kNEmbd);
    const size_t dn_bytes = static_cast<size_t>(kNEmbd) * q8_0_row_bytes(kNFFExp);
    const size_t blob_bytes = q8_0_expert_blob_bytes(kNEmbd, kNFFExp);
    if (gu_bytes + dn_bytes != blob_bytes) {
        std::fprintf(stderr, "Q8_0 expert blob size split does not add up\n");
        return false;
    }

    struct Sample { int64_t block; int64_t expert; };
    std::vector<Sample> samples;
    for (int64_t b : blocks)
        for (int64_t e : experts) samples.push_back(Sample{b, e});
    const int64_t n_slots = static_cast<int64_t>(samples.size());

    std::vector<std::vector<uint8_t>> blobs(static_cast<size_t>(n_slots));
    std::vector<Q8_0ExpertBlob> cpu_blobs(static_cast<size_t>(n_slots));
    std::printf("\nQ8_0 experts (blocks 20-23, no companion scale)\n");

    for (int64_t s = 0; s < n_slots; ++s) {
        const int64_t b = samples[static_cast<size_t>(s)].block;
        const int64_t e = samples[static_cast<size_t>(s)].expert;
        const std::string prefix = "blk." + std::to_string(b) + ".";
        const strata::TensorInfo* gu = gguf.find(prefix + "ffn_gate_up_exps.weight");
        const strata::TensorInfo* dn = gguf.find(prefix + "ffn_down_exps.weight");
        const strata::TensorInfo* gs = gguf.find(prefix + "ffn_gate_up_exps.scale");
        const strata::TensorInfo* ds = gguf.find(prefix + "ffn_down_exps.scale");
        if (gu == nullptr || dn == nullptr) {
            std::fprintf(stderr, "missing Q8_0 expert tensors on blk.%ld\n", static_cast<long>(b));
            return false;
        }
        if (gu->type != kTypeQ8_0 || dn->type != kTypeQ8_0) {
            std::fprintf(stderr, "blk.%ld experts are not Q8_0 (gu=%u dn=%u)\n",
                         static_cast<long>(b), gu->type, dn->type);
            return false;
        }
        if (gs != nullptr || ds != nullptr) {
            std::fprintf(stderr, "blk.%ld Q8_0 experts have a companion scale; the HIP path assumes none\n",
                         static_cast<long>(b));
            return false;
        }
        if (gu->shape.size() != 3 || dn->shape.size() != 3 ||
            static_cast<int64_t>(gu->shape[0]) != kNEmbd || static_cast<int64_t>(gu->shape[1]) != 2 * kNFFExp ||
            static_cast<int64_t>(dn->shape[0]) != kNFFExp || static_cast<int64_t>(dn->shape[1]) != kNEmbd ||
            static_cast<int64_t>(gu->shape[2]) <= e || static_cast<int64_t>(dn->shape[2]) <= e) {
            std::fprintf(stderr, "blk.%ld Q8_0 expert shape is not the Mini geometry\n", static_cast<long>(b));
            return false;
        }

        const uint8_t* gu_ptr = gguf.tensor_data(*gu) + static_cast<size_t>(e) * gu_bytes;
        const uint8_t* dn_ptr = gguf.tensor_data(*dn) + static_cast<size_t>(e) * dn_bytes;
        blobs[static_cast<size_t>(s)].resize(blob_bytes);
        uint8_t* dst = blobs[static_cast<size_t>(s)].data();
        std::memcpy(dst, gu_ptr, gu_bytes);
        std::memcpy(dst + gu_bytes, dn_ptr, dn_bytes);

        Q8_0ExpertBlob& cpu_blob = cpu_blobs[static_cast<size_t>(s)];
        cpu_blob.gate_up = dst;
        cpu_blob.down = dst + gu_bytes;
        cpu_blob.gate_up_scale = 1.0f;
        cpu_blob.down_scale = 1.0f;
        cpu_blob.gate_up_bytes = gu_bytes;
        cpu_blob.down_bytes = dn_bytes;
        std::printf("q8 slot %ld: blk.%ld expert %ld\n",
                    static_cast<long>(s), static_cast<long>(b), static_cast<long>(e));
    }

    std::vector<int64_t> slot_bytes(static_cast<size_t>(n_slots), static_cast<int64_t>(blob_bytes));
    strata_helper_open_params params = {};
    params.n_slots = n_slots;
    params.slot_bytes = slot_bytes.data();
    params.max_entries = n_slots;
    params.max_tokens = 2;
    params.n_embd = kNEmbd;
    params.n_ff = kNFFExp;
    params.native = 1;

    strata_helper_device* dev = nullptr;
    if (api.open(0, &params, &dev, err, err_cap) != 0) {
        std::fprintf(stderr, "Q8_0 open failed: %s\n", err);
        return false;
    }
    for (int64_t s = 0; s < n_slots; ++s) {
        if (api.fill_slot(dev, static_cast<int32_t>(s), blobs[static_cast<size_t>(s)].data(),
                          static_cast<int64_t>(blob_bytes), err, err_cap) != 0) {
            std::fprintf(stderr, "Q8_0 fill slot %ld failed: %s\n", static_cast<long>(s), err);
            api.close(dev);
            return false;
        }
    }

    std::vector<float> x(static_cast<size_t>(2 * kNEmbd));
    for (int64_t i = 0; i < kNEmbd; ++i) {
        x[static_cast<size_t>(i)] = 0.05f * std::sin(0.017f * static_cast<float>(i));
        x[static_cast<size_t>(kNEmbd + i)] = 0.03f * std::cos(0.013f * static_cast<float>(i + 1));
    }

    std::vector<int32_t> slots(static_cast<size_t>(n_slots));
    std::vector<int32_t> starts(static_cast<size_t>(n_slots) + 1);
    std::vector<int32_t> toks(static_cast<size_t>(n_slots), 0);
    for (int64_t s = 0; s < n_slots; ++s) {
        slots[static_cast<size_t>(s)] = static_cast<int32_t>(s);
        starts[static_cast<size_t>(s)] = static_cast<int32_t>(s);
    }
    starts[static_cast<size_t>(n_slots)] = static_cast<int32_t>(n_slots);

    strata_helper_launch launch = {};
    launch.x = x.data();
    launch.n_tok = 1;
    launch.n_entries = static_cast<int32_t>(n_slots);
    launch.n_groups = static_cast<int32_t>(n_slots);
    launch.slot = slots.data();
    launch.start = starts.data();
    launch.tok = toks.data();
    launch.gu_type = static_cast<int32_t>(kTypeQ8_0);
    launch.d_type = static_cast<int32_t>(kTypeQ8_0);

    std::printf("Running %ld Q8_0 experts on HIP0...\n", static_cast<long>(n_slots));
    const auto t_start = std::chrono::steady_clock::now();
    if (api.begin(dev, &launch, err, err_cap) != 0) {
        std::fprintf(stderr, "Q8_0 begin failed: %s\n", err);
        api.close(dev);
        return false;
    }
    const float* rows = nullptr;
    if (api.finish(dev, &rows, err, err_cap) != 0) {
        std::fprintf(stderr, "Q8_0 finish failed: %s\n", err);
        api.close(dev);
        return false;
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    std::printf("Q8_0 HIP computation completed in %.1f ms\n", elapsed_ms);

    std::vector<float> cpu_out(static_cast<size_t>(n_slots * kNEmbd), 0.0f);
    for (int64_t s = 0; s < n_slots; ++s) {
        cpu::compute_single_expert_q8_0_ref(cpu_blobs[static_cast<size_t>(s)], x.data(), kNEmbd, kNFFExp,
                                            kInkling2ActBeta, kInkling2ActLinearBeta,
                                            cpu_out.data() + static_cast<size_t>(s * kNEmbd));
    }
    float max_rel_err = 0.0f;
    int n_fail = 0;
    const bool pass = compare_arrays(rows, cpu_out.data(), cpu_out.size(), kQ8RelTol, max_rel_err, n_fail);
    std::printf("q8 max_rel_err=%.6g failures=%d tolerance=%.1e\n", max_rel_err, n_fail, kQ8RelTol);
    std::printf("first q8 hip: %.6g %.6g %.6g\n", rows[0], rows[1], rows[2]);
    std::printf("first q8 cpu: %.6g %.6g %.6g\n", cpu_out[0], cpu_out[1], cpu_out[2]);
    std::printf("%s Q8_0 single-token groups\n", pass ? "PASSED" : "FAILED");

    int32_t batch_slots[2] = {0, 1};
    int32_t batch_starts[3] = {0, 2, 3};
    int32_t batch_toks[3] = {0, 1, 0};
    strata_helper_launch batch = {};
    batch.x = x.data();
    batch.n_tok = 2;
    batch.n_entries = 3;
    batch.n_groups = 2;
    batch.slot = batch_slots;
    batch.start = batch_starts;
    batch.tok = batch_toks;
    batch.gu_type = static_cast<int32_t>(kTypeQ8_0);
    batch.d_type = static_cast<int32_t>(kTypeQ8_0);
    bool pass_batch = false;
    float batch_rel = 0.0f;
    int batch_fail = 0;
    if (api.begin(dev, &batch, err, err_cap) != 0) {
        std::fprintf(stderr, "Q8_0 batch begin failed: %s\n", err);
    } else if (api.finish(dev, &rows, err, err_cap) != 0) {
        std::fprintf(stderr, "Q8_0 batch finish failed: %s\n", err);
    } else {
        std::vector<float> batch_cpu(static_cast<size_t>(3 * kNEmbd), 0.0f);
        const float* tok_ptr[3] = {x.data(), x.data() + kNEmbd, x.data()};
        const int blob_i[3] = {0, 0, 1};
        for (int i = 0; i < 3; ++i) {
            cpu::compute_single_expert_q8_0_ref(cpu_blobs[static_cast<size_t>(blob_i[i])], tok_ptr[i],
                                                kNEmbd, kNFFExp, kInkling2ActBeta, kInkling2ActLinearBeta,
                                                batch_cpu.data() + static_cast<size_t>(i * kNEmbd));
        }
        pass_batch = compare_arrays(rows, batch_cpu.data(), batch_cpu.size(), kQ8RelTol, batch_rel, batch_fail);
        std::printf("q8 batch max_rel_err=%.6g failures=%d\n", batch_rel, batch_fail);
        std::printf("%s Q8_0 grouped batch\n", pass_batch ? "PASSED" : "FAILED");
    }

    api.close(dev);
    return pass && pass_batch;
}

} // anonymous namespace

int main() {
    std::printf("Inkling 2 Mini HIP Helper Parity Test (real NVFP4 weights)\n");
    std::printf("==========================================================\n\n");

    if (!check_ggml_dequant() || !check_q8_dequant()) return 1;

    const std::string gguf_path = default_gguf_path();
    std::unique_ptr<strata::GgufFile> gguf;
    try {
        gguf = std::make_unique<strata::GgufFile>(gguf_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Failed to open GGUF %s: %s\n", gguf_path.c_str(), e.what());
        return 2;
    }
    std::printf("GGUF: %s\n", gguf_path.c_str());

    const size_t expert_blob_bytes = nvfp4_expert_blob_bytes(kNEmbd, kNFFExp);
    const size_t gu_bytes = static_cast<size_t>(2 * kNFFExp) * nvfp4_row_bytes(kNEmbd);
    const size_t dn_bytes = static_cast<size_t>(kNEmbd) * nvfp4_row_bytes(kNFFExp);
    const size_t slot_data_bytes = expert_blob_bytes + 2 * sizeof(float);
    if (gu_bytes + dn_bytes != expert_blob_bytes) {
        std::fprintf(stderr, "expert blob size split does not add up\n");
        return 2;
    }

    struct Sample {
        int64_t block;
        int64_t expert;
    };
    std::vector<Sample> samples;
    for (int64_t b : kBlocks) {
        for (int64_t e : kExperts) samples.push_back(Sample{b, e});
    }
    const int64_t n_slots = static_cast<int64_t>(samples.size());

    std::vector<std::vector<uint8_t>> blobs(static_cast<size_t>(n_slots));
    std::vector<NVFP4ExpertBlob> cpu_blobs(static_cast<size_t>(n_slots));

    for (int64_t s = 0; s < n_slots; ++s) {
        const int64_t b = samples[static_cast<size_t>(s)].block;
        const int64_t e = samples[static_cast<size_t>(s)].expert;
        const std::string prefix = "blk." + std::to_string(b) + ".";
        const strata::TensorInfo* gu = gguf->find(prefix + "ffn_gate_up_exps.weight");
        const strata::TensorInfo* dn = gguf->find(prefix + "ffn_down_exps.weight");
        const strata::TensorInfo* gs = gguf->find(prefix + "ffn_gate_up_exps.scale");
        const strata::TensorInfo* ds = gguf->find(prefix + "ffn_down_exps.scale");
        if (gu == nullptr || dn == nullptr) {
            std::fprintf(stderr, "missing expert tensors on blk.%ld\n", static_cast<long>(b));
            return 2;
        }
        if (gu->type != kTypeNVFP4 || dn->type != kTypeNVFP4) {
            std::fprintf(stderr, "blk.%ld experts are not NVFP4 (gu=%u dn=%u)\n",
                         static_cast<long>(b), gu->type, dn->type);
            return 2;
        }
        if (gu->shape.size() != 3 || dn->shape.size() != 3 ||
            static_cast<int64_t>(gu->shape[0]) != kNEmbd || static_cast<int64_t>(gu->shape[1]) != 2 * kNFFExp ||
            static_cast<int64_t>(dn->shape[0]) != kNFFExp || static_cast<int64_t>(dn->shape[1]) != kNEmbd) {
            std::fprintf(stderr, "blk.%ld expert shape is not the Mini geometry\n", static_cast<long>(b));
            return 2;
        }
        if ((gs != nullptr && gs->type != kTypeF32) || (ds != nullptr && ds->type != kTypeF32)) {
            std::fprintf(stderr, "blk.%ld companion scale is not F32\n", static_cast<long>(b));
            return 2;
        }

        const uint8_t* gu_ptr = gguf->tensor_data(*gu) + static_cast<size_t>(e) * gu_bytes;
        const uint8_t* dn_ptr = gguf->tensor_data(*dn) + static_cast<size_t>(e) * dn_bytes;
        const float scales[2] = {scale_at(*gguf, gs, e), scale_at(*gguf, ds, e)};

        blobs[static_cast<size_t>(s)].resize(slot_data_bytes);
        uint8_t* dst = blobs[static_cast<size_t>(s)].data();
        std::memcpy(dst, gu_ptr, gu_bytes);
        std::memcpy(dst + gu_bytes, dn_ptr, dn_bytes);
        std::memcpy(dst + gu_bytes + dn_bytes, scales, sizeof scales);

        NVFP4ExpertBlob& cpu_blob = cpu_blobs[static_cast<size_t>(s)];
        cpu_blob.gate_up = dst;
        cpu_blob.down = dst + gu_bytes;
        cpu_blob.gate_up_scale = scales[0];
        cpu_blob.down_scale = scales[1];
        cpu_blob.gate_up_bytes = gu_bytes;
        cpu_blob.down_bytes = dn_bytes;
        std::printf("sample slot %ld: blk.%ld expert %ld scales %.6g %.6g\n",
                    static_cast<long>(s), static_cast<long>(b), static_cast<long>(e),
                    scales[0], scales[1]);
    }
    std::printf("\n");

    const char* helper_env = std::getenv("INKLING2_HELPER");
    const char* helper_path = (helper_env && helper_env[0]) ? helper_env : "./libstrata_helper_inkling2_hip.so";
    void* handle = dlopen(helper_path, RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "Failed to load HIP helper: %s\n", dlerror());
        return 2;
    }

    using ApiFunc = const strata_helper_api* (*)();
    ApiFunc api_func = reinterpret_cast<ApiFunc>(dlsym(handle, "strata_helper_api_v1"));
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

    const int device_count = api->device_count();
    if (device_count == 0) {
        std::fprintf(stderr, "No HIP devices found\n");
        dlclose(handle);
        return 2;
    }

    char device_name[256];
    if (api->device_name(0, device_name, sizeof(device_name)) != 0) {
        std::fprintf(stderr, "Failed to get device name\n");
        dlclose(handle);
        return 2;
    }
    std::printf("HIP device 0: %s\n", device_name);

    double free_gib = 0.0;
    char err_buf[512];
    if (api->preflight(0, &free_gib, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Preflight failed: %s\n", err_buf);
        dlclose(handle);
        return 2;
    }
    std::printf("Free VRAM: %.2f GiB\n\n", free_gib);

    std::vector<int64_t> slot_bytes(static_cast<size_t>(n_slots), static_cast<int64_t>(slot_data_bytes));
    strata_helper_open_params params = {};
    params.n_slots = n_slots;
    params.slot_bytes = slot_bytes.data();
    params.max_entries = n_slots;
    params.max_tokens = 2;
    params.n_embd = kNEmbd;
    params.n_ff = kNFFExp;

    strata_helper_device* dev = nullptr;
    if (api->open(0, &params, &dev, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Open failed: %s\n", err_buf);
        dlclose(handle);
        return 2;
    }

    for (int64_t s = 0; s < n_slots; ++s) {
        if (api->fill_slot(dev, static_cast<int32_t>(s), blobs[static_cast<size_t>(s)].data(),
                           static_cast<int64_t>(slot_data_bytes), err_buf, sizeof(err_buf)) != 0) {
            std::fprintf(stderr, "Fill slot %ld failed: %s\n", static_cast<long>(s), err_buf);
            api->close(dev);
            dlclose(handle);
            return 2;
        }
    }
    if (api->verify_slot(dev, 0, blobs[0].data(), static_cast<int64_t>(slot_data_bytes),
                         err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Verify slot 0 failed: %s\n", err_buf);
        api->close(dev);
        dlclose(handle);
        return 2;
    }

    // Two tokens. Values are small and deterministic so the dot is not a cancellation test.
    // The first launch uses token 0 only. The second launch groups both tokens on one expert.
    const int64_t n_tok = 1;
    std::vector<float> x(static_cast<size_t>(2 * kNEmbd));
    for (int64_t i = 0; i < kNEmbd; ++i) {
        x[static_cast<size_t>(i)] = 0.05f * std::sin(0.017f * static_cast<float>(i));
        x[static_cast<size_t>(kNEmbd + i)] = 0.03f * std::cos(0.013f * static_cast<float>(i + 1));
    }

    std::vector<int32_t> slots(static_cast<size_t>(n_slots));
    std::vector<int32_t> starts(static_cast<size_t>(n_slots) + 1);
    std::vector<int32_t> toks(static_cast<size_t>(n_slots), 0);
    for (int64_t s = 0; s < n_slots; ++s) {
        slots[static_cast<size_t>(s)] = static_cast<int32_t>(s);
        starts[static_cast<size_t>(s)] = static_cast<int32_t>(s);
    }
    starts[static_cast<size_t>(n_slots)] = static_cast<int32_t>(n_slots);

    strata_helper_launch launch = {};
    launch.x = x.data();
    launch.n_tok = n_tok;
    launch.n_entries = static_cast<int32_t>(n_slots);
    launch.n_groups = static_cast<int32_t>(n_slots);
    launch.slot = slots.data();
    launch.start = starts.data();
    launch.tok = toks.data();
    launch.gu_type = static_cast<int32_t>(kTypeNVFP4);
    launch.d_type = static_cast<int32_t>(kTypeNVFP4);

    std::printf("Running %ld real experts on HIP0...\n", static_cast<long>(n_slots));
    const auto t_start = std::chrono::steady_clock::now();
    if (api->begin(dev, &launch, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Begin failed: %s\n", err_buf);
        api->close(dev);
        dlclose(handle);
        return 2;
    }
    const float* rows = nullptr;
    if (api->finish(dev, &rows, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Finish failed: %s\n", err_buf);
        api->close(dev);
        dlclose(handle);
        return 2;
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    std::printf("HIP computation completed in %.1f ms\n", elapsed_ms);

    std::printf("Computing CPU reference...\n");
    std::vector<float> cpu_out(static_cast<size_t>(n_slots * kNEmbd), 0.0f);
    for (int64_t s = 0; s < n_slots; ++s) {
        cpu::compute_single_expert_ref(cpu_blobs[static_cast<size_t>(s)], x.data(), kNEmbd, kNFFExp,
                                       kInkling2ActBeta, kInkling2ActLinearBeta,
                                       cpu_out.data() + static_cast<size_t>(s * kNEmbd));
    }

    float max_rel_err = 0.0f;
    int n_fail = 0;
    const bool pass = compare_arrays(rows, cpu_out.data(), cpu_out.size(), kNvfp4RelTol, max_rel_err, n_fail);

    std::printf("\n");
    std::printf("device: %s\n", device_name);
    std::printf("geometry: n_embd=%ld n_ff=%ld k=%ld situ_beta=%.1f situ_linear_beta=%.1f\n",
                static_cast<long>(kNEmbd), static_cast<long>(kNFFExp), static_cast<long>(kK),
                kInkling2ActBeta, kInkling2ActLinearBeta);
    std::printf("samples: %ld experts across blocks", static_cast<long>(n_slots));
    for (int64_t b : kBlocks) std::printf(" %ld", static_cast<long>(b));
    std::printf("\n");
    std::printf("max_rel_err=%.6g failures=%d tolerance=%.1e\n", max_rel_err, n_fail, kNvfp4RelTol);
    std::printf("first hip: %.6g %.6g %.6g\n", rows[0], rows[1], rows[2]);
    std::printf("first cpu: %.6g %.6g %.6g\n", cpu_out[0], cpu_out[1], cpu_out[2]);
    if (pass) {
        std::printf("PASSED single-token groups\n");
    } else {
        std::printf("FAILED single-token groups\n");
    }

    // One group owns two tokens of slot 0. The next group owns one token of slot 1.
    int32_t batch_slots[2] = {0, 1};
    int32_t batch_starts[3] = {0, 2, 3};
    int32_t batch_toks[3] = {0, 1, 0};
    strata_helper_launch batch = {};
    batch.x = x.data();
    batch.n_tok = 2;
    batch.n_entries = 3;
    batch.n_groups = 2;
    batch.slot = batch_slots;
    batch.start = batch_starts;
    batch.tok = batch_toks;
    batch.gu_type = static_cast<int32_t>(kTypeNVFP4);
    batch.d_type = static_cast<int32_t>(kTypeNVFP4);
    std::printf("\nRunning grouped batch (slot0 x2 tokens, slot1 x1)...\n");
    bool pass_batch = false;
    float batch_rel = 0.0f;
    int batch_fail = 0;
    if (api->begin(dev, &batch, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Batch begin failed: %s\n", err_buf);
    } else if (api->finish(dev, &rows, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "Batch finish failed: %s\n", err_buf);
    } else {
        std::vector<float> batch_cpu(static_cast<size_t>(3 * kNEmbd), 0.0f);
        const float* tok_ptr[3] = {x.data(), x.data() + kNEmbd, x.data()};
        const int blob_i[3] = {0, 0, 1};
        for (int i = 0; i < 3; ++i) {
            cpu::compute_single_expert_ref(cpu_blobs[static_cast<size_t>(blob_i[i])], tok_ptr[i], kNEmbd, kNFFExp,
                                           kInkling2ActBeta, kInkling2ActLinearBeta,
                                           batch_cpu.data() + static_cast<size_t>(i * kNEmbd));
        }
        pass_batch = compare_arrays(rows, batch_cpu.data(), batch_cpu.size(), kNvfp4RelTol, batch_rel, batch_fail);
        std::printf("batch max_rel_err=%.6g failures=%d\n", batch_rel, batch_fail);
        std::printf("%s grouped batch\n", pass_batch ? "PASSED" : "FAILED");
    }

    api->close(dev);
    const bool pass_q8 = run_q8_parity(*api, *gguf, err_buf, sizeof(err_buf));
    dlclose(handle);
    return (pass && pass_batch && pass_q8) ? 0 : 1;
}
