// tests/core/resident_foreign_helper_test.cpp - S2 (BACKLOG #7):
// --resident-cpu-experts (--resident-experts) paired with --helper-worker (ForeignExperts):
// 1. CLI validation accepts --resident-experts + --helper-worker while still refusing CUDA remote caches.
// 2. Helper-owned (layer, expert) pairs from ForeignExperts::table() are subtracted from FileExpertSource's
//    cache complement so only the unheld remainder is copied into RAM.
// 3. When primary ExpertCache + ForeignExperts hold 100% of experts, FileExpertSource allocates zero CPU
//    complement bytes and expert_pool_dispatch_multi still services ForeignExperts with no CPU pool misses.
//
// Runs on CPU (`CUDA_VISIBLE_DEVICES=-1`) using wrapped CUDA runtime calls (same pattern as
// split_lend_complement_test) and libstrata_helper_cpu_reference.
#include "strata/core/expert_source.hpp"
#include "strata/core/foreign_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

#ifndef STRATA_HELPER_CPU_REFERENCE_PATH
#define STRATA_HELPER_CPU_REFERENCE_PATH ""
#endif

#ifndef STRATA_BINARY_PATH
#define STRATA_BINARY_PATH ""
#endif

// ---- Wrapped CUDA runtime calls so the test executes deterministically on CPU.
extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t n) {
    *p = std::malloc(n);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    std::free(p);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemset(void* d, int v, size_t n) {
    std::memset(d, v, n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    std::memcpy(d, s, n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) {
    std::memcpy(d, s, n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize(void) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetLastError(void) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetDevice(int* d) {
    *d = 0;
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaSetDevice(int) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    *free_b = 64ull << 30;
    *total_b = 128ull << 30;
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned) {
    *p = std::malloc(n);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t __wrap_cudaFreeHost(void* p) {
    std::free(p);
    return cudaSuccess;
}

namespace fs = std::filesystem;

namespace {

constexpr int64_t kLayers = 2;
constexpr int64_t kExperts = 4;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct TempDirectory {
    fs::path path;

    explicit TempDirectory(const char* prefix) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / (std::string(prefix) + "-" + std::to_string(stamp));
        fs::create_directories(path);
    }

    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct ProcessResult {
    int exit_code = -1;
    std::string output;
};

ProcessResult run_process(const std::string& exe, const std::vector<std::string>& args) {
    int pipefd[2];
    require(::pipe(pipefd) == 0, "pipe() failed");
    const pid_t pid = ::fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char*>(exe.c_str()));
        for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(exe.c_str(), argv.data());
        ::_exit(127);
    }
    ::close(pipefd[1]);
    ProcessResult res;
    char buf[1024];
    for (;;) {
        const ssize_t n = ::read(pipefd[0], buf, sizeof buf);
        if (n <= 0) break;
        res.output.append(buf, (size_t) n);
    }
    ::close(pipefd[0]);
    int status = 0;
    require(::waitpid(pid, &status, 0) == pid, "waitpid() failed");
    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return res;
}

uint8_t truth_byte(int64_t l, int64_t e, size_t i) {
    // Valid small Q8_0 blocks: 2-byte fp16 scale (0x2c00 = 0.0625) followed by 32 small signed int8 codes.
    const size_t blk = i % 34;
    if (blk == 0) return 0x00u;
    if (blk == 1) return 0x2cu;
    return (uint8_t) (int8_t) ((int) ((i * 7u + (size_t) (l * kExperts + e) * 13u) % 9u) - 4);
}

struct TestRig {
    TempDirectory dir;
    std::vector<std::vector<uint8_t>> truth;
    strata::core::FileExpertSource src;
    strata::core::ExpertCache primary;
    strata::core::ForeignExperts foreign;
    std::shared_ptr<strata::core::HelperWorkerLibrary> lib;
    size_t blob = 0;

    explicit TestRig(const char* tag, int primary_slots,
                     const std::vector<std::pair<int32_t, int32_t>>& primary_pairs, int foreign_slots,
                     const std::vector<std::pair<int32_t, int32_t>>& ranked_pairs)
        : dir(tag) {
        std::string err;
        // Write native_experts.txt with Q8_0 (type 8) so helper compute runs native kernels without requiring AVX-512.
        constexpr int kQ8Type = 8;
        const int64_t gu_row = (strata::kernels::cpu::H / 32) * 34;
        const int64_t d_row = (strata::kernels::cpu::FF / 32) * 34;
        const size_t q8_blob = (size_t) (2 * strata::kernels::cpu::FF * gu_row + strata::kernels::cpu::H * d_row);
        {
            std::ofstream nt(dir.path / "native_experts.txt");
            nt << "# strata native experts v1: layer gu_type d_type offset blob_bytes\n";
            for (int64_t l = 0; l < kLayers; ++l) {
                const uint64_t off = (uint64_t) l * (uint64_t) kExperts * (uint64_t) q8_blob;
                nt << l << ' ' << kQ8Type << ' ' << kQ8Type << ' ' << off << ' ' << q8_blob << '\n';
            }
            require((bool) nt, "native_experts.txt fixture write failed");
        }
        require(strata::kernels::cpu::expert_layout_load(dir.path.string(), kLayers, kExperts, err), err);
        blob = (size_t) strata::kernels::cpu::expert_layout().blob_bytes(0);
        require(blob == q8_blob, "unexpected Q8_0 native blob size");
        truth.resize((size_t) (kLayers * kExperts));
        {
            std::ofstream out(dir.path / "experts.bin", std::ios::binary);
            for (int64_t l = 0; l < kLayers; ++l) {
                for (int64_t e = 0; e < kExperts; ++e) {
                    std::vector<uint8_t>& t = truth[(size_t) l * kExperts + e];
                    t.resize(blob);
                    for (size_t i = 0; i < blob; ++i) t[i] = truth_byte(l, e, i);
                    out.write((const char*) t.data(), (std::streamsize) blob);
                }
            }
            require((bool) out, "experts.bin fixture write failed");
        }
        require(src.open(dir.path.string(), kLayers, kExperts, err), err);
        require(primary.open(primary_slots, kLayers, kExperts, blob, err), err);
        for (const auto& [l, e] : primary_pairs) {
            const int32_t s = primary.admit(l, e);
            require(s >= 0 && primary.fill_slot_blocking(s, truth[(size_t) l * kExperts + e].data(), err), err);
        }
        const std::string helper_path = STRATA_HELPER_CPU_REFERENCE_PATH;
        require(!helper_path.empty(), "STRATA_HELPER_CPU_REFERENCE_PATH is not set");
        std::unique_ptr<strata::core::HelperWorkerLibrary> loaded = strata::core::HelperWorkerLibrary::load(helper_path, err);
        require(loaded != nullptr, err);
        lib = std::shared_ptr<strata::core::HelperWorkerLibrary>(std::move(loaded));
        std::vector<uint8_t> claimed((size_t) (kLayers * kExperts), 0);
        require(foreign.open(lib, 0, "helper0", foreign_slots, kLayers, kExperts, ranked_pairs, primary, src, claimed,
                             err, false),
                err);
    }

    std::vector<std::pair<int32_t, int32_t>> foreign_stage_pairs() const {
        std::vector<std::pair<int32_t, int32_t>> pairs;
        const auto& ft = foreign.table();
        for (int64_t l = 0; l < ft.n_layers(); ++l) {
            for (int64_t e = 0; e < ft.n_expert(); ++e) {
                if (ft.slot_of(l, e) >= 0) pairs.emplace_back((int32_t) l, (int32_t) e);
            }
        }
        return pairs;
    }
};

void test_cli_option_validation() {
    const std::string strata_exe = STRATA_BINARY_PATH;
    if (strata_exe.empty()) return;
    TempDirectory dir("strata-cli-opt-test");
    const fs::path profile_path = dir.path / "dummy.profile";
    {
        std::ofstream pf(profile_path);
        pf << "0 0\n";
    }
    const std::string helper_path = STRATA_HELPER_CPU_REFERENCE_PATH;

    // 1. CUDA remote expert caches must still be refused with --resident-experts.
    {
        const ProcessResult r = run_process(
            strata_exe,
            {"--resident-experts", "--expert-cache-device1", "10", "--expert-profile", profile_path.string()});
        require(r.exit_code == 2, "expected exit code 2 for --resident-experts + --expert-cache-device1");
        require(r.output.find("--resident-cpu-experts does not support remote expert caches") != std::string::npos,
                "expected remote cache refusal message, got: " + r.output);
    }
    {
        const ProcessResult r = run_process(
            strata_exe,
            {"--resident-cpu-experts", "--mmap-experts", "--expert-cache-device2", "10", "--expert-profile",
             profile_path.string()});
        require(r.exit_code == 2, "expected exit code 2 for --resident-cpu-experts + --expert-cache-device2");
        require(r.output.find("--resident-cpu-experts does not support remote expert caches") != std::string::npos,
                "expected secondary remote cache refusal message, got: " + r.output);
    }

    // 2. --resident-experts + --helper-worker must be accepted past option validation (failing only later on missing
    //    CUDA device / pack, never with the remote-cache error).
    {
        const ProcessResult r = run_process(
            strata_exe,
            {"--resident-experts", "--expert-cache", "4", "--expert-cache-helper", "4", "--helper-worker", helper_path,
             "--expert-profile", profile_path.string(), "--pack", (dir.path / "missing_pack").string()});
        require(r.output.find("does not support remote expert caches") == std::string::npos,
                "--resident-experts + --helper-worker was erroneously refused: " + r.output);
    }

    // 3. --expert-cache-remote-placement auto must be accepted past option validation.
    {
        const ProcessResult r = run_process(
            strata_exe,
            {"--expert-cache-remote-placement", "auto", "--pack", (dir.path / "missing_pack").string()});
        require(r.output.find("--expert-cache-remote-placement must be") == std::string::npos,
                "--expert-cache-remote-placement auto was erroneously refused: " + r.output);
    }
}

void test_foreign_helper_pairs_subtracted_from_complement() {
    // Primary holds 2 experts; foreign helper holds 3 experts; 3 experts remain on CPU.
    const std::vector<std::pair<int32_t, int32_t>> primary_pairs{{0, 0}, {1, 0}};
    const std::vector<std::pair<int32_t, int32_t>> ranked_pairs{{0, 1}, {0, 2}, {1, 1}, {0, 3}, {1, 2}, {1, 3}};
    TestRig rig("strata-res-foreign-partial", 2, primary_pairs, 3, ranked_pairs);
    require(rig.foreign.resident() == 3, "expected foreign helper to hold 3 experts");

    const std::vector<std::pair<int32_t, int32_t>> stage_pairs = rig.foreign_stage_pairs();
    require(stage_pairs.size() == 3, "expected 3 stage_pairs from foreign->table()");

    std::string err;
    require(rig.src.pin_cache_complement(rig.primary, err, false, stage_pairs, -1, 0, 0), err);
    require(rig.src.complement_ready(), "complement should be ready");
    require(rig.src.resident_bytes() == 3 * (uint64_t) rig.blob,
            "complement bytes should exclude both primary and foreign helper experts");

    std::vector<uint8_t> dst(rig.blob);
    for (int64_t l = 0; l < kLayers; ++l) {
        for (int64_t e = 0; e < kExperts; ++e) {
            const bool in_primary = rig.primary.slot_of(l, e) >= 0;
            const bool in_foreign = rig.foreign.table().slot_of(l, e) >= 0;
            const bool expected_ram = !in_primary && !in_foreign;
            require(rig.src.has_resident(l, e) == expected_ram,
                    "unexpected RAM residency state for (" + std::to_string(l) + "," + std::to_string(e) + ")");
            if (expected_ram) {
                require(rig.src.blob(l, e) == rig.src.resident_blob(l, e),
                        "remainder expert not served from RAM complement");
                require(rig.src.copy_blob(l, e, dst.data()) && dst == rig.truth[(size_t) l * kExperts + e],
                        "RAM complement bytes corrupted");
            }
        }
    }
    require(rig.src.file_reads() == 0, "complement reads should not hit the file fallback");
}

void test_full_gpu_plus_helper_coverage_zero_cpu_arena() {
    // Primary holds all 4 experts of layer 0; foreign helper holds all 4 experts of layer 1 (100% GPU+helper held).
    const std::vector<std::pair<int32_t, int32_t>> primary_pairs{{0, 0}, {0, 1}, {0, 2}, {0, 3}};
    const std::vector<std::pair<int32_t, int32_t>> ranked_pairs{{1, 0}, {1, 1}, {1, 2}, {1, 3}};
    TestRig rig("strata-res-foreign-full", 4, primary_pairs, 4, ranked_pairs);
    require(rig.foreign.resident() == 4, "expected foreign helper to hold all 4 remaining experts");

    const std::vector<std::pair<int32_t, int32_t>> stage_pairs = rig.foreign_stage_pairs();
    require(stage_pairs.size() == 4, "expected 4 stage_pairs from foreign->table()");

    std::string err;
    require(rig.src.pin_cache_complement(rig.primary, err, false, stage_pairs, -1, 0,
                                         strata::core::FileExpertSource::kResidentWhatFits),
            err);
    require(rig.src.complement_ready(), "zero-byte complement did not mark ready");
    require(rig.src.resident_bytes() == 0 && !rig.src.complement_pinned(),
            "100% GPU+helper coverage must allocate 0 CPU complement bytes");
    for (int64_t l = 0; l < kLayers; ++l) {
        for (int64_t e = 0; e < kExperts; ++e) {
            require(!rig.src.has_resident(l, e) && rig.src.resident_blob(l, e) == nullptr,
                    "no expert should sit in RAM when 100% are held by primary + helper");
        }
    }

    // Exercise the host dispatch path with zero CPU misses and no CPU arena/pool: ForeignExperts still services
    // layer 1 routed experts even when src holds 0 complement bytes and pool == nullptr.
    std::vector<int32_t> host_res((size_t) (kLayers * kExperts), strata::core::kNotResident);
    for (int64_t l = 0; l < kLayers; ++l) {
        for (int64_t e = 0; e < kExperts; ++e) host_res[(size_t) l * kExperts + e] = rig.primary.slot_of(l, e);
    }
    strata::core::ExpertDispatch d{};
    d.pool = nullptr;   // must never be touched when all routed misses are owned by ForeignExperts
    d.src = &rig.src;
    d.host_res = host_res.data();
    d.n_expert = kExperts;
    d.remote[0] = &rig.foreign;
    d.remote_count = 1;
    d.layers = 1;

    constexpr int64_t kNTok = 2;
    constexpr int64_t kK = 10;
    const int64_t n_embd = strata::kernels::cpu::H;
    std::vector<float> x((size_t) (kNTok * n_embd), 0.25f);
    std::vector<int32_t> ids;
    ids.reserve((size_t) (kNTok * kK));
    for (int64_t t = 0; t < kNTok; ++t) {
        for (int64_t j = 0; j < kK; ++j) ids.push_back((int32_t) ((t + j) % kExperts));
    }
    std::vector<float> out((size_t) (kNTok * kK * n_embd), 123.0f);

    strata::core::expert_pool_dispatch_multi(d, x.data(), ids.data(), kNTok, kK, out.data());
    require(!d.failed, std::string("expert_pool_dispatch_multi failed: ") + (d.fail ? d.fail : ""));
    require(d.multi_misses == 0, "expected 0 CPU expert misses when helper covers layer 1");
    require(d.offload_entries == kNTok * kK, "expected all entries serviced by helper offload");
    require(rig.foreign.computed() == kNTok * kK, "expected ForeignExperts to compute all routed entries");
    for (float v : out) require(std::isfinite(v), "non-finite output from helper dispatch");
}

void test_helper_aware_tail_skip() {
    // P5 (#25): With a helper active (remote_count == 1), tail-skip must skip unheld tail CPU misses
    // (rank >= 7 across all tokens) while NEVER skipping an expert held by the helper GPU.
    // Setup on layer 0:
    //   - Primary holds expert 0
    //   - Foreign helper holds expert 1 (routed at rank 8 >= 7!)
    //   - Unheld CPU misses: experts 2 and 3 (expert 2 routed at rank 0..6, expert 3 ONLY at rank 9 >= 7 -> skip!)
    // With kExperts = 4 in TestRig, expand to 10 experts on 1 layer by routing distinct experts?
    // Wait: kExperts = 4 fits k = 10 by repeating earlier experts on ranks 0..7 while placing expert 1 at rank 8
    // and expert 3 ONLY at rank 9 (never < 7)!
    const std::vector<std::pair<int32_t, int32_t>> primary_pairs{{0, 0}};
    const std::vector<std::pair<int32_t, int32_t>> ranked_pairs{{0, 1}};
    TestRig rig("strata-helper-tail-skip", 1, primary_pairs, 1, ranked_pairs);
    require(rig.foreign.resident() == 1 && rig.foreign.holds(0, 1), "helper must hold (0, 1)");

    // Build complement for unheld experts {2, 3} with NULL pool? Wait: unheld expert 2 WILL run on CPU pool!
    strata::kernels::cpu::ExpertPool pool(1, false, false);
    const std::vector<std::pair<int32_t, int32_t>> stage_pairs = rig.foreign_stage_pairs();
    std::string err;
    require(rig.src.pin_cache_complement(rig.primary, err, false, stage_pairs), err);

    std::vector<int32_t> host_res((size_t) (kLayers * kExperts), strata::core::kNotResident);
    host_res[0] = rig.primary.slot_of(0, 0);

    constexpr int64_t kNTok = 1;
    constexpr int64_t kK = 10;
    constexpr size_t kCap = 32;
    int32_t counts[3] = {0, 0, 0};
    int32_t start[kCap + 1] = {};
    int32_t dst[kCap] = {};
    int32_t tok[kCap] = {};
    unsigned long long ptr[kCap] = {};
    unsigned long long ptr2[kCap] = {};
    int32_t start2[kCap + 1] = {};
    strata::core::GpuPlanSink sink{};
    sink.counts = counts;
    sink.start = start;
    sink.dst = dst;
    sink.tok = tok;
    sink.ptr = ptr;
    sink.ptr2 = ptr2;
    sink.start2 = start2;
    sink.cap = (int64_t) kCap;

    strata::core::ExpertDispatch d{};
    d.pool = &pool;
    d.src = &rig.src;
    d.host_res = host_res.data();
    d.plan = &sink;
    d.n_expert = kExperts;
    d.remote[0] = &rig.foreign;
    d.remote_count = 1;
    d.layers = 0;

    // Routing order (k = 10):
    // ranks 0..6: primary expert 0 and unheld expert 2
    // rank 7:     expert 0 (primary)
    // rank 8:     expert 1 (helper-held -> must NOT be skipped!)
    // rank 9:     expert 3 (CPU miss, only appears at rank 9 >= 7 -> MUST be skipped!)
    const int32_t ids[kK] = {0, 2, 0, 2, 0, 2, 0, 0, 1, 3};
    const int64_t n_embd = strata::kernels::cpu::H;
    std::vector<float> x((size_t) n_embd, 0.25f);
    std::vector<float> out((size_t) (kK * n_embd), 99.0f);

    const int prev_rank = strata::core::tail_skip_rank();
    strata::core::set_tail_skip_rank(7);
    strata::core::expert_pool_dispatch_multi(d, x.data(), ids, kNTok, kK, out.data());
    strata::core::set_tail_skip_rank(prev_rank);

    require(!d.failed, std::string("helper tail-skip dispatch failed: ") + (d.fail ? d.fail : ""));
    require(d.tail_experts == 1 && d.tail_skipped == 1,
            "expected only CPU-missed tail expert 3 to be tail-skipped");
    require(rig.foreign.computed() == 1 && rig.foreign.owns(8),
            "helper-held expert at rank 8 must never be tail-skipped");
    require(d.multi_misses == 1, "expected only expert 2 to remain as a CPU miss");
    // Row 9 (skipped tail expert 3) must be zeroed cleanly, while helper row 8 and CPU row 1 are finite.
    for (int64_t i = 0; i < n_embd; ++i) {
        require(out[(size_t) (9 * n_embd + i)] == 0.0f, "skipped tail row must be zero");
        require(std::isfinite(out[(size_t) (8 * n_embd + i)]), "helper row must be finite");
        require(std::isfinite(out[(size_t) (1 * n_embd + i)]), "CPU miss row must be finite");
    }
}

}  // namespace

int main() {
    try {
        test_cli_option_validation();
        test_foreign_helper_pairs_subtracted_from_complement();
        test_full_gpu_plus_helper_coverage_zero_cpu_arena();
        test_helper_aware_tail_skip();
        std::cout << "resident_foreign_helper_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "resident_foreign_helper_test: " << error.what() << '\n';
        return 1;
    }
}
