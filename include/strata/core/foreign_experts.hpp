// include/strata/core/foreign_experts.hpp - Frankenstein: a helper expert tier on a worker library's device.
//
// The host side of a helper that lives behind strata/helper/strata_helper_abi.h: this class keeps the
// (layer, expert) -> slot table, picks which ranked experts the worker gets (the same rule RemoteExperts uses),
// fills and verifies them through the worker, and per layer turns the routed entries into grouped slot work the
// worker computes.  The worker's device runtime is its own; nothing of it reaches this translation unit.
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_geom.hpp"
#include "strata/core/expert_helper.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/helper/strata_helper_abi.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

class RemoteExpertOpt;

/// A loaded worker library.  One per path; several ForeignExperts may share it (several devices of one backend).
class HelperWorkerLibrary {
public:
    using BeginReducedFn = int (*)(strata_helper_device*, const strata_helper_launch*, const float*,
                                   const int32_t*, int32_t, char*, size_t);
    using BeginSlotFn = int (*)(strata_helper_device*, int32_t, const strata_helper_launch*, char*, size_t);
    using BeginReducedSlotFn = int (*)(strata_helper_device*, int32_t, const strata_helper_launch*, const float*,
                                       const int32_t*, int32_t, char*, size_t);
    using FinishSlotFn = int (*)(strata_helper_device*, int32_t, const float**, char*, size_t);
    using DevicePciBusIdFn = int (*)(int, char*, size_t);
    ~HelperWorkerLibrary();
    HelperWorkerLibrary(const HelperWorkerLibrary&) = delete;
    HelperWorkerLibrary& operator=(const HelperWorkerLibrary&) = delete;
    /// dlopen `path` and resolve its API table; null with `err` when it is not a worker of this ABI version.
    static std::unique_ptr<HelperWorkerLibrary> load(const std::string& path, std::string& err);
    const strata_helper_api& api() const { return *api_; }
    const std::string& path() const { return path_; }
    std::string backend() const { return api_->backend ? api_->backend : "?"; }
    uint32_t caps() const { return caps_; }
    bool supports_reduce() const { return (caps_ & STRATA_HELPER_CAP_REDUCE) != 0 && begin_reduced_ != nullptr; }
    BeginReducedFn begin_reduced_fn() const { return begin_reduced_; }
    bool supports_pipeline() const {
        return (caps_ & STRATA_HELPER_CAP_PIPELINE) != 0 && pipeline_slots_ >= 2 &&
               begin_slot_ != nullptr && begin_reduced_slot_ != nullptr && finish_slot_ != nullptr &&
               supports_reduce();
    }
    int32_t pipeline_slots() const { return pipeline_slots_; }
    BeginSlotFn begin_slot_fn() const { return begin_slot_; }
    BeginReducedSlotFn begin_reduced_slot_fn() const { return begin_reduced_slot_; }
    FinishSlotFn finish_slot_fn() const { return finish_slot_; }
    bool device_pci_bus_id(int device, std::string& bus_id) const;

private:
    HelperWorkerLibrary() = default;
    void* handle_ = nullptr;
    const strata_helper_api* api_ = nullptr;
    uint32_t caps_ = 0;
    BeginReducedFn begin_reduced_ = nullptr;
    int32_t pipeline_slots_ = 0;
    BeginSlotFn begin_slot_ = nullptr;
    BeginReducedSlotFn begin_reduced_slot_ = nullptr;
    FinishSlotFn finish_slot_ = nullptr;
    DevicePciBusIdFn device_pci_bus_id_ = nullptr;
    std::string path_;
};

/// The host-side slot table of a foreign cache: `(layer, expert)` -> slot, the sizes of the slots, and the layers
/// present.  What ExpertCache keeps beside its device arena, without the arena.
class HelperSlotTable {
public:
    void open(int64_t n_layers, int64_t n_expert, std::vector<int64_t> slot_bytes);
    void close();
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for (layer, expert); -1 when full.
    int32_t admit(int64_t layer, int64_t expert);
    int64_t slots() const { return (int64_t) bytes_.size(); }
    int64_t resident() const { return next_free_; }
    int64_t slot_bytes(int32_t slot) const { return bytes_[(size_t) slot]; }
    int64_t total_bytes() const { return total_; }
    bool layer_present(int64_t layer) const { return layer >= 0 && layer < n_layers_ && present_[(size_t) layer] != 0; }
    int64_t n_layers() const { return n_layers_; }
    int64_t n_expert() const { return n_expert_; }

private:
    int64_t n_layers_ = 0, n_expert_ = 0, next_free_ = 0, total_ = 0;
    std::vector<int32_t> residency_;
    std::vector<int64_t> bytes_;
    std::vector<uint8_t> present_;
};

class ForeignExperts final : public IExpertHelper {
public:
    struct CustomLayout {
        int64_t n_embd = 0;
        int64_t n_ff = 0;
        int64_t max_tokens = 0;
        int64_t k = 0;
        bool native = true;
        std::vector<int32_t> gu_types;
        std::vector<int32_t> d_types;
    };

    struct CustomSlotSpec {
        int32_t layer = 0;
        int32_t expert = 0;
        int64_t bytes = 0;
    };

    ForeignExperts() = default;
    ~ForeignExperts() override;
    ForeignExperts(const ForeignExperts&) = delete;
    ForeignExperts& operator=(const ForeignExperts&) = delete;

    /// Create the worker device's context before the engine's host arena is registered; reports free GiB.
    static bool preflight(const HelperWorkerLibrary& lib, int device, double& free_gib, std::string& err);
    /// STRATA_HELPER_VERIFY_SLOT=1 turns the startup slot read-back on; default off behind a slow link.
    static bool verify_slot_enabled();

    /// Fill the worker's device `device` with up to `slots` of `ranked` that neither the primary cache holds
    /// nor `claimed` marks (or as many as fit, `auto_size`), from `source`'s blobs.  Marks what it took in
    /// `claimed`.  `label` names the helper in reports ("HIP0").
    bool open(std::shared_ptr<HelperWorkerLibrary> lib, int device, const std::string& label, int slots,
              int64_t layers, int64_t experts, const std::vector<std::pair<int32_t, int32_t>>& ranked,
              const ExpertCache& primary, ExpertSource& source, std::vector<uint8_t>& claimed, std::string& err,
              bool auto_size = false, ExpertGeom geom = {});

    /// Open and populate a helper worker using caller-supplied geometry and on-demand slot blob serialization
    /// (for non-Qwen architectures such as `inkling2_loop`).
    bool open_custom(std::shared_ptr<HelperWorkerLibrary> lib, int device, const std::string& label, int64_t layers,
                     int64_t experts, const CustomLayout& layout, const std::vector<CustomSlotSpec>& slots,
                     const std::function<bool(int32_t, int32_t, std::vector<uint8_t>&, std::string&)>& build_blob,
                     std::string& err);
    void close();

    int64_t n_embd() const { return n_embd_; }
    int64_t k() const { return k_; }

    std::string label() const override { return label_; }
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
               const int32_t* primary_res, std::string& err, int32_t group = 0) override;
    bool owns(int64_t index) const override { return owned_[(size_t) index] != 0; }
    /// In shadow mode (set_shadow) the worker's experts steer nothing: the GPU plan counts them as CPU misses (the
    /// PCIe share and the plan are the run's without the worker), so this answers false; begin() still claims the
    /// rows that are left to the CPU and that the worker holds.
    bool holds(int64_t layer, int32_t expert) const override { return !shadow_ && table_.slot_of(layer, expert) >= 0; }
    /// --helper-shadow: take only rows the CPU pool would have computed.  With a worker that computes as the pool
    /// does (the CPU reference worker), a run must then be byte-identical to the same run without the worker.
    void set_shadow(bool on) { shadow_ = on; }
    bool shadow() const { return shadow_; }
    void set_remote_expert_opt(RemoteExpertOpt* opt) { remote_opt_ = opt; }
    /// Direct routing weights (n_tok * k per window, indexed by routed entry) for a worker that supports reduce
    /// but has no RemoteExpertOpt (the inkling2 session's geometry is not the Frankenstein one).  The buffer must
    /// outlive the window; set it before begin() and the helper returns reduced rows instead of full rows.
    void set_reduce_weights(const float* w) { red_weights_ = w; }
    bool supports_reduce() const { return lib_ && lib_->supports_reduce(); }
    bool supports_pipeline() const override { return lib_ && lib_->supports_pipeline(); }
    bool reduced_launch() const override { return reduced_; }
    bool finish(float* out, std::string& err, int32_t group = 0) override;
    int64_t resident() const override { return table_.resident(); }
    int64_t computed() const override { return computed_; }
    int64_t launched_layers() const override { return launched_layers_; }
    double gib() const override;
    uint64_t returned_bytes() const override { return returned_bytes_; }
    uint64_t full_row_bytes() const override { return full_row_bytes_; }
    uint64_t uploaded_bytes() const override { return uploaded_bytes_; }
    uint64_t full_x_bytes() const override { return full_x_bytes_; }
    double ms_begin() const override { return ms_begin_; }
    double ms_wait() const override { return ms_wait_; }
    bool copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                           uint8_t* hit, std::string& err) override;

    /// Primary CUDA0 residency table (used when an expert subset lives on CUDA0 and skips the helper).
    /// Call after `open()` / `open_custom()`.  Entries marked >= 0 are skipped by `begin()` (`owns(i)` stays
    /// false, `primary_owns(i)` becomes true) and incur no helper roundtrip when every routed entry hits primary.
    void configure_primary(int64_t layers, int64_t experts);
    void clear_primary();
    bool set_primary_slot(int64_t layer, int32_t expert, int32_t slot);
    int32_t primary_slot(int64_t layer, int32_t expert) const;
    bool primary_holds(int64_t layer, int32_t expert) const { return primary_slot(layer, expert) >= 0; }
    bool primary_owns(int64_t index) const {
        return index >= 0 && (size_t) index < primary_owned_.size() && primary_owned_[(size_t) index] != 0;
    }
    int64_t primary_resident() const { return primary_resident_; }
    int64_t primary_hits() const { return primary_hits_; }
    const int32_t* primary_res_data() const { return primary_res_.empty() ? nullptr : primary_res_.data(); }

    const HelperSlotTable& table() const { return table_; }

private:
    bool call_failed(int rc, const char* what, std::string& err) const;
    struct Launch {
        bool active = false;
        bool reduced = false;
        int32_t n_tok = 0;
        std::vector<uint8_t> owned;
        std::vector<int32_t> original_row;
    };

    std::shared_ptr<HelperWorkerLibrary> lib_;
    strata_helper_device* dev_ = nullptr;
    int device_ = -1;
    std::string label_;
    HelperSlotTable table_;
    bool native_ = false;
    bool shadow_ = false;
    int64_t n_embd_ = 0;
    int64_t n_ff_ = 0;
    int64_t max_tokens_ = 0;
    int64_t k_ = 0;
    int64_t cap_ = 0;
    std::vector<int32_t> gu_types_;
    std::vector<int32_t> d_types_;
    int64_t computed_ = 0, launched_layers_ = 0;
    uint64_t returned_bytes_ = 0, full_row_bytes_ = 0;
    uint64_t uploaded_bytes_ = 0, full_x_bytes_ = 0;
    std::vector<uint8_t> q8_x_;
    int64_t q8_row_bytes_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0;
    char errbuf_[512] = {};
    std::mutex read_mu_;
    // the current window's grouping
    std::vector<uint8_t> owned_;
    std::vector<uint8_t> primary_owned_;
    std::vector<int32_t> primary_res_;
    int64_t primary_layers_ = 0, primary_experts_ = 0;
    int64_t primary_resident_ = 0, primary_hits_ = 0;
    std::vector<int32_t> group_of_, group_id_, slot_, start_, tok_, original_row_;
    RemoteExpertOpt* remote_opt_ = nullptr;
    const float* red_weights_ = nullptr;  // direct window weights when no RemoteExpertOpt is attached
    bool launched_ = false;
    bool reduced_ = false;
    int32_t n_tok_ = 0;
    std::vector<Launch> piped_;  ///< pipelined groups 1 .. pipeline_slots-1, indexed by group-1
};

}  // namespace strata::core
