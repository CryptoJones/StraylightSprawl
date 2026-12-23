// src/core/foreign_experts.cpp - Frankenstein: the host side of a helper tier behind the worker C ABI.
#include "strata/core/foreign_experts.hpp"
#include "strata/core/remote_expert_opt.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/q8_1_host.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::core {
namespace {
bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] == '1';
}

std::string trimmed(const char* buf) {
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}
}  // namespace

bool ForeignExperts::verify_slot_enabled() { return env_flag("STRATA_HELPER_VERIFY_SLOT"); }

// ---------------------------------------------------------------- HelperWorkerLibrary
HelperWorkerLibrary::~HelperWorkerLibrary() {
#if defined(_WIN32)
    if (handle_) FreeLibrary((HMODULE) handle_);
#else
    if (handle_) dlclose(handle_);
#endif
}

std::unique_ptr<HelperWorkerLibrary> HelperWorkerLibrary::load(const std::string& path, std::string& err) {
    std::unique_ptr<HelperWorkerLibrary> lib(new HelperWorkerLibrary());
    lib->path_ = path;
#if defined(_WIN32)
    lib->handle_ = (void*) LoadLibraryA(path.c_str());
    if (!lib->handle_) { err = "helper worker: cannot load " + path; return nullptr; }
    auto entry = (strata_helper_entry_fn) GetProcAddress((HMODULE) lib->handle_, STRATA_HELPER_ENTRY_SYMBOL);
#else
    // RTLD_LOCAL: the worker's symbols stay its own (its kernels are a second copy of the engine's, compiled for
    // another device); RTLD_NOW: an unresolved symbol fails here, by name, not inside a layer.
    lib->handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib->handle_) {
        const char* why = dlerror();
        err = "helper worker: cannot load " + path + ": " + (why ? why : "dlopen failed");
        return nullptr;
    }
    auto entry = (strata_helper_entry_fn) dlsym(lib->handle_, STRATA_HELPER_ENTRY_SYMBOL);
#endif
    if (!entry) { err = "helper worker: " + path + " exports no " STRATA_HELPER_ENTRY_SYMBOL; return nullptr; }
    const strata_helper_api* api = entry();
    if (!api) { err = "helper worker: " + path + " refused this ABI (its entry returned null)"; return nullptr; }
    if (api->abi_version != STRATA_HELPER_ABI_VERSION) {
        err = "helper worker: " + path + " is ABI version " + std::to_string(api->abi_version) + ", the engine needs " +
              std::to_string(STRATA_HELPER_ABI_VERSION);
        return nullptr;
    }
    constexpr size_t kMinV1Size = offsetof(strata_helper_api, gib) + sizeof(api->gib);
    if (api->struct_size < kMinV1Size) {
        err = "helper worker: " + path + " has a shorter API table than this engine (" +
              std::to_string(api->struct_size) + " < " + std::to_string(kMinV1Size) + " bytes)";
        return nullptr;
    }
    const void* fns[] = {(const void*) api->device_count, (const void*) api->preflight, (const void*) api->open,
                         (const void*) api->close, (const void*) api->fill_slot, (const void*) api->verify_slot,
                         (const void*) api->read_slot, (const void*) api->begin, (const void*) api->finish,
                         (const void*) api->gib};
    for (const void* f : fns) if (!f) { err = "helper worker: " + path + " leaves a required function null"; return nullptr; }
    lib->api_ = api;
    if (api->struct_size >= offsetof(strata_helper_api, caps) + sizeof(api->caps))
        lib->caps_ = api->caps;
    if (api->struct_size >= offsetof(strata_helper_api, begin_reduced) + sizeof(api->begin_reduced))
        lib->begin_reduced_ = api->begin_reduced;
    if (api->struct_size >= offsetof(strata_helper_api, pipeline_slots) + sizeof(api->pipeline_slots))
        lib->pipeline_slots_ = api->pipeline_slots;
    if (api->struct_size >= offsetof(strata_helper_api, begin_slot) + sizeof(api->begin_slot))
        lib->begin_slot_ = api->begin_slot;
    if (api->struct_size >= offsetof(strata_helper_api, begin_reduced_slot) + sizeof(api->begin_reduced_slot))
        lib->begin_reduced_slot_ = api->begin_reduced_slot;
    if (api->struct_size >= offsetof(strata_helper_api, finish_slot) + sizeof(api->finish_slot))
        lib->finish_slot_ = api->finish_slot;
    if (api->struct_size >= offsetof(strata_helper_api, device_pci_bus_id) + sizeof(api->device_pci_bus_id))
        lib->device_pci_bus_id_ = api->device_pci_bus_id;
    return lib;
}

bool HelperWorkerLibrary::device_pci_bus_id(int device, std::string& bus_id) const {
    bus_id.clear();
    if (!device_pci_bus_id_) return false;
    char buf[64] = {};
    if (device_pci_bus_id_(device, buf, sizeof buf) != 0 || buf[0] == '\0') return false;
    bus_id = buf;
    return true;
}

// ---------------------------------------------------------------- HelperSlotTable
void HelperSlotTable::open(int64_t n_layers, int64_t n_expert, std::vector<int64_t> slot_bytes) {
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    bytes_ = std::move(slot_bytes);
    residency_.assign((size_t) (n_layers * n_expert), -1);
    present_.assign((size_t) n_layers, 0);
    next_free_ = 0;
    total_ = 0;
    for (const int64_t b : bytes_) total_ += b;
}

void HelperSlotTable::close() {
    n_layers_ = n_expert_ = next_free_ = total_ = 0;
    bytes_.clear(); residency_.clear(); present_.clear();
}

int32_t HelperSlotTable::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return -1;
    return residency_[(size_t) (layer * n_expert_ + expert)];
}

int32_t HelperSlotTable::admit(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return -1;
    const size_t idx = (size_t) (layer * n_expert_ + expert);
    if (residency_[idx] >= 0) return -1;
    if (next_free_ >= (int64_t) bytes_.size()) return -1;
    const int32_t slot = (int32_t) next_free_++;
    residency_[idx] = slot;
    present_[(size_t) layer] = 1;
    return slot;
}

// ---------------------------------------------------------------- ForeignExperts
ForeignExperts::~ForeignExperts() { close(); }

bool ForeignExperts::call_failed(int rc, const char* what, std::string& err) const {
    if (rc == 0) return false;
    err = label_ + " experts: " + what + ": " + trimmed(errbuf_) + " (worker code " + std::to_string(rc) + ")";
    return true;
}

bool ForeignExperts::preflight(const HelperWorkerLibrary& lib, int device, double& free_gib, std::string& err) {
    const strata_helper_api& api = lib.api();
    const int count = api.device_count();
    if (device < 0 || device >= count) {
        err = "helper worker " + lib.backend() + ": device " + std::to_string(device) + " is not visible (" +
              std::to_string(count) + " present)";
        return false;
    }
    char buf[512] = {};
    const int rc = api.preflight(device, &free_gib, buf, sizeof buf);
    if (rc != 0) {
        err = "helper worker " + lib.backend() + ": preflight of device " + std::to_string(device) + ": " + trimmed(buf);
        return false;
    }
    return true;
}

void ForeignExperts::close() {
    if (dev_ && lib_) lib_->api().close(dev_);
    dev_ = nullptr;
    device_ = -1;
    table_.close();
    native_ = false;
    n_embd_ = n_ff_ = max_tokens_ = k_ = cap_ = 0;
    gu_types_.clear();
    d_types_.clear();
    q8_x_.clear();
    q8_row_bytes_ = 0;
    owned_.clear(); primary_owned_.clear(); primary_res_.clear();
    primary_layers_ = primary_experts_ = primary_resident_ = primary_hits_ = 0;
    group_of_.clear(); group_id_.clear(); slot_.clear(); start_.clear(); tok_.clear();
    original_row_.clear();
    launched_ = false;
    reduced_ = false;
    n_tok_ = 0;
    red_weights_ = nullptr;
    piped_.clear();
    lib_.reset();
}

bool ForeignExperts::open(std::shared_ptr<HelperWorkerLibrary> lib, int device, const std::string& label, int slots,
                          int64_t layers, int64_t experts, const std::vector<std::pair<int32_t, int32_t>>& ranked,
                          const ExpertCache& primary, ExpertSource& source, std::vector<uint8_t>& claimed,
                          std::string& err, bool auto_size, ExpertGeom geom) {
    close();
    if (!lib) { err = "helper experts: no worker library"; return false; }
    lib_ = std::move(lib);
    label_ = label;
    const strata_helper_api& api = lib_->api();
    if (device < 0 || device >= api.device_count() || slots <= 0 || ranked.empty() || layers <= 0 || experts <= 0 ||
        claimed.size() != (size_t) layers * (size_t) experts) {
        err = label_ + " experts: need the device, ranked experts and a positive slot count";
        close(); return false;
    }
    device_ = device;
    if (!geom.valid()) {
        err = label_ + " experts: invalid expert geometry";
        close();
        return false;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    native_ = lay.native;
    n_embd_ = geom.n_embd;
    n_ff_ = geom.n_ff;
    max_tokens_ = geom.max_tokens;
    k_ = geom.k;
    cap_ = geom.cap();
    double free_gib = 0;
    if (!preflight(*lib_, device, free_gib, err)) { close(); return false; }
    const uint64_t free_bytes = (uint64_t) (free_gib * 1073741824.0);

    // The same choice RemoteExperts makes: ranked pairs the primary does not hold and nobody claimed, until the
    // slots run out - or, sized automatically, until 512 MiB would be left on the device.
    uint64_t needed = 0;
    std::vector<std::pair<int32_t, int32_t>> selected;
    selected.reserve((size_t) std::min<int64_t>(slots, layers * experts));
    std::vector<uint8_t> picked(claimed.size(), 0);
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) >= 0 || claimed[index] || picked[index]) continue;
        const uint64_t bytes = lay.native ? (lay.blob_bytes(pair.first) + 255) / 256 * 256 : lay.max_blob;
        if (auto_size && needed + bytes + (512ull << 20) > free_bytes) break;
        selected.push_back(pair);
        needed += bytes;
        picked[index] = 1;
        if ((int) selected.size() >= slots) break;
    }
    if (selected.empty()) {
        err = label_ + (auto_size ? " experts: no unclaimed expert fits with 512 MiB free"
                                  : " experts: no unclaimed experts remain");
        close(); return false;
    }
    if (needed + (512ull << 20) > free_bytes) {
        err = label_ + " experts: slots leave less than 512 MiB free; reduce --expert-cache-helper";
        close(); return false;
    }
    std::vector<int64_t> sizes;
    sizes.reserve(selected.size());
    for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first));
    table_.open(layers, experts, sizes);

    strata_helper_open_params params{};
    params.n_slots = (int64_t) sizes.size();
    params.slot_bytes = sizes.data();
    params.max_entries = cap_;
    params.max_tokens = max_tokens_;
    params.n_embd = n_embd_;
    params.n_ff = n_ff_;
    params.native = native_ ? 1 : 0;
    if (call_failed(api.open(device, &params, &dev_, errbuf_, sizeof errbuf_), "open", err)) { close(); return false; }

    for (const auto& pair : selected) {
        const int32_t slot = table_.admit(pair.first, pair.second);
        const uint8_t* blob = source.blob(pair.first, pair.second);
        if (slot < 0 || !blob) { err = label_ + " experts: cache fill failed"; close(); return false; }
        if (call_failed(api.fill_slot(dev_, slot, blob, (int64_t) lay.blob_bytes(pair.first), errbuf_, sizeof errbuf_),
                        "fill", err)) { close(); return false; }
    }
    // The only thing that says the worker holds the bytes it was given: read the first slot back.
    const auto& first = selected.front();
    if (verify_slot_enabled() &&
        call_failed(api.verify_slot(dev_, table_.slot_of(first.first, first.second), source.blob(first.first, first.second),
                                   (int64_t) lay.blob_bytes(first.first), errbuf_, sizeof errbuf_), "verify", err)) {
        close(); return false;
    }
    for (const auto& pair : selected) claimed[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    owned_.assign((size_t) cap_, 0);
    primary_owned_.assign((size_t) cap_, 0);
    group_of_.assign((size_t) cap_, -1);
    group_id_.reserve((size_t) cap_); slot_.reserve((size_t) cap_); start_.reserve((size_t) cap_ + 1);
    tok_.reserve((size_t) cap_); original_row_.reserve((size_t) cap_);
    computed_ = launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    uploaded_bytes_ = full_x_bytes_ = 0;
    q8_row_bytes_ = (n_embd_ % 32 == 0) ? (int64_t) strata::kernels::q8_1_row_bytes(n_embd_) : 0;
    if (q8_row_bytes_ > 0) q8_x_.resize((size_t) max_tokens_ * (size_t) q8_row_bytes_);
    return true;
}

bool ForeignExperts::open_custom(
    std::shared_ptr<HelperWorkerLibrary> lib, int device, const std::string& label, int64_t layers, int64_t experts,
    const CustomLayout& layout, const std::vector<CustomSlotSpec>& slots,
    const std::function<bool(int32_t, int32_t, std::vector<uint8_t>&, std::string&)>& build_blob, std::string& err) {
    close();
    if (!lib) {
        err = "helper experts: no worker library";
        return false;
    }
    if (device < 0 || layers <= 0 || experts <= 0 || layout.n_embd <= 0 || layout.n_ff <= 0 ||
        layout.max_tokens <= 0 || layout.k <= 0 || slots.empty() || !build_blob) {
        err = label + " experts: invalid custom layout or empty slot list";
        return false;
    }
    lib_ = std::move(lib);
    label_ = label;
    device_ = device;
    const strata_helper_api& api = lib_->api();
    if (device >= api.device_count()) {
        err = label_ + " experts: device " + std::to_string(device) + " is not visible";
        close();
        return false;
    }
    double free_gib = 0.0;
    if (!preflight(*lib_, device, free_gib, err)) {
        close();
        return false;
    }
    const uint64_t free_bytes = (uint64_t) (free_gib * 1073741824.0);
    uint64_t needed = 0;
    std::vector<int64_t> sizes;
    sizes.reserve(slots.size());
    for (const auto& s : slots) {
        if (s.layer < 0 || s.layer >= layers || s.expert < 0 || s.expert >= experts || s.bytes <= 0) {
            err = label_ + " experts: out-of-range custom slot spec";
            close();
            return false;
        }
        sizes.push_back(s.bytes);
        needed += ((uint64_t) s.bytes + 255u) / 256u * 256u;
    }
    if (needed + (512ull << 20) > free_bytes) {
        err = label_ + " experts: slots leave less than 512 MiB free on helper device";
        close();
        return false;
    }

    native_ = layout.native;
    n_embd_ = layout.n_embd;
    n_ff_ = layout.n_ff;
    max_tokens_ = layout.max_tokens;
    k_ = layout.k;
    cap_ = max_tokens_ * k_;
    gu_types_ = layout.gu_types;
    d_types_ = layout.d_types;
    table_.open(layers, experts, sizes);

    strata_helper_open_params params{};
    params.n_slots = (int64_t) sizes.size();
    params.slot_bytes = sizes.data();
    params.max_entries = cap_;
    params.max_tokens = max_tokens_;
    params.n_embd = n_embd_;
    params.n_ff = n_ff_;
    params.native = native_ ? 1 : 0;
    if (call_failed(api.open(device, &params, &dev_, errbuf_, sizeof errbuf_), "open", err)) {
        close();
        return false;
    }

    std::vector<uint8_t> stage;
    std::vector<uint8_t> first_stage;
    for (size_t idx = 0; idx < slots.size(); ++idx) {
        const auto& s = slots[idx];
        const int32_t slot = table_.admit(s.layer, s.expert);
        if (slot < 0) {
            err = label_ + " experts: duplicate or full custom slot table";
            close();
            return false;
        }
        stage.clear();
        if (!build_blob(s.layer, s.expert, stage, err)) {
            close();
            return false;
        }
        if ((int64_t) stage.size() != s.bytes) {
            err = label_ + " experts: custom slot blob size mismatch";
            close();
            return false;
        }
        if (call_failed(api.fill_slot(dev_, slot, stage.data(), s.bytes, errbuf_, sizeof errbuf_), "fill", err)) {
            close();
            return false;
        }
        if (idx == 0) first_stage = stage;
    }
    const auto& first = slots.front();
    if (verify_slot_enabled() &&
        call_failed(api.verify_slot(dev_, table_.slot_of(first.layer, first.expert), first_stage.data(), first.bytes,
                                   errbuf_, sizeof errbuf_),
                    "verify", err)) {
        close();
        return false;
    }

    owned_.assign((size_t) cap_, 0);
    primary_owned_.assign((size_t) cap_, 0);
    group_of_.assign((size_t) cap_, -1);
    group_id_.reserve((size_t) cap_);
    slot_.reserve((size_t) cap_);
    start_.reserve((size_t) cap_ + 1);
    tok_.reserve((size_t) cap_);
    original_row_.reserve((size_t) cap_);
    computed_ = launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    uploaded_bytes_ = full_x_bytes_ = 0;
    q8_row_bytes_ = (n_embd_ % 32 == 0) ? (int64_t) strata::kernels::q8_1_row_bytes(n_embd_) : 0;
    if (q8_row_bytes_ > 0) q8_x_.resize((size_t) max_tokens_ * (size_t) q8_row_bytes_);
    return true;
}

double ForeignExperts::gib() const { return dev_ && lib_ ? lib_->api().gib(dev_) : 0.0; }

void ForeignExperts::configure_primary(int64_t layers, int64_t experts) {
    if (layers <= 0 || experts <= 0) {
        clear_primary();
        return;
    }
    primary_layers_ = layers;
    primary_experts_ = experts;
    primary_res_.assign((size_t) layers * (size_t) experts, -1);
    primary_resident_ = 0;
    primary_hits_ = 0;
    if (cap_ > 0 && primary_owned_.size() < (size_t) cap_) primary_owned_.assign((size_t) cap_, 0);
}

void ForeignExperts::clear_primary() {
    primary_res_.clear();
    std::fill(primary_owned_.begin(), primary_owned_.end(), 0);
    primary_layers_ = 0;
    primary_experts_ = 0;
    primary_resident_ = 0;
    primary_hits_ = 0;
}

bool ForeignExperts::set_primary_slot(int64_t layer, int32_t expert, int32_t slot) {
    if (layer < 0 || layer >= primary_layers_ || expert < 0 || expert >= primary_experts_) return false;
    const size_t idx = (size_t) layer * (size_t) primary_experts_ + (size_t) expert;
    const bool was = primary_res_[idx] >= 0;
    const bool now = slot >= 0;
    if (!was && now) ++primary_resident_;
    else if (was && !now) --primary_resident_;
    primary_res_[idx] = slot;
    return true;
}

int32_t ForeignExperts::primary_slot(int64_t layer, int32_t expert) const {
    if (layer < 0 || layer >= primary_layers_ || expert < 0 || expert >= primary_experts_ || primary_res_.empty()) {
        return -1;
    }
    return primary_res_[(size_t) layer * (size_t) primary_experts_ + (size_t) expert];
}

bool ForeignExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                           const int32_t* kind, const int32_t* primary_res, std::string& err, int32_t group) {
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    const int64_t n = n_tok * k;
    launched_ = false;
    reduced_ = false;
    n_tok_ = 0;
    if (group < 0 || (group > 0 && (!supports_pipeline() || group >= lib_->pipeline_slots()))) {
        err = label_ + " experts: worker has no independent launch slot " + std::to_string(group);
        return false;
    }
    if (group > 0 && (size_t) (group - 1) < piped_.size() && piped_[(size_t) (group - 1)].active) {
        err = label_ + " experts: launch slot " + std::to_string(group) + " is already in flight";
        return false;
    }
    if (group > 0) {
        if (piped_.size() < (size_t) group) piped_.resize((size_t) group);
        piped_[(size_t) (group - 1)] = Launch{};   // this group's layer: no launch unless entries are claimed
    }
    if (n <= 0 || n > cap_ || n_tok > max_tokens_ || k != k_ || layer < 0 || layer >= table_.n_layers() ||
        dev_ == nullptr) {
        err = label_ + " experts: invalid layer, routing width or window size";
        return false;
    }
    if (primary_owned_.size() < (size_t) n) primary_owned_.resize((size_t) n, 0);
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    std::fill(primary_owned_.begin(), primary_owned_.begin() + n, 0);
    group_id_.clear(); slot_.clear(); start_.clear(); tok_.clear(); original_row_.clear();

    const int64_t n_expert = table_.n_expert();
    const int32_t* eff_primary = primary_res;
    if (!eff_primary && !primary_res_.empty() && primary_layers_ == table_.n_layers() &&
        primary_experts_ == n_expert) {
        eff_primary = primary_res_.data();
    }

    if (!table_.layer_present(layer)) {
        if (eff_primary) {
            for (int64_t i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if ((kind && kind[i] != -1) || e < 0 || e >= n_expert) continue;
                if (eff_primary[(size_t) layer * (size_t) n_expert + (size_t) e] >= 0) {
                    primary_owned_[(size_t) i] = 1;
                    ++primary_hits_;
                }
            }
        }
        return true;
    }
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || e < 0 || e >= n_expert) continue;
        if (eff_primary && eff_primary[(size_t) layer * (size_t) n_expert + (size_t) e] >= 0) {
            primary_owned_[(size_t) i] = 1;
            ++primary_hits_;
            continue;
        }
        const int32_t slot = table_.slot_of(layer, e);
        if (slot < 0) continue;
        owned_[(size_t) i] = 1;
        int32_t group = -1;
        for (size_t g = 0; g < group_id_.size(); ++g)
            if (group_id_[g] == e) { group = (int32_t) g; break; }
        if (group < 0) {
            group = (int32_t) group_id_.size();
            group_id_.push_back(e);
            slot_.push_back(slot);
        }
        group_of_[(size_t) i] = group;
        ++computed_;
    }
    if (group_id_.empty()) return true;
    for (size_t g = 0; g < group_id_.size(); ++g) {
        start_.push_back((int32_t) tok_.size());
        for (int64_t i = 0; i < n; ++i) if (group_of_[(size_t) i] == (int32_t) g) {
            original_row_.push_back((int32_t) i);
            tok_.push_back((int32_t) (i / k));
        }
    }
    start_.push_back((int32_t) tok_.size());

    strata_helper_launch launch{};
    launch.layer = layer;
    launch.n_tok = n_tok;
    launch.x = x;
    const bool q8_upload = (lib_->caps() & STRATA_HELPER_CAP_Q8_1_X) != 0 && native_ && q8_row_bytes_ > 0;
    if (q8_upload) {
        strata::kernels::quantize_q8_1_rows_host(x, n_tok, n_embd_, q8_x_.data());
        launch.q8_x = q8_x_.data();
        launch.q8_x_bytes = n_tok * q8_row_bytes_;
        uploaded_bytes_ += (uint64_t) launch.q8_x_bytes;
    } else {
        uploaded_bytes_ += (uint64_t) n_tok * (uint64_t) n_embd_ * sizeof(float);
    }
    full_x_bytes_ += (uint64_t) n_tok * (uint64_t) n_embd_ * sizeof(float);
    launch.n_groups = (int32_t) group_id_.size();
    launch.slot = slot_.data();
    launch.start = start_.data();
    launch.tok = tok_.data();
    launch.n_entries = (int32_t) tok_.size();
    if (native_) {
        if ((size_t) layer < gu_types_.size() && (size_t) layer < d_types_.size()) {
            launch.gu_type = gu_types_[(size_t) layer];
            launch.d_type = d_types_[(size_t) layer];
        } else {
            const auto& fmt = strata::kernels::cpu::expert_layout().fmt[(size_t) layer];
            launch.gu_type = fmt.gu_type;
            launch.d_type = fmt.d_type;
        }
    }
    // Reduce when the worker supports it and something supplies the routing weights: RemoteExpertOpt (the
    // Frankenstein serve path) or the direct window weights an inkling2 session sets per begin().
    const bool reduce = supports_reduce() && !shadow_ &&
                        (remote_opt_ ? remote_opt_->active() : red_weights_ != nullptr);
    const float* red_w = remote_opt_ ? remote_opt_->weights() : red_weights_;
    int rc;
    if (group == 0) {
        rc = reduce
            ? lib_->begin_reduced_fn()(dev_, &launch, red_w, original_row_.data(),
                                       (int32_t) k, errbuf_, sizeof errbuf_)
            : lib_->api().begin(dev_, &launch, errbuf_, sizeof errbuf_);
    } else {
        rc = reduce
            ? lib_->begin_reduced_slot_fn()(dev_, group, &launch, red_w, original_row_.data(),
                                            (int32_t) k, errbuf_, sizeof errbuf_)
            : lib_->begin_slot_fn()(dev_, group, &launch, errbuf_, sizeof errbuf_);
    }
    if (call_failed(rc, reduce ? "begin_reduced" : "begin", err)) return false;
    reduced_ = reduce;
    if (group == 0) {
        launched_ = true;
        n_tok_ = (int32_t) n_tok;
    } else {
        Launch& rec = piped_[(size_t) (group - 1)];
        rec.active = true;
        rec.reduced = reduce;
        rec.n_tok = (int32_t) n_tok;
        rec.owned = owned_;
        rec.original_row = original_row_;
    }
    ++launched_layers_;
    const uint64_t compact = (uint64_t) (reduce ? n_tok : (int64_t) tok_.size()) * (uint64_t) n_embd_ * sizeof(float);
    returned_bytes_ += compact;
    full_row_bytes_ += (uint64_t) n * (uint64_t) n_embd_ * sizeof(float);
    return true;
}

bool ForeignExperts::finish(float* out, std::string& err, int32_t group) {
    const bool piped = group > 0;
    if (piped && (!supports_pipeline() || group >= lib_->pipeline_slots() ||
                  (size_t) (group - 1) >= piped_.size() || !piped_[(size_t) (group - 1)].active)) {
        if (!supports_pipeline() || group >= lib_->pipeline_slots() || (size_t) (group - 1) >= piped_.size()) {
            err = label_ + " experts: finish of an unsupported launch slot " + std::to_string(group);
            return false;
        }
        return true;   // the group claimed no entries; nothing was launched
    }
    if (!piped && !launched_) return true;
    Launch* rec = piped ? &piped_[(size_t) (group - 1)] : nullptr;
    const bool was_reduced = piped ? rec->reduced : reduced_;
    if (piped) rec->active = false;
    else launched_ = false;
    reduced_ = false;
    const auto w0 = std::chrono::steady_clock::now();
    const float* rows = nullptr;
    const int rc = piped ? lib_->finish_slot_fn()(dev_, group, &rows, errbuf_, sizeof errbuf_)
                         : lib_->api().finish(dev_, &rows, errbuf_, sizeof errbuf_);
    ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    if (call_failed(rc, "finish", err)) return false;
    if (!rows) { err = label_ + " experts: finish returned no rows"; return false; }
    if (was_reduced) {
        if (remote_opt_) {
            remote_opt_->accumulate_host(rows, piped ? rec->n_tok : n_tok_,
                                         piped ? rec->owned.data() : owned_.data());
            return true;
        }
        // Direct-weights path (the inkling2 session): hand the reduced rows to the caller's out buffer.
        if (!out) { err = label_ + " experts: reduced finish with no out buffer"; return false; }
        std::memcpy(out, rows, (size_t) (piped ? rec->n_tok : n_tok_) * (size_t) n_embd_ * sizeof(float));
        return true;
    }
    const size_t H = (size_t) n_embd_;
    const std::vector<int32_t>& orig = piped ? rec->original_row : original_row_;
    for (size_t i = 0; i < orig.size(); ++i)
        std::memcpy(out + (size_t) orig[i] * H, rows + i * H, H * sizeof(float));
    return true;
}

bool ForeignExperts::copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                                       uint8_t* hit, std::string& err) {
    std::fill(hit, hit + n, 0);
    if (dev_ == nullptr || n == 0) return true;
    std::lock_guard<std::mutex> lock(read_mu_);
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        const int32_t slot = table_.slot_of(layers[i], experts[i]);
        if (slot < 0) continue;
        if (call_failed(lib_->api().read_slot(dev_, slot, dst[i], table_.slot_bytes(slot), errbuf_, sizeof errbuf_),
                        "cache read", err)) return false;
        hit[i] = 1;
    }
    return true;
}
}  // namespace strata::core
