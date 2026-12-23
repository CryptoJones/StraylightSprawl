// include/strata/program/decode_defaults.hpp - the pure rules behind decode and heterogeneous offload defaults,
// checkable without a GPU or a model (the same shape as split_rules.hpp).  generate.cpp and core call them;
// tests/program/decode_defaults_test.cpp pins their boundaries.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <filesystem>
#endif

namespace strata::program::decode_defaults {

/// STRATA_TAIL_SKIP_MAX_CACHED is a percent (101 = never).  Null or empty: `default_frac` (0.90 on CUDA, 0.60 on a
/// HIP layer split).
inline double max_cached_fraction(const char* percent_env, double default_frac) {
    return percent_env != nullptr && percent_env[0] != 0 ? std::atof(percent_env) / 100.0 : default_frac;
}

/// #1884: is nearly every expert in the GPU cache (at least `max_cached` of the total)?  An empty table is not: there
/// is nothing to judge.  At `max_cached` 0 every non-empty table counts (the skip is then never the default).
inline bool nearly_all_cached(size_t cached, size_t total, double max_cached) {
    return total != 0 && (double) cached >= max_cached * (double) total;
}

/// The route tail skip's default: on unless the user asked (STRATA_ROUTE_TAIL_SKIP set), every expert is resident,
/// nearly every expert is cached, or a batch/peer layout mixes requests (one request's skip would then depend on
/// another's tokens).  Callers AND in the architecture check (decode_defaults_arch_ok).
inline bool tail_skip_default_ok(bool env_set, bool all_resident, size_t cached, size_t total, double max_cached,
                                 bool batch, bool peer) {
    return !env_set && !all_resident && !batch && !peer && !nearly_all_cached(cached, total, max_cached);
}

/// 0.1.43: may the canonical pack (no --native) probe the link and let PcieAuto refine the share?  CUDA only; Windows
/// CUDA needs the opt-in (STRATA_PCIE_AUTO_CANON=1); STRATA_PCIE_FRAC_DEFAULT=old keeps 0.1.42.  `windows`/`hip` are
/// the build's platform, passed as constants by generate.cpp.
inline bool canon_pcie_auto_ok(bool pf_old, bool windows, bool windows_opt_in, bool hip) {
    return !hip && !pf_old && (!windows || windows_opt_in);
}

/// P5 (#25): keep primary and helper expert caches disjoint during adaptive swaps by default (STRATA_DISJOINT_ADAPT=0
/// opts out).  In `--helper-shadow` mode the run must stay byte-identical to a single-GPU run unless opted in.
inline bool disjoint_adapt_default_ok(const char* env_val, bool helper_shadow) {
    if (env_val != nullptr && env_val[0] != '\0') return std::atoi(env_val) != 0;
    return !helper_shadow;
}

/// P5 (#25): `--vram-elastic` only segments CUDA0's cache (and any layer-split stages), so helper caches on other
/// GPUs stay fixed and do not block it.  Returns null when allowed, or the startup reason it is disabled.
inline const char* vram_elastic_disable_reason(bool serve, int64_t segment_mib, bool hip) {
    if (!serve) return "it works between requests of --serve";
    if (segment_mib < 64) return "--vram-segment-mib is below 64";
    if (hip) return "it is NVIDIA-only for now";
    return nullptr;
}

/// One PCIe topology hop in sysfs, ordered endpoint (index 0) upward toward the root complex.
struct PcieHop {
    double cur_gts = 0.0;
    int cur_width = 0;
    double max_gts = 0.0;
    int max_width = 0;
    bool removable = false;
};

struct BridgeLinkInfo {
    double gbps = -1.0;          ///< effective unidirectional payload GB/s along the chain (< 0 when unknown)
    bool usb4_or_tb = false;     ///< true when a Thunderbolt/USB4 virtual tunnel bridge was detected
    double bottleneck_gts = 0.0;
    int bottleneck_width = 0;
};

inline double parse_pcie_speed_gts(const std::string& text) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    return end != text.c_str() && std::isfinite(v) && v > 0.0 ? v : 0.0;
}

inline int parse_pcie_width(const std::string& text) {
    const char* p = text.c_str();
    while (*p != '\0' && (*p == ' ' || *p == '\t' || *p == 'x' || *p == 'X')) ++p;
    char* end = nullptr;
    const long v = std::strtol(p, &end, 10);
    return end != p && v > 0 && v <= 64 ? (int) v : 0;
}

/// Practical unidirectional DMA ceiling in GB/s for a PCIe link speed (GT/s) and lane width.
/// Accounts for 8b/10b (<= 5 GT/s) or 128b/130b (>= 8 GT/s) encoding plus ~15% TLP/protocol overhead.
inline double pcie_effective_gbps(double gts, int width) {
    if (!(gts > 0.0) || width <= 0) return 0.0;
    const double per_lane_raw = (gts <= 5.0) ? (gts * 0.1) : (gts * (128.0 / 130.0) / 8.0);
    constexpr double kDmaEfficiency = 0.85;
    return per_lane_raw * (double) width * kDmaEfficiency;
}

/// Analyzes an endpoint-to-root PCIe hop chain (`hops[0]` is the device endpoint).
/// Distinguishes genuine low-speed links from Thunderbolt/USB4 virtual bridges (`cur=2.5 GT/s` sitting upstream
/// of `>= 5.0 GT/s` tunneled bridges), applying TB3's measured `~2.75 GB/s` protocol ceiling for tunneled x4 Gen3 links.
inline BridgeLinkInfo analyze_pcie_chain(const std::vector<PcieHop>& hops) {
    BridgeLinkInfo out;
    if (hops.empty()) return out;

    bool any_removable = false;
    for (const auto& h : hops) any_removable = any_removable || h.removable;

    // Virtual TB/USB4 bridges present cur <= 2.5 GT/s upstream of downstream switches running >= 5.0 GT/s.
    bool has_tunnel_artifact = false;
    double max_downstream_bridge_gts = 0.0;
    for (size_t i = 1; i < hops.size(); ++i) {
        const PcieHop& h = hops[i];
        const double gts = h.cur_gts > 0.0 ? h.cur_gts : h.max_gts;
        if (gts > 0.0 && gts <= 2.5 &&
            (max_downstream_bridge_gts >= 5.0 || (h.max_gts >= 5.0 && (h.removable || any_removable)))) {
            has_tunnel_artifact = true;
            break;
        }
        if (h.cur_gts > max_downstream_bridge_gts) max_downstream_bridge_gts = h.cur_gts;
    }
    out.usb4_or_tb = has_tunnel_artifact;

    double min_gbps = 0.0;
    double min_gts = 0.0;
    int min_w = 0;
    double down_bridge_gts = 0.0;
    for (size_t i = 0; i < hops.size(); ++i) {
        const PcieHop& h = hops[i];
        double gts = h.cur_gts > 0.0 ? h.cur_gts : h.max_gts;
        int w = h.cur_width > 0 ? h.cur_width : h.max_width;
        // An idle GPU endpoint (i == 0) often drops cur_gts under ASPM L1 while its upstream port stays trained.
        if (i == 0 && hops.size() > 1 && h.max_gts > gts) {
            const double parent_gts = hops[1].cur_gts > 0.0 ? hops[1].cur_gts : hops[1].max_gts;
            if (parent_gts > gts) gts = std::min(h.max_gts, parent_gts);
        }
        if (!(gts > 0.0) || w <= 0) continue;

        const bool is_virtual_tunnel =
            has_tunnel_artifact && i > 0 && h.cur_gts > 0.0 && h.cur_gts <= 2.5 &&
            (down_bridge_gts >= 5.0 || h.max_gts >= 5.0 || (i + 1 < hops.size() && hops[i + 1].cur_gts >= 5.0));
        if (i > 0 && h.cur_gts > down_bridge_gts) down_bridge_gts = h.cur_gts;
        if (is_virtual_tunnel) continue;

        const double bw = pcie_effective_gbps(gts, w);
        if (bw > 0.0 && (min_gbps <= 0.0 || bw < min_gbps)) {
            min_gbps = bw;
            min_gts = gts;
            min_w = w;
        }
    }
    if (!(min_gbps > 0.0)) return out;

    if (out.usb4_or_tb) {
        // Measured TB3 / USB4v1 x4 tunnel protocol ceiling (~2.75 GB/s H2D, vs 3.35 GB/s raw PCIe 3.0 x4).
        const double tunnel_cap = (min_gts <= 8.0 && min_w <= 4) ? 2.75 : 6.0;
        min_gbps = std::min(min_gbps, tunnel_cap);
    }
    out.gbps = min_gbps;
    out.bottleneck_gts = min_gts;
    out.bottleneck_width = min_w;
    return out;
}

/// Normalizes a PCI BDF string (`00000000:09:00.0` or `0000:09:00.0`) to sysfs lowercase `dddd:bb:dd.f`.
inline std::string normalize_pci_bus_id(const std::string& raw) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        s.push_back((char) std::tolower(ch));
    }
    const size_t colon = s.find(':');
    if (colon == 8 && s.rfind("0000", 0) == 0) s.erase(0, 4);
    return s;
}

/// Reads a PCIe device's ancestor bridge chain from an explicit sysfs device directory (Linux).
inline BridgeLinkInfo read_pcie_chain_from_root(const std::string& device_sysfs_dir) {
#if defined(__linux__)
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path cur = fs::canonical(device_sysfs_dir, ec);
    if (ec || cur.empty()) return {};

    auto read_line = [](const fs::path& p) -> std::string {
        std::ifstream f(p);
        std::string line;
        if (!std::getline(f, line)) return {};
        return line;
    };

    std::vector<PcieHop> hops;
    for (int depth = 0; depth < 32; ++depth) {
        if (!fs::exists(cur / "vendor", ec) || !fs::exists(cur / "device", ec)) break;
        PcieHop h;
        h.cur_gts = parse_pcie_speed_gts(read_line(cur / "current_link_speed"));
        h.cur_width = parse_pcie_width(read_line(cur / "current_link_width"));
        h.max_gts = parse_pcie_speed_gts(read_line(cur / "max_link_speed"));
        h.max_width = parse_pcie_width(read_line(cur / "max_link_width"));
        const std::string rem = read_line(cur / "removable");
        h.removable = rem.rfind("removable", 0) == 0 || rem == "1";
        hops.push_back(h);
        const fs::path parent = cur.parent_path();
        if (parent.empty() || parent == cur) break;
        cur = parent;
    }
    return analyze_pcie_chain(hops);
#else
    (void) device_sysfs_dir;
    return {};
#endif
}

inline BridgeLinkInfo read_pcie_chain_sysfs(const std::string& pci_bus_id) {
#if defined(__linux__)
    const std::string norm = normalize_pci_bus_id(pci_bus_id);
    if (norm.empty()) return {};
    return read_pcie_chain_from_root("/sys/bus/pci/devices/" + norm);
#else
    (void) pci_bus_id;
    return {};
#endif
}

/// P5 (#25): cap `pcie_frac` using the helper's upstream bridge bandwidth (`std::min(base, helper_gbps / 20.0)`),
/// instead of trusting `base` (~0.5) or primary-only probing when a helper sits behind a slow USB4/TB3 bridge
/// (`~2.75 GB/s / 20.0 = 0.1375 -> ~0.14`).  Fast helpers (`>= 20 GB/s`) or unset (`<= 0`) leave `primary_frac` intact.
inline double helper_pcie_frac_cap(double helper_gbps, double base) {
    if (!(helper_gbps > 0.0)) return base;
    return std::min(base, helper_gbps / 20.0);
}

inline double apply_helper_pcie_bridge(double primary_frac, double helper_gbps, double base, bool apply_link_cap) {
    if (!apply_link_cap || !(helper_gbps > 0.0)) return primary_frac;
    const double cap = helper_pcie_frac_cap(helper_gbps, base);
    return primary_frac > 0.0 ? std::min(primary_frac, cap) : cap;
}

/// P5 (#25): link-cost-aware remote helper placement when multiple non-shadow helpers are active.
/// Constrained or USB4/TB-tunneled helpers (`< 10 GB/s`) default to `"layer"` to cut per-layer transfers and waits;
/// fast internal links keep `"stripe"` for intra-layer parallelism unless the user explicitly passed a placement.
inline std::string choose_remote_placement(bool explicit_set, const std::string& explicit_val,
                                           double min_helper_gbps, bool any_usb4_or_tb) {
    if (explicit_set && explicit_val != "auto") return explicit_val;
    if (any_usb4_or_tb || (min_helper_gbps > 0.0 && min_helper_gbps < 10.0)) return "layer";
    return "stripe";
}

}  // namespace strata::program::decode_defaults

