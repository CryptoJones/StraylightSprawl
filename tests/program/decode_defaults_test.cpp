// The decode-default rules of generate.cpp (0.1.43 + P5 #25): route tail skip, canonical PCIe calibration,
// helper upstream bridge pcie_frac/placement, auto disjoint-adapt, and --vram-elastic coexistence.  No GPU, no model.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "strata/program/decode_defaults.hpp"

using namespace strata::program::decode_defaults;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {

    // The gate fires at OR ABOVE the threshold (>=), and never for an empty table
    CHECK(nearly_all_cached(90, 100, 0.90));       // exactly at the line: the gate fires
    CHECK(!nearly_all_cached(89, 100, 0.90));      // one below: the skip stays the default
    CHECK(nearly_all_cached(100, 100, 0.90));
    CHECK(!nearly_all_cached(0, 0, 0.90));         // no table: nothing to judge
    CHECK(nearly_all_cached(0, 100, 0.0));         // 0%: any non-empty table counts (the skip is then never the default)
    CHECK(!nearly_all_cached(100, 100, 1.01));     // 101%: never fires (STRATA_TAIL_SKIP_MAX_CACHED=101)
    // the running model's numbers: 24576 experts, 90% = 22118.4
    CHECK(!nearly_all_cached(22118, 24576, 0.90));
    CHECK(nearly_all_cached(22119, 24576, 0.90));
    CHECK(!nearly_all_cached(14005, 24576, 0.90)); // the Q2_0 service's 57%: the gate is far from firing

    // tail_skip_default_ok: on by default, and off for each reason (including peer or combined primary+helper >= 90%)
    CHECK(tail_skip_default_ok(false, false, 9044, 24576, 0.90, false, false));   // the IQ3_S service (36.8% cached)
    CHECK(!tail_skip_default_ok(true, false, 9044, 24576, 0.90, false, false));   // STRATA_ROUTE_TAIL_SKIP was set
    CHECK(!tail_skip_default_ok(false, true, 24576, 24576, 0.90, false, false));  // every expert resident in VRAM
    CHECK(!tail_skip_default_ok(false, false, 22119, 24576, 0.90, false, false)); // nearly every expert cached (#1884)
    CHECK(!tail_skip_default_ok(false, false, 9044, 24576, 0.90, true, false));   // --batch: a window mixes requests
    CHECK(!tail_skip_default_ok(false, false, 9044, 24576, 0.90, false, true));   // peer GPU
    CHECK(tail_skip_default_ok(false, false, 0, 0, 0.90, false, false));          // no residency table: no reason to refuse

    // canon_pcie_auto_ok: Linux CUDA refines the canonical share unless STRATA_PCIE_FRAC_DEFAULT=old
    CHECK(canon_pcie_auto_ok(false, false, false, false));
    CHECK(!canon_pcie_auto_ok(true, false, false, false));
    // Windows CUDA: opt-in (STRATA_PCIE_AUTO_CANON=1)
    CHECK(!canon_pcie_auto_ok(false, true, false, false));
    CHECK(canon_pcie_auto_ok(false, true, true, false));
    CHECK(!canon_pcie_auto_ok(true, true, true, false));
    // HIP: never
    CHECK(!canon_pcie_auto_ok(false, false, false, true));

    // P5 disjoint_adapt_default_ok: default ON unless helper_shadow or explicit STRATA_DISJOINT_ADAPT=0
    CHECK(disjoint_adapt_default_ok(nullptr, false));
    CHECK(disjoint_adapt_default_ok("", false));
    CHECK(disjoint_adapt_default_ok("1", false));
    CHECK(!disjoint_adapt_default_ok("0", false));
    CHECK(!disjoint_adapt_default_ok(nullptr, true));
    CHECK(disjoint_adapt_default_ok("1", true));
    CHECK(!disjoint_adapt_default_ok("0", true));

    // P5 vram_elastic_disable_reason: allowed with helpers, blocked only when !serve, < 64 MiB, or HIP
    CHECK(vram_elastic_disable_reason(true, 512, false) == nullptr);
    CHECK(vram_elastic_disable_reason(true, 64, false) == nullptr);
    CHECK(vram_elastic_disable_reason(false, 512, false) != nullptr);
    CHECK(vram_elastic_disable_reason(true, 32, false) != nullptr);
    CHECK(vram_elastic_disable_reason(true, 512, true) != nullptr);

    // P5 PCIe chain parsing & TB3 virtual-bridge artifact handling
    CHECK(std::fabs(parse_pcie_speed_gts("16.0 GT/s PCIe") - 16.0) < 1e-6);
    CHECK(std::fabs(parse_pcie_speed_gts("Unknown") - 0.0) < 1e-6);
    CHECK(parse_pcie_width("16") == 16 && parse_pcie_width("x4") == 4);
    CHECK(normalize_pci_bus_id("00000000:09:00.0") == "0000:09:00.0");

    // TB3 chain (like W5700 over JHL7540 dock: virtual 2.5 GT/s bridges above 8.0 GT/s x4 dock) -> ~2.75 GB/s
    const std::vector<PcieHop> tb3_chain{
        {16.0, 16, 16.0, 16, true},   // GPU
        {16.0, 16, 16.0, 16, false},  // internal switch
        {8.0, 4, 16.0, 16, true},     // GPU dock upstream port (x4 Gen3)
        {8.0, 4, 8.0, 4, true},       // JHL7540 downstream
        {2.5, 4, 8.0, 4, true},       // virtual TB3 bridge artifact
        {2.5, 4, 2.5, 4, false},      // virtual TB3 host router artifact
        {8.0, 4, 8.0, 4, false},      // root port
    };
    const BridgeLinkInfo tb3 = analyze_pcie_chain(tb3_chain);
    CHECK(tb3.usb4_or_tb && std::fabs(tb3.gbps - 2.75) < 1e-3);
    // Effective constant for TB3 ~2.75 GB/s is ~0.14 (2.75 / 20.0 = 0.1375), not 0.55
    const double tb3_frac = apply_helper_pcie_bridge(0.34, tb3.gbps, 0.55, true);
    CHECK(std::fabs(tb3_frac - 0.1375) < 1e-4);
    CHECK(std::fabs(apply_helper_pcie_bridge(0.34, tb3.gbps, 0.55, false) - 0.34) < 1e-6);  // old rule keeps primary
    CHECK(std::fabs(apply_helper_pcie_bridge(-1.0, tb3.gbps, 0.55, true) - 0.1375) < 1e-4);  // failed primary probe

    // Internal ASPM idle primary GPU (cur=2.5, max=16.0 under cur=16.0 x8 root port): stays fast (~13.4 GB/s)
    const std::vector<PcieHop> aspm_x8{
        {2.5, 8, 16.0, 8, false},
        {16.0, 8, 32.0, 8, false},
    };
    const BridgeLinkInfo x8 = analyze_pcie_chain(aspm_x8);
    CHECK(!x8.usb4_or_tb && x8.gbps > 12.0 && x8.gbps < 15.0);
    // Fast x16 helper (>= 20 GB/s) leaves primary fraction untouched
    CHECK(std::fabs(apply_helper_pcie_bridge(0.34, 26.0, 0.55, true) - 0.34) < 1e-6);
    CHECK(std::fabs(apply_helper_pcie_bridge(0.55, 26.0, 0.55, true) - 0.55) < 1e-6);

    // Genuine Gen1 x4 electrical link (no faster downstream bridge -> not TB3): stays ~0.85 GB/s
    const std::vector<PcieHop> genuine_gen1{
        {2.5, 4, 16.0, 16, false},
        {2.5, 4, 8.0, 4, false},
    };
    const BridgeLinkInfo gen1 = analyze_pcie_chain(genuine_gen1);
    CHECK(!gen1.usb4_or_tb && std::fabs(gen1.gbps - 0.85) < 1e-2);

    // P5 link-cost-aware remote placement
    CHECK(choose_remote_placement(false, "stripe", 2.75, true) == "layer");
    CHECK(choose_remote_placement(false, "stripe", 3.35, false) == "layer");
    CHECK(choose_remote_placement(false, "stripe", 13.4, false) == "stripe");
    CHECK(choose_remote_placement(false, "stripe", -1.0, false) == "stripe");
    CHECK(choose_remote_placement(true, "stripe", 2.75, true) == "stripe");
    CHECK(choose_remote_placement(true, "auto", 2.75, true) == "layer");
    CHECK(choose_remote_placement(true, "layer", 26.0, false) == "layer");

#if defined(__linux__)
    // Synthetic sysfs chain read
    {
        namespace fs = std::filesystem;
        const fs::path root = fs::temp_directory_path() / "strata-p5-sysfs-test";
        std::error_code ec;
        fs::remove_all(root, ec);
        const fs::path bridge = root / "0000:00:1a.0";
        const fs::path dev = bridge / "0000:09:00.0";
        fs::create_directories(dev, ec);
        auto write = [](const fs::path& p, const char* s) { std::ofstream f(p); f << s << '\n'; };
        write(bridge / "vendor", "0x8086"); write(bridge / "device", "0x7a48");
        write(bridge / "current_link_speed", "8.0 GT/s PCIe"); write(bridge / "current_link_width", "4");
        write(bridge / "max_link_speed", "16.0 GT/s PCIe"); write(bridge / "max_link_width", "4");
        write(dev / "vendor", "0x1002"); write(dev / "device", "0x7312");
        write(dev / "current_link_speed", "8.0 GT/s PCIe"); write(dev / "current_link_width", "4");
        write(dev / "max_link_speed", "16.0 GT/s PCIe"); write(dev / "max_link_width", "16");
        const BridgeLinkInfo synthetic = read_pcie_chain_from_root(dev.string());
        CHECK(!synthetic.usb4_or_tb && std::fabs(synthetic.gbps - pcie_effective_gbps(8.0, 4)) < 1e-4);
        fs::remove_all(root, ec);
    }
#endif

    if (failed == 0) std::printf("decode_defaults_test: ok\n");
    return failed ? 1 : 0;
}
