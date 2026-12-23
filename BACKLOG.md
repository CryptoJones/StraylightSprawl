# Backlog

Mirrors the open items in the [Issues tab](https://github.com/CryptoJones/StraylightSprawl/issues). Keep the two in sync.

## [#25] feat(hetero): link-cost-aware hetero defaults — disjoint-adapt, tail-skip, pcie_frac from helper bridge (P5)

**Issue:** https://github.com/CryptoJones/StraylightSprawl/issues/25 · **Status:** resolved (fixed by PR #26) · **Found:** 2026-12-23 on ronin28 (RTX 4060 8 GB + Radeon Pro W5700 8 GB over TB3).

Makes heterogeneous multi-GPU/helper runs choose defaults automatically without hand-tuned flags:
1. **Helper upstream bridge `pcie_frac`:** Queries PCI bus IDs (`cudaDeviceGetPCIBusId` / optional v1 ABI tail `device_pci_bus_id` in `strata_helper_api`) and inspects upstream sysfs PCIe bridge chains via `strata::program::decode_defaults`, recognizing Thunderbolt/USB4 virtual `2.5 GT/s` bridge artifacts (`~2.75 GB/s` TB3 ceiling -> `~0.14` under `/20`) and capping both startup `pcie_frac` and `PcieAuto` while leaving `STRATA_PCIE_FRAC_DEFAULT=old` and explicit `--pcie-frac` untouched.
2. **Helper-aware tail-skip (`src/core/expert_source.cpp`):** Enables `STRATA_ROUTE_TAIL_SKIP` when helper tiers are active (`remote_count > 0`) by skipping only unheld CPU-missed tail experts (`!helper_holds(e)`) while never skipping experts resident in primary or helper VRAM, and accounting combined primary+helper coverage in the `#1884` residency gate.
3. **`--vram-elastic` with helpers (`src/program/generate.cpp`):** Removes the helper exclusion so CUDA0 (and any layer-split stages) can resize physical segments while helper caches remain fixed on their own GPUs, and excludes helper-held experts from `VRAM` grow fallback refills.
4. **Auto `disjoint-adapt` & link-cost placement:** Defaults `STRATA_DISJOINT_ADAPT` to ON (`=0` opt-out; disabled by default under `--helper-shadow` to preserve single-GPU identity) in both `generate.cpp` and `InklingSession::adapt_primary_cache`, and adds `--expert-cache-remote-placement auto` (default for multi-helper) selecting `"layer"` behind USB4/TB or `< 10 GB/s` links and `"stripe"` on fast links.

**Measured:** Rebased onto `088b10ed7` (`PR #27`): CPU `ctest` (`46 passed`, `expert_multi_test` skipped — no AVX-512, `0 failed`), CUDA `sm_89` compile + `CUDA_VISIBLE_DEVICES=""` CPU-mode tests (`6/6` incl. `resident_foreign_helper_test`), and `gfx1010` HIP compile (`STRATA_RDNA1_SDWA_DOT=ON`) of `strata`, `strata_helper_hip`, `strata_helper_inkling2_hip`, `inkling2_hip_helper_parity`, `hip_intrinsics`, `decode_defaults_test`, and `helper_abi_test` (`2/2` passed). Paired W5700 A/B (`results/p5-ab`, Inkling-2-Mini-UD-Q4_K_XL, same-session `2+2` reps, 128-token temp-0): 128/128 token parity across all 8 runs; `N=1024` decode `3.445 -> 3.575 tok/s` (`+3.77%`), `N=1600` decode `4.88 -> 4.755 tok/s` (`-2.56%`, inside day drift).

## [#24] perf(hetero): transfer hygiene — meta prefix, q8_1 x upload, pinned async fills (P3)

**Issue:** https://github.com/CryptoJones/StraylightSprawl/issues/24 · **Status:** resolved (fixed by PR #27; GPU A/B parked) · **Found:** 2026-12-23 on ronin28 (RTX 4060 Laptop 8 GB + Radeon Pro W5700 8 GB gfx1010 over Thunderbolt 3).

Four separate commits: `STRATA_HELPER_CAP_Q8_1_X` host `block_q8_1` x upload (36 bytes per 32 elements vs FP32 4 bytes each, ~3.56x smaller by design arithmetic), `STRATA_HELPER_CAP_USED_PREFIX` used-prefix meta uploads plus reduced-row D2H, `STRATA_HELPER_CAP_ASYNC_FILL` pinned fill ring and fill stream, and `STRATA_HELPER_VERIFY_SLOT=1` opt-in for the whole-slot startup read-back. `--stats` prints returned/full-row and uploaded/full-x counters so each commit can be A/B'd separately. Workers with a shorter ABI tail keep the old FP32/full-meta/synchronous path; the P4b Q8_1+dp4a device kernels and SDWA-off FP32 fallback are unchanged.

**Measured:** CPU ctest mirror 47 tests (46 passed, `expert_multi_test` skipped), gfx1010 HIP compile of both helper libraries plus `strata_engine`/`helper_abi_test` against the CPU-reference worker, no device launch. **Unmeasured:** GPU A/B, Thunderbolt byte rates, warm decode tok/s and E2E token parity are parked behind the W5700 queue; no performance gain is claimed.

## [#22] Thread ExpertGeom through the helper open path

**Issue:** https://github.com/CryptoJones/StraylightSprawl/issues/22 · **Status:** resolved (fixed by PR #23) · **Found:** 2026-12-23 on ronin28.

The generic helper path took `n_embd`, `n_ff`, `max_tokens`, and `k` from the Qwen3.8 constants in `expert.hpp`. `ExpertGeom` now carries that shape from `ModelGeometry` and the session `K` into `ForeignExperts`, `RemoteExperts`, `PeerExperts`, and `RemoteExpertOpt`. Defaults stay the Qwen3.8 pack (cap 80, ReduceMeta 640 bytes at `k=10`). The default `qwen4exp` guard accepts any positive `block_count` and `embedding_length`. Head counts stay 24/2. `n_ff` is not read from the GGUF. CPU Q2_0 kernels stay compile-time 2560. The SYCL copies were not threaded.

CPU ctest: 46 passed, `expert_multi_test` skipped (no AVX-512). gfx1010 HIP compile of `strata_engine` and both helper libraries: 123/123, devices hidden. Paired N=1600 tie-break against a same-session `origin/main` control, same SDWA helper: control 4.94 and 4.00 tok/s (mean 4.47), P0 4.39 and 4.38 (mean 4.385), decode −1.9%, rep-1 tokens identical.

## [#20] perf(inkling2): quantize activations to Q8_1 and use dp4a/SDWA in HIP helper

**Issue:** https://github.com/CryptoJones/StraylightSprawl/issues/20 · **Status:** resolved (fixed by PR #21) · **Found:** 2026-12-23 on ronin28 (Inkling-2-Mini-UD-Q4_K_XL, Radeon Pro W5700 8 GB gfx1010).

Switches pure NVFP4 and pure Q8_0 expert dot kernels in `src/helpers/inkling2_hip_helper.cu` from scalar FP32 dequant to `Q8_1` activation quantization (`quantize_q8_1_rows`) + `__dp4a`/`__byte_perm` when `gfx_arch_uses_sdwa_or_dot4` is enabled (including `gfx1010`/`gfx1011` under `STRATA_RDNA1_SDWA_DOT=ON` and dot4/SDWA targets by default), while keeping FP32 fallback when `OFF` on RDNA1 and double-precision `dot_typed_block` for mixed low-bit experts. Verified W5700 parity (`ON` L2 `<= 0.00924 <= 0.014`, `OFF` `<= 5.01e-5 <= 6e-5`, `13/13` low-bit `<= 1e-3`), 128/128 temp-0 E2E token parity vs `main`, and decode `kernel_us_median` `1729.7 -> 352.1–355.0 us` (`N=1600` `4.460 -> 5.120 tok/s`).

## [#14] hip(rdna1): gate SDWA dp4a for gfx1010/gfx1011 behind STRATA_RDNA1_SDWA_DOT

**Issue:** https://github.com/CryptoJones/StraylightSprawl/issues/14 · **Status:** resolved (fixed by PR #15) · **Found:** 2026-12-23 on ronin28 (Radeon Pro W5700 8 GB gfx1010).

Extends the SDWA `v_mul_i32_i24` / `v_add3_u32` `dp4a()` gate in `include/strata/hip_compat/intrinsics.hpp` from `__gfx1012__`-only to include `__gfx1010__` and `__gfx1011__` behind opt-in CMake option `STRATA_RDNA1_SDWA_DOT` (default `OFF` in `cmake/hip_backend.cmake`), keeping `_strata_hip_unvalidated` and `CMakeLists.txt` `STRATA_VENDOR_INKLING2_HIP_ARCHS` (`"gfx1030"`) unchanged. Verified CPU `ctest`, `gfx1010`/`gfx1011` builds, and W5700 parity (`hip_intrinsics` + `inkling2_hip_helper_parity` ON vs OFF).

## [#13] inkling2 HIP helper ships caps=0 / begin_reduced=nullptr — no D2H reduction over Thunderbolt

**Issue:** https://github.com/CryptoJones/StraylightSprawl/issues/13 · **Status:** closed (fixed by this PR) · **Found:** 2026-12-22 on ronin28 (Inkling-2-Mini-UD-Q4_K_XL, RTX 4060 8 GB + Radeon Pro W5700 8 GB over Thunderbolt3, 32 GB RAM).

`src/helpers/inkling2_hip_helper.cu` registered its v1 ABI table with `0 // caps` and `nullptr // begin_reduced`, while the sibling `src/helpers/hip_helper.cu` ships `STRATA_HELPER_CAP_REDUCE` + `w_begin_reduced`. The core gate in `src/core/foreign_experts.cpp` (`remote_opt_ && active() && !shadow_ && supports_reduce()`) therefore never took the reduce path on the inkling2 CustomLayout tier.

**Measured:** Arm B sweep at strata 52ef7f71e — `returned_bytes == full_row_bytes` EXACTLY at every tier (565346304 == 565346304 at N=1024, decode 3.65 tok/s). The helper computed experts on the W5700 but shipped every full row back over Thunderbolt with zero reduction.

**Wanted:** register `STRATA_HELPER_CAP_REDUCE` and a real `begin_reduced` so the helper reduces expert outputs on-device and returns the reduced result instead of full per-expert rows (~8x D2H byte cut, 8 experts/row → 1 reduced row). The inkling2 session has no `RemoteExpertOpt` (that class is hard-wired to the Frankenstein geometry), so the core also needs a direct per-window weights hook for the CustomLayout path.

## [#7] Support V620/HIP expert helper together with the resident low-RAM expert mode

**Issue:** https://github.com/CryptoJones/StraylightSprawl/issues/7 · **Status:** open · **Found:** 2026-11-28 on ronin28 (Coder IQ1_M, RTX 4060 8 GB + Radeon Pro V620 32 GB, 31 GB RAM).

`setup.py` picks `--resident-experts` for this PC's low-RAM mode, but the engine refuses any remote/helper expert cache with it:

```
strata generate: --resident-cpu-experts does not support remote expert caches
```

Source: `src/program/generate.cpp:2597-2600` (`o.resident_cpu_experts && remote_caches`), where `foreign_helper` (`--helper-worker` + `--expert-cache-helper`) counts as a remote cache.

**To reproduce:** build `libstrata_helper_hip.so` (`-DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1030`), add `--helper-worker <path> --helper-device 0 --expert-cache-helper auto` to `strata-coder-iq1_m.json`, leave `--resident-experts` in place, start the server.

**Actual:** engine exits before ready; no expert tier on the V620. Removing `--resident-experts` starts the engine and puts 11,721 experts (22.3 GiB) on the V620, but loses the resident RAM mode.

**Wanted:** let a foreign helper worker coexist with the resident CPU-expert mode (as the layer-split path already does with its own swaps), or have setup detect a configured helper worker and choose the file-backed low-RAM mode itself instead of emitting a config the engine rejects. Document whichever behavior is chosen in `docs/SECOND_GPU.md` / `docs/AI_SETUP.md`.
