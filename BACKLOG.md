# Backlog

Mirrors the open items in the [Issues tab](https://github.com/CryptoJones/StraylightSprawl/issues). Keep the two in sync.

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
