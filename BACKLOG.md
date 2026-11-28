# Backlog

Mirrors the open items in the [Issues tab](https://github.com/CryptoJones/StraylightSprawl/issues). Keep the two in sync.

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
