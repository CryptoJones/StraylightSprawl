# Inkling 2 Mini — native CUDA + HIP path

Inkling 2 Mini (`inkling2_loop`, 24 physical blocks with blocks 6–17 looped three times, 128 routed experts
with 8 active) is a different architecture from the `qwen4exp` model the Strata engine normally runs. This
build now has a **native** path for it: the NVIDIA card runs dense weights, attention, short convolutions,
the loop controller and the output head; the AMD card runs the NVFP4+SITU routed experts through the
`strata_helper_api_v1` helper. That is the same heterogeneous split this fork uses for Qwen — unlike the
earlier llama-server experiment, which could not use both cards together.

## Status

This is a first vertical slice, not full parity with the Qwen experience:

- **Works:** text-only one/few-token decode with `strata --inkling2`; 24 physical / 48 logical
  visits; F32, Q8_0/BF16 dense and NVFP4/Q8_0 experts; CUDA0 + HIP0 expert offload through `ForeignExperts`.
- **Verified on hardware:** RTX 4060 (CUDA 13.1, sm_89) and Radeon Pro V620 (gfx1030, ROCm 7.1).
  Parity suites pass for the GGUF reader, CPU oracle, CUDA ops, attention, session decode, CUDA expert
  kernels and the HIP helper (max relative error 0.095 against the CPU oracle, tolerance 0.10).
- **Executed on this machine:** the pinned 17.6 GB `UD-Q4_K_XL` GGUF loaded on the 4060 with the V620 helper
  (29.96 GiB free) and decoded 32 tokens with `--tokens "15496,995"`: 48 visits, `helper_evals=11616`,
  `cpu_fallback_evals=1056`. No quality claim is made for those token IDs.
- **Not included yet:** chat web UI, OpenAI/Anthropic HTTP APIs, `--serve` protocol, MCP tools, vision
  projector, DSpark drafter, chunked prefill, and the smaller `IQ1_S`/`Q2_K_XL`/`Q3_K_XL` or `Q8_K_XL`
  expert formats. Only the `UD-Q4_K_XL` weight layout (NVFP4 on blocks 0–19, Q8_0 on 20–23) is covered.
  No real-model quality or speed measurement has been made.

## Build

CUDA engine (the Inkling ops are compiled in by default):

```sh
cmake -G Ninja -S . -B build-native -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DSTRATA_GGML_DIR="$PWD/third_party/llama.cpp" -DSTRATA_BUILD_TESTS=ON
cmake --build build-native --target strata
```

HIP expert helper for the V620:

```sh
cmake -G Ninja -S . -B build-hip-native -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_GGML_DIR="$PWD/third_party/llama.cpp" \
  -DSTRATA_BUILD_INKLING2_TESTS=ON
cmake --build build-hip-native --target strata_helper_inkling2_hip
```

Add `-DSTRATA_BUILD_INKLING2_TESTS=ON` to the CUDA build to compile the synthetic parity tests.

## Weights

Use `unsloth/Inkling-2-Mini-GGUF` at pinned revision `8078d149286eec7193795413b9e0643da6d11fa1`;
`Inkling-2-Mini-UD-Q4_K_XL.gguf` is the supported file (17.6 GB, SHA-256 `e6427665...`).
The GGUF reader validates the architecture, metadata and the required tensor inventory.
The installer offers this model in its menu: `--family inkling2 --model I2-Q4_K_XL`.

## Setup (installer)

The setup flow downloads the GGUF, extracts the tokenizer, builds the HIP helper library and writes a run
config. It serves through `serve/server.py --engine strata` on port 8082 by default.

```sh
./setup.sh --family inkling2 --model I2-Q4_K_XL --yes
```

What setup does:

1. Downloads `Inkling-2-Mini-UD-Q4_K_XL.gguf` into the data folder and verifies its SHA-256.
2. Extracts the tokenizer with `tools/strata_tokenizer.py` (`pre=inkling2`) and strips `{% generation %}`
   tags from the chat template for Jinja compatibility.
3. Builds the HIP helper library (`strata_helper_inkling2_hip`) from the existing CMake target for the
   detected AMD GPU architecture (e.g. `gfx1030` for the V620).
4. Writes `strata-i2-q4_k_xl.json` with `--inkling2 <gguf>`, `--helper-worker <so>`, `--helper-device 0`,
   `--kv int8`, `--max-context 32768`, and the tokenizer path.
5. Writes `run-i2-q4_k_xl.sh` that starts the model through `serve/server.py --engine strata --port 8082`.

## Current limits

- **Text-only:** no vision projector (the mmproj is not downloaded or used).
- **Greedy decode:** the first service slice ignores sampling keys (temperature, top-p, etc.).
- **Q4_K_XL only:** the other quant sizes (`IQ1_S`, `Q2_K_XL`, `Q3_K_XL`, `Q8_K_XL`) are not in the
  installer yet; only the `UD-Q4_K_XL` weight layout (NVFP4 on blocks 0–19, Q8_0 on 20–23) is covered.
- **Needs both NVIDIA and AMD cards:** the NVIDIA card runs dense weights and attention; the AMD card
  runs the routed experts through the HIP helper. A PC with only one kind of card cannot run it.
- **No installer chat UI changes:** the existing setup menu and prompts are unchanged for Qwen/Swift/Coder/
  Unsloth; inkling2 is a separate family choice.
- **No quality or speed measurement:** no real-model benchmark has been run yet.

## Run (manual / CLI)

```sh
./build-native/strata --inkling2 /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --tokens "1,2,3" --max-new 64 --max-context 32768 \
  --helper-worker ./build-hip-native/libstrata_helper_inkling2_hip.so --helper-device 0
```

`--tokens` takes pre-tokenized token IDs; use the one-shot mode for smoke tests. For the HTTP service,
`--serve` speaks the same line protocol as the Qwen engine, so `serve/server.py --engine strata` can host it:

```sh
# tokenizer/vocab are extracted from the GGUF with tools/strata_tokenizer.py (pre=inkling2)
./.venv/bin/python serve/server.py --engine strata --config strata-i2-q4_k_xl.json --port 8082
```

That exposes `/v1/chat/completions` and `/v1/messages` on port 8082 with CUDA0 dense + V620 experts. The
config needs `--inkling2 <gguf>`, `--max-context`, `--helper-worker` and `--helper-device` in `args`, plus
`tokenizer` pointing at the extracted directory. Omit `--helper-worker` to run the expert path on the host
CPU fallback. `--resident-cpu-experts` is accepted together with a foreign helper (BACKLOG #7 fix);
helper-owned experts are excluded from CPU pinning.

## Design and evidence

- `docs/INKLING2_NATIVE_DESIGN.md` — verified metadata, tensor layouts, compute graph, helper ABI plan and steps S0–S8.
- `INKLING2_SLICE.md` — CUDA/HIP expert slice report.
- Tests: `inkling2_gguf_test`, `inkling2_model_test`, `inkling_ops_parity`, `inkling_attn_parity`,
  `inkling_session_parity`, `inkling2_expert_parity`, `inkling2_hip_helper_parity`,
  `resident_foreign_helper_test`.
