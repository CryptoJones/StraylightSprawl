# Inkling 2 Mini — native CUDA + HIP path

Inkling 2 Mini (`inkling2_loop`, 24 physical blocks with blocks 6–17 looped three times, 128 routed experts
with 8 active) is a different architecture from the `qwen4exp` model the Strata engine normally runs. This
build has a **native** path for it: the NVIDIA card runs dense weights, attention, short convolutions,
the loop controller and the output head; the AMD card runs the routed experts through the
`strata_helper_api_v1` helper. That is the same heterogeneous split this fork uses for Qwen — unlike the
earlier llama-server experiment, which could not use both cards together.

## Status

- **Works:** text-only one-shot decode and the `--serve` line protocol; 24 physical / 48 logical visits;
  F32, Q8_0/BF16 dense tensors; NVFP4, Q8_0 and the low-bit helper formats (`IQ1_S`, `IQ2_XXS`, `IQ2_XS`,
  `IQ2_S`, `Q2_0`, `MXFP4`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q3_K`) on blocks 0–23; CUDA0 + HIP0 expert
  offload through `ForeignExperts`; batched prefill in chunks of up to 8 tokens; an opt-in CUDA0 primary
  expert cache; and sampling plus chat-boundary stripping in the HTTP service.
- **Verified on hardware:** RTX 4060 (CUDA 13.1, sm_89) and Radeon Pro V620 (gfx1030, ROCm 7.1).
  `inkling2_gguf_test`, `inkling2_model_test`, `inkling_ops_parity`, `inkling_attn_parity`,
  `inkling_session_parity`, `inkling2_expert_parity` and the HIP helper parity suite pass, including
  primary-cache token-0 bitwise equality, 8-token batch tolerance, the primary/helper/CPU split case and
  a two-consecutive-`GEN` regression that catches request-state carryover.
- **Measured:** see [Measured results](#measured-results-rtx-4060--v620-ud-q4_k_xl) below. Batched prefill
  is a real improvement; the primary cache is opt-in and did **not** improve decode on this hardware.
- **Not included here:** vision projector, DSpark drafter and MCP tools. The separately vendored upstream
  engine in `third_party/strata-inkling2/` is a different binary: its fast path needs dual NVIDIA GPUs with
  sm_120a, so on this machine it measured 1.2–1.4 tok/s rather than the upstream ~80 tok/s claim.

## Build

CUDA engine (CUDA 13.1 at `/usr/local/cuda-13.1`; the Inkling ops are compiled in by default):

```sh
cmake -G Ninja -S . -B build-native -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DSTRATA_GGML_DIR="$PWD/third_party/llama.cpp" -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_BUILD_INKLING2_TESTS=ON
cmake --build build-native --target strata inkling_session_parity
```

HIP expert helper for the V620:

```sh
cmake -G Ninja -S . -B build-hip-native -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_GGML_DIR="$PWD/third_party/llama.cpp" \
  -DSTRATA_BUILD_INKLING2_TESTS=ON
cmake --build build-hip-native --target strata_helper_inkling2_hip
```

## Weights

Use `unsloth/Inkling-2-Mini-GGUF` at pinned revision `8078d149286eec7193795413b9e0643da6d11fa1`.
`Inkling-2-Mini-UD-Q4_K_XL.gguf` is the primary supported file (17.6 GB, SHA-256 `e6427665...`;
NVFP4 on blocks 0–19 and Q8_0 on 20–23). The helper and engine also accept the low-bit expert formats
found in the smaller `UD-Q2_K_XL` / `UD-IQ1_S` / `UD-Q3_K_XL` GGUFs, subject to helper coverage. The
GGUF reader validates architecture, metadata and the required tensor inventory. The installer offers
`--family inkling2 --model I2-Q4_K_XL`.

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
3. Builds the HIP helper library (`strata_helper_inkling2_hip`) for the detected AMD architecture
   (e.g. `gfx1030` for the V620).
4. Writes `strata-i2-q4_k_xl.json` with `--inkling2 <gguf>`, `--helper-worker <so>`, `--helper-device 0`,
   `--kv int8`, `--max-context 32768`, and the tokenizer path.
5. Writes `run-i2-q4_k_xl.sh` that starts the model through `serve/server.py --engine strata --port 8082`.

## Run (manual / CLI)

```sh
./build-native/strata --inkling2 /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --tokens "15496,995" --max-new 48 --max-context 32768 --prefill 8 \
  --helper-worker ./build-hip-native/libstrata_helper_inkling2_hip.so --helper-device 0 \
  --kv int8 --stats
```

`--tokens` takes pre-tokenized token IDs. Inkling-specific options:

- `--prefill N` runs the prompt in chunks; the Inkling driver caps `N` at 8. With `--serve` the default is
  already 8. Chunked prefill produces the same greedy token IDs as token-at-a-time evaluation.
- `--expert-cache N|auto` enables the opt-in CUDA0 primary expert cache. `auto` sizes it from free VRAM
  after weights/KV/scratch (512 MiB reserved by default; `--vram-reserve` overrides). It is adaptive and
  reports `primary/helper/cpu` eval counts with `--stats`. See the measured result before enabling it.
- `--stats` prints prompt/decode tok/s, prefill chunk count, and the primary/helper/CPU eval split.
- `--serve` speaks the Qwen engine's line protocol, so `serve/server.py --engine strata` can host it:

```sh
./.venv/bin/python serve/server.py --engine strata --config strata-i2-q4_k_xl.json --port 8082
```

`GEN <max_new> [sampling keys] <ids>` accepts `temperature=`, `top_p=`, `top_k=`, `min_p=` and `seed=`;
absent keys keep greedy (argmax) decoding. The service stops at end-of-message tokens and the HTTP layer
strips structural chat wrappers from `/v1/messages` and `/v1/chat/completions`. The config needs
`--inkling2 <gguf>`, `--max-context`, `--helper-worker` and `--helper-device` in `args`, plus `tokenizer`.
Omit `--helper-worker` to run experts on the host CPU fallback. `--resident-cpu-experts` is accepted with
a foreign helper; helper-owned experts are excluded from CPU pinning.

## Measured results (RTX 4060 + V620, UD-Q4_K_XL)

21-token prompt, 48 decode tokens, `--kv int8`, helper on V620, service on port 8082 left running.
Throughput from `--stats` over the serve line protocol:

| Mode | Prompt | Decode | Greedy IDs |
| --- | --- | --- | --- |
| `--prefill 1` (token at a time) | 5.65 tok/s (3717 ms) | 9.88 tok/s (4856 ms) | baseline |
| `--prefill 8` | 16.38 tok/s (1282 ms) | 11.52 tok/s | identical |
| `--prefill 8 --expert-cache auto` | — | 10.13 tok/s | identical |

The primary cache held 727 slots / 3.03 GiB and covered 75% of routed evals, but most layers still miss
one expert per token and still round-trip, so decode did not improve. An FP64 variant measured 4.77 tok/s;
the shipped kernel is FP32. The design doc's ~1,050-expert / 4.8 GiB estimate did not fit beside the live
8082 service. No speed claim is made for the primary cache.

## Current limits

- **Text-only:** no vision projector (mmproj is not downloaded or used).
- **Prefill chunks:** Inkling batches at most 8 tokens per chunk.
- **Primary cache is experimental:** opt-in only; FP32 dots give a small numerical difference (token 0 is
  bitwise identical, an 8-token batch had max absolute logit difference 1.075e-2). It did not improve
  decode on the measured setup.
- **Helper needs an AMD card for the fast path:** NVIDIA runs dense/attention/loop work, AMD runs routed
  experts. Without `--helper-worker`, experts fall back to the host CPU.
- **Quant coverage:** all helper-supported expert types listed under Status are accepted on GPU; types
  outside that set keep the CPU fallback. The installer currently offers only `I2-Q4_K_XL`.

## Design and evidence

- `docs/INKLING2_NATIVE_DESIGN.md` — verified metadata, tensor layouts, compute graph, helper ABI plan and
  steps S0–S8, plus a short implementation-status note.
- `third_party/strata-inkling2/BUILD_REPORT.md` — standalone build of the vendored upstream engine.
- Tests: `inkling2_gguf_test`, `inkling2_model_test`, `inkling2_sampler_test`, `inkling_ops_parity`,
  `inkling_attn_parity`, `inkling_session_parity`, `inkling2_expert_parity`, `inkling2_hip_helper_parity`,
  `resident_foreign_helper_test`.
