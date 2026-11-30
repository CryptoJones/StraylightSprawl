# Inkling 2 Mini (alternate engine)

Inkling 2 Mini is a small multimodal thinking MoE from Thinking Machines Lab. It is **not** the model the
Strata engine in this repository runs:

| | Qwen3.8-Flash-Next (the Strata engine) | Inkling 2 Mini (this path) |
| --- | --- | --- |
| GGUF architecture | `qwen4exp` (48 layers, 512 experts) | `inkling2_loop` (24 physical blocks, 6-17 run three times, 128 experts, 8 active) |
| Engine | `strata --serve` (custom CUDA/HIP engine + helpers) | upstream `llama-server` |
| API surface | OpenAI + Anthropic + Responses, Monitor, MCP | llama-server's own web UI and OpenAI-compatible API |

`include/strata/artifact/gguf_reader.hpp`'s architecture guard rejects `inkling2_loop`, so setup builds a
**separate** upstream llama-server for it. The Strata engine, its ggml pin, its prepared packs and the expert
helper workers are not changed and are not used by this model.

## Install

The model menu offers a new choice, or use the command line:

```sh
./setup.sh --setup --family inkling2 --model I2-Q4_K_XL     # Linux
START-HERE.bat --setup --family inkling2 --model I2-Q4_K_XL # Windows
```

The sizes use an `I2-` prefix to keep them distinct from Qwen's quant names:

| Choice | GGUF (Unsloth) | Weights | Comfortable card |
| --- | --- | ---: | --- |
| `I2-IQ1_S` | `Inkling-2-Mini-UD-IQ1_S.gguf` | 7.8 GB | 12 GB |
| `I2-Q2_K_XL` | `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 9.1 GB | 12-16 GB |
| `I2-Q3_K_XL` | `Inkling-2-Mini-UD-Q3_K_XL.gguf` | 13.6 GB | 16 GB |
| `I2-Q4_K_XL` | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | 24 GB (recommended) |
| `I2-Q8_K_XL` | `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22.9 GB | 32 GB |

Add a KV cache on top (roughly 0.3-0.4 GB at 8K, growing with the context). The looped middle layers run
three times per token, so a smaller GGUF is not as fast per token as a non-looped model of the same size.

Options specific to this family:

- `--context N` - any positive context; setup offers 8K, 32K (default), 64K, 128K, 256K, 512K and 1M. The
  model was trained to 1M tokens, but the KV cache grows with it.
- `--vision no` - skip the 0.6 GB `mmproj-F16.gguf` projector (text-only chat). On by default so images work.
- `--no-draft` - skip the ~0.5 GB DSpark drafter and speculative decoding. On by default.
- `--host 0.0.0.0 --api-key KEY --port 8080` - network settings, as with a Strata model.
- `--models-dir DIR` / `--gguf-dir DIR` - where the GGUFs go, or a folder holding the exact pinned filenames.

All model files come from `unsloth/Inkling-2-Mini-GGUF` at a fixed revision and are checked against their
pinned sizes and SHA-256. Use the root files, not the repository's `Old_Support/` or `Mainline_Support/`
copies: the older layouts were written before the loop-scale fixes and can produce wrong output.

## What setup does

1. Downloads the pinned llama.cpp source (`LLAMA_SERVER_COMMIT`) into `third_party/llama.cpp-server/`. It is a
   **newer** pin than the Strata engine's ggml pin: it includes `inkling2_loop` (llama.cpp #32694), the NVFP4
   loop-pass scale fix (#32704), NVFP4 pass-through (#33062) and the tau expansion (#33186). Older llama.cpp
   builds report much worse perplexity with these GGUFs.
2. Compiles `llama-server` into `engine-inkling/`, with CUDA when an NVIDIA card is present, HIP on a Linux AMD
   card, and CPU-only otherwise (CPU inference works but is much slower). It needs a C++ compiler and, for GPU
   builds, the CUDA Toolkit or ROCm; setup offers to install the CUDA dependencies as it does for the engine.
3. Downloads the GGUF, the projector and (unless disabled) the DSpark drafter into
   `Strata-data/models/inkling2/`.
4. Writes `strata-i2-<quant>.json` and `run-i2-<quant>.sh` / `.bat`. The config has `"server": "llama-server"`
   and the engine's own flags (`-m`, `-c 32768`, `-ngl 99`, `--jinja`, `--temp 1.0 --top-p 1.0 --top-k 0
   --min-p 0.0`, plus `--mmproj` and the DSpark flags when enabled).

The engine command is built from that config at start; `--host`, `--port` and `--api-key` given on a later
start are applied without rewriting the file. The run script starts llama-server directly.

## Using it

After setup, run `./setup.sh` / `START-HERE.bat` (with several models installed, pick the Inkling one), or the
generated `run-i2-*.sh` / `.bat`. llama-server serves:

- a chat page at `http://127.0.0.1:8080/` (images can be attached there when the projector is installed);
- an OpenAI-compatible API at `http://127.0.0.1:8080/v1` (any API key is accepted unless `--api-key` was set).

Closing the server window stops the model. A plain start never recompiles or redownloads anything.

**Not available on this path:** Strata's Monitor and live metrics, the Anthropic `/v1/messages` and OpenAI
Responses `/v1/responses` dialects, tool-call recovery, conversation cache, MCP tools, reasoning-effort control,
multi-GPU layer splitting, and the V620/HIP expert helper. Those are features of the custom engine, which
cannot load an `inkling2_loop` GGUF. The helper card is idle for Inkling 2 Mini.

## Build and evidence

`engine-inkling/BUILD.json` records the llama.cpp commit and backend; setup rebuilds only when the commit
changes. Upstream llama.cpp's own Inkling 2 Mini support is documented in
[llama.cpp PR #32694](https://github.com/ggml-org/llama.cpp/pull/32694) and the fixes linked above. The
quantization sizes and sampling defaults follow Unsloth's published model card; this fork has **not** measured
Inkling 2 Mini's speed, quality or VRAM on the machines it benchmarks for Qwen3.8-Flash-Next, and makes no
performance claim for this path.
