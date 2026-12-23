# Native Inkling 2 Mini (`inkling2_loop`) Design for StraylightSprawl (CUDA + HIP Dual-GPU)

**Status:** Design specification (no source-code changes).  
**Target engine:** `strata` (`/home/akclark/source/repos/StraylightSprawl`).  
**Target hardware:** RTX 4060 8 GB (`CUDA0`, primary dense/attention/loop/head/state) + Radeon Pro V620 32 GB (`HIP0` via `strata_helper_api_v1`, routed experts).  
**Reference pins:**
- Upstream `llama.cpp` commit `e18d1b21505423004e48b85403e3c699407e97c1` (`src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/llama-arch.cpp`, `src/llama-graph.cpp`, `src/models/dflash.cpp`, `src/models/dspark.cpp`, `tools/mtmd/models/inkling2v.cpp`, `conversion/inkling2.py`).
- Unsloth GGUFs `unsloth/Inkling-2-Mini-GGUF` at revision `8078d149286eec7193795413b9e0643da6d11fa1` (`Inkling-2-Mini-UD-{IQ1_S,Q2_K_XL,Q3_K_XL,Q4_K_XL,Q8_K_XL}.gguf`, `mmproj-F16.gguf`, `dspark-Inkling-2-Mini-Q8_0.gguf`).

---

## Executive Summary

Inkling 2 Mini is **not** a small variant of `qwen4exp`. Its GGUF architecture (`inkling2_loop`) has 24 physical blocks with blocks `[6, 18)` looped for 3 passes (48 logical layer visits), 128 routed experts (`k = 8` active, `n_ff = 1152`), **SITU** activation (`situ_beta = 4.0`, `situ_linear_beta = 25.0`), no RoPE (learned relative-position bias + per-query attention sinks + log-scaled `tau`), 4 causal short convolutions per layer (two with input-dependent per-head taps on full-attention layers), depth-wise attention residuals (`attn_res.block_size = 6`), and low-rank cross-pass loop controllers (`gate_rank = 64`). Crucially, **every Unsloth quantization** uses `NVFP4` (`ggml_type = 40`) with per-expert FP32 `.scale` tensors on at least part of its routed experts (`40/48` expert tensors in `UD-Q4_K_XL` and `UD-Q8_K_XL`), and `n_ff = 1152` is **not divisible by 256** (`1152 = 18 × 64 = 36 × 32`).

For the target **RTX 4060 8 GB + Radeon Pro V620 32 GB** machine:
- Strata's `--layer-split` is CUDA-only (`cudaGetDeviceCount`); heterogeneous CUDA + HIP offload uses the **Frankenstein helper-ABI** (`include/strata/helper/strata_helper_abi.h`, `ForeignExperts`, `libstrata_helper_hip.so`).
- Because physical weights for blocks `6–17` are shared across all 3 passes, Inkling has only `24 × 128 = 3,072` physical experts (`15.80 GB` / `14.71 GiB` total in `UD-Q4_K_XL`). **100% of Inkling's routed experts fit inside the V620's 32 GB VRAM** across all 5 Unsloth quants (`6.8–21.5 GB`), leaving the RTX 4060 8 GB dedicated to dense weights (`~1.32 GiB`), KV + shortconv state (`~0.6–2.2 GiB`), and optional hot primary expert caching.

---

## 1. Exact GGUF Metadata Keys and Tensor Inventory

All metadata keys and tensor schemas below were verified directly against `llama.cpp` (`e18d1b215`) and the live GGUF v3 binary headers at `unsloth/Inkling-2-Mini-GGUF` revision `8078d149`.

### 1.1 Main Backbone (`inkling2_loop`) Metadata Keys

| GGUF Key | Type | Value in `Inkling-2-Mini-UD-*` | Notes |
| --- | --- | --- | --- |
| `general.architecture` | `string` | `"inkling2_loop"` | Also `"inkling2"` supported upstream without loop |
| `general.name` / `general.size_label` | `string` | `"Inkling-2-Mini"` / `"128x1.8B"` | Informative |
| `inkling2_loop.block_count` | `uint32` | `24` | Physical blocks `blk.0..blk.23` (`n_phys`) |
| `inkling2_loop.context_length` | `uint32` | `1048576` | 1M trained context |
| `inkling2_loop.embedding_length` | `uint32` | `2304` | `n_embd` (divisible by 256: `9 × 256`) |
| `inkling2_loop.feed_forward_length` | `uint32` | `1152` | Dense/default `n_ff` (`18 × 64`, **not** `× 256`) |
| `inkling2_loop.expert_feed_forward_length` | `uint32` | `1152` | `n_ff_exp` |
| `inkling2_loop.expert_count` | `uint32` | `128` | `n_expert` per physical layer |
| `inkling2_loop.expert_used_count` | `uint32` | `8` | `k` active experts per token |
| `inkling2_loop.expert_weights_scale` | `float32` | `8.0` | Multiplies normalized router weights |
| `inkling2_loop.attention.head_count` | `int32[24]` | `[24] * 24` | `n_head = 24` on every layer |
| `inkling2_loop.attention.head_count_kv` | `int32[24]` | `[8] * 24` | `n_head_kv = 8` (3:1 GQA ratio) |
| `inkling2_loop.attention.key_length` | `uint32` | `128` | `n_embd_head_k = 128` (`n_embd_k_gqa = 1024`) |
| `inkling2_loop.attention.value_length` | `uint32` | `128` | `n_embd_head_v = 128` |
| `inkling2_loop.attention.key_length_swa` | `uint32` | `128` | Matches `key_length` |
| `inkling2_loop.attention.value_length_swa` | `uint32` | `128` | Matches `value_length` |
| `inkling2_loop.attention.layer_norm_rms_epsilon` | `float32` | `1e-6` (`9.99999997e-07`) | Used by all RMSNorms |
| `inkling2_loop.rope.dimension_count` | `uint32` | `0` | **No RoPE** on text backbone |
| `inkling2_loop.attention.sliding_window` | `uint32` | `1024` | `n_swa = 1024` |
| `inkling2_loop.attention.sliding_window_pattern` | `bool[24]` | `[T,T,T,T,T,F] * 4` | Full attn at physical `blk.{5, 11, 17, 23}` |
| `inkling2_loop.attention.relative_length` | `uint32` | `16` | `n_relative`: relative bias basis dim |
| `inkling2_loop.attention.relative_extent` | `uint32` | `1024` | `n_relative_extent`: max full-attn distance |
| `inkling2_loop.attention.qk_clip` | `float32` | `22.627417` (`16*sqrt(2)`) | L2 clip threshold for `Qcur` and `Kcur` |
| `inkling2_loop.attention.relative_clip` | `float32` | `8.0` | L2 clip threshold for `Rcur` |
| `inkling2_loop.attention.log_scale_floor` | `uint32` | `8192` | `n_log_scale_floor` for `tau` |
| `inkling2_loop.attention.log_scale_alpha` | `float32` | `0.1` | `f_log_scale_alpha` for `tau` |
| `inkling2_loop.shortconv.l_cache` | `uint32` | `4` | `n_shortconv_l_cache` (stores `l_cache - 1 = 3` past frames) |
| `inkling2_loop.activation.situ_beta` | `float32` | `4.0` | SITU gate softcap `beta` |
| `inkling2_loop.activation.situ_linear_beta` | `float32` | `25.0` | SITU linear/up softcap `lb` |
| `inkling2_loop.attn_res.block_size` | `uint32` | `6` | Depth-wise residual block interval (`core_start % 6 == 0`, `core_end % 6 == 0`) |
| `inkling2_loop.final_logit_softcapping` | `float32` | `30.0` | Applied to logits before vocab truncation |
| `inkling2_loop.vocab_size` | `uint32` | `201024` | Padded `token_embd` / `output` rows |
| `inkling2_loop.vocab_size_unpadded` | `uint32` | `200058` | Must equal `tokenizer.ggml.tokens` length |
| `inkling2_loop.loop.start` | `uint32` | `6` | Inclusive start of looped physical core |
| `inkling2_loop.loop.end` | `uint32` | `18` | Exclusive end (`blk.6..blk.17` = 12 physical blocks) |
| `inkling2_loop.loop.count` | `uint32` | `3` | Passes over `[6, 18)` (`n_slot = 24 + (3-1)*12 = 48`) |
| `inkling2_loop.loop.gate_rank` | `uint32` | `64` | Rank of `loop_*_ctrl_{down,gain,forget}` |
| `inkling2_loop.loop.varying` | `bool` | `false` | Fixed 3 passes |
| `tokenizer.ggml.model` / `.pre` | `string` | `"gpt2"` / `"inkling2"` | `eos = eot = 200006`, `padding = 199999`, `add_bos = add_eos = false` |
| `general.sampling.*` | `float/int` | `temp=1.0, top_k=0, top_p=1.0, min_p=0.0` | Default sampling contract |

### 1.2 Loop Mapping & KV / Recurrent State Layout

- **Physical blocks (`0..23`) vs Logical cache slots (`0..47`):**
  - Visit `0..5`: physical `0..5`, KV/conv slot `0..5` (full attn at `5`).
  - Pass `0`, visits `6..17`: physical `6..17`, KV/conv slot `6..17` (full attn at `11, 17`).
  - Pass `1`, visits `18..29`: physical `6..17`, KV/conv slot `24..35` (full attn at `29, 35`).
  - Pass `2`, visits `30..41`: physical `6..17`, KV/conv slot `36..47` (full attn at `41, 47`).
  - Postlude, visits `42..47`: physical `18..23`, KV/conv slot `18..23` (full attn at `23`).
  - `layer_phys(il) = il < 24 ? il : 6 + (il - 24) % 12` (`inkling2-loop.cpp:3-5`).
- **KV layout (`48` logical slots):**
  - **40 SWA slots** (`n_swa = 1024` max cells per slot): physical `0..4, 6..10, 12..16, 18..22` plus passes 1 & 2 of `6..10, 12..16`.
  - **8 Full-attention slots** (unbounded up to `context_length`): physical `5, 11, 17, 23` plus passes 1 & 2 of `11, 17`.
  - Per cell per slot: `n_head_kv = 8`, `head_dim = 128` (`2 × 8 × 128 = 2048` elements for K+V).
    - FP16 KV cost: `40 × 1024 × 4096 B = 160 MiB` fixed SWA + `8 × 4096 B = 32 KiB/token` full (`1.00 GiB` at 32K, `4.00 GiB` at 128K).
    - `kv_q8` (INT8 with FP16 scale per 64 elements): `40 × 1024 × (2048 + 64) B = 82.5 MiB` fixed SWA + `16.5 KiB/token` full (`528 MiB` at 32K, `2.06 GiB` at 128K).
- **Shortconv recurrent state (`48` logical slots):**
  - Per slot: `n_conv - 1 = 3` frames × `n_sconv_channels` F32 values, where `n_sconv_channels = 2 * n_embd_k_gqa + 2 * n_embd = 2 * 1024 + 2 * 2304 = 6656`.
  - Channel offsets inside each slot's `(3, 6656)` ring: `[0, 1024)` = K, `[1024, 2048)` = V, `[2048, 4352)` = `attn_post_conv`, `[4352, 6656)` = `ffn_post_conv`.
  - Total per sequence: `48 × 3 × 6656 × 4 B = 3,833,856 B` (`3.66 MiB`).

### 1.3 Backbone Tensor Names, Shapes, and Dtypes (`744` tensors total)

GGUF shapes list `ne[0]` (contiguous / fastest axis) first.

#### Root Tensors (`5`)
| Tensor Name | GGUF Shape | `UD-Q4_K_XL` Dtype | Other UDs (`IQ1_S` / `Q2_K_XL` / `Q3_K_XL` / `Q8_K_XL`) |
| --- | --- | --- | --- |
| `token_embd.weight` | `[2304, 201024]` | `Q8_0` | `IQ4_XS` / `Q4_K` / `Q5_K` / `BF16` |
| `token_embd_norm.weight` | `[2304]` | `F32` | `F32` |
| `output.weight` | `[2304, 201024]` | `Q8_0` | `IQ4_XS` / `Q6_K` / `Q5_K` / `BF16` |
| `output_norm.weight` | `[2304]` | `F32` | `F32` |
| `output_res_query.weight` | `[2304]` | `F32` | `F32` |

#### Per-Physical-Block Tensors (`blk.{0..23}.*`)
- **Common attention + shortconv + MoE tensors on all 24 blocks (`21` or `23` tensors/block depending on `.scale`):**

| Tensor Name | GGUF Shape | `UD-Q4_K_XL` Dtype | Notes |
| --- | --- | --- | --- |
| `blk.%d.attn_q.weight` | `[2304, 3072]` | `Q8_0` | `n_head * head_dim = 24 * 128` |
| `blk.%d.attn_k.weight` | `[2304, 1024]` | `Q8_0` | `n_head_kv * head_dim = 8 * 128` |
| `blk.%d.attn_v.weight` | `[2304, 1024]` | `Q8_0` | `8 * 128` |
| `blk.%d.attn_output.weight` | `[3072, 2304]` | `Q8_0` | Output projection |
| `blk.%d.attn_gate.weight` | `[2304, 3072]` | `Q8_0` | `wqkv_gate` (sigmoid output gate) |
| `blk.%d.attn_q_clip.weight` | `[128, 24]` | `F32` | Per-head Q scale before `clip(..., 22.6274)` |
| `blk.%d.attn_sink_proj.weight` | `[2304, 24]` | `BF16` | Per-query sink logit (`BF16` in all 5 UDs) |
| `blk.%d.attn_rel.weight` | `[2304, 384]` | `Q8_0` | `n_rel * n_head = 16 * 24` |
| `blk.%d.attn_rel_bias.weight` | `[16, 1024]` | `F32` | `[n_rel, extent]` (`extent = 1024` for both SWA and full) |
| `blk.%d.attn_rel_clip.weight` | `[16, 24]` | `F32` | Per-head R scale before `clip(..., 8.0)` |
| `blk.%d.attn_k_conv.weight` | `[4, 1024]` | `F32` | Static shortconv taps for K |
| `blk.%d.attn_v_conv.weight` | `[4, 1024]` | `F32` | Static shortconv taps for V |
| `blk.%d.attn_post_conv.weight` | `[4, 2304]` | `F32` | Static shortconv taps after `wo` |
| `blk.%d.ffn_post_conv.weight` | `[4, 2304]` | `F32` | Static shortconv taps after MoE |
| `blk.%d.ffn_res_query.weight` | `[2304]` | `F32` | Depth-residual mix query for FFN |
| `blk.%d.ffn_norm.weight` | `[2304]` | `F32` | Pre-MoE RMSNorm |
| `blk.%d.ffn_gate_inp.weight` | `[2304, 128]` | `F32` | Router projection (`F32` in all 5 UDs) |
| `blk.%d.exp_probs_b.bias` | `[128]` | `F32` | Router selection bias |
| `blk.%d.ffn_gate_up_exps.weight` | `[2304, 2304, 128]` | `NVFP4` (`0..19`) / `Q8_0` (`20..23`) | Rows `0..1151` = gate, `1152..2303` = up |
| `blk.%d.ffn_down_exps.weight` | `[1152, 2304, 128]` | `NVFP4` (`0..19`) / `Q8_0` (`20..23`) | Down projection |
| `blk.%d.ffn_gate_up_exps.scale` | `[128]` | `F32` (on `NVFP4` layers only) | `amax / denominator` per expert |
| `blk.%d.ffn_down_exps.scale` | `[128]` | `F32` (on `NVFP4` layers only) | `amax / denominator` per expert |

- **Attention-type & depth-residual conditionals:**
  - **SWA blocks (`blk.{0..4, 6..10, 12..16, 18..22}`, 20 blocks):**
    - `blk.%d.attn_norm.weight` (`[2304]`, `F32`)
    - `blk.%d.attn_res_query.weight` (`[2304]`, `F32`, present on `i > 0` only, i.e., absent on `blk.0`)
  - **Full-attention blocks (`blk.{5, 11, 17, 23}`, 4 blocks):**
    - `blk.%d.attn_q_inp_norm.weight`, `blk.%d.attn_k_inp_norm.weight`, `blk.%d.attn_v_inp_norm.weight` (`[2304]`, `F32`)
    - `blk.%d.attn_k_conv_proj.weight`, `blk.%d.attn_v_conv_proj.weight` (`[2304, 32]`, `BF16` — `n_conv * n_head_kv = 4 * 8 = 32`)
    - `blk.%d.attn_res_query.weight` (`[2304, 3]`, `F32` — 3 separate queries for Q, K, V)
- **Loop-core tensors (`blk.{6..17}`, 12 blocks × 13 = `156` tensors, all `F32`):**
  - `blk.%d.loop_msg_query.weight` (`[2304, 4]`, `F32` — queries for `{Q, K, V, FFN}`)
  - `blk.%d.loop_{q,k,v,ffn}_ctrl_down.weight` (`[4608, 64]`, `F32` — `2 * n_embd -> gate_rank`)
  - `blk.%d.loop_{q,k,v,ffn}_ctrl_gain.weight` (`[64, 2304]`, `F32`)
  - `blk.%d.loop_{q,k,v,ffn}_ctrl_forget.weight` (`[64, 2304]`, `F32`)

**Total tensor count verification (`UD-Q4_K_XL`):** `5` root + `23` (`blk.0`) + `6×24` (non-loop SWA NVFP4) + `28` (`blk.5`) + `10×37` (loop SWA NVFP4) + `2×41` (loop Full NVFP4) + `3×22` (non-loop SWA Q8_0) + `26` (`blk.23`) = **`744` tensors**.

#### Dtype Summary Across All 5 Unsloth UDs (`744` tensors each)
| Quant | File Size | `ffn_gate_up_exps.weight` Types | `ffn_down_exps.weight` Types | Dense Attention (`q,k,v,o,gate,rel`) | `token_embd` / `output` |
| --- | ---: | --- | --- | --- | --- |
| `UD-IQ1_S` | `7.8 GB` | `IQ1_S` (6), `IQ2_XXS` (11), `IQ2_XS` (5), `IQ2_S` (2) | `Q2_0` (`T42`, 23), `NVFP4` (1) | `IQ3_XXS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` | `IQ4_XS` / `IQ4_XS` |
| `UD-Q2_K_XL` | `9.1 GB` | `IQ1_S` (6), `IQ2_XXS` (5), `IQ2_XS` (2), `IQ2_S` (11) | `Q2_0` (`T42`, 12), `NVFP4` (11), `MXFP4` (1) | `IQ3_XXS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` | `Q4_K` / `Q6_K` |
| `UD-Q3_K_XL` | `13.6 GB` | `NVFP4` (12), `IQ3_XXS` (5), `IQ3_S` (2), `IQ2_S` (3), `IQ2_XS` (1), `Q3_K` (1) | `NVFP4` (20), `IQ4_NL` (4) | `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` | `Q5_K` / `Q5_K` |
| `UD-Q4_K_XL` | `17.6 GB` | `NVFP4` (20), `Q8_0` (4) | `NVFP4` (20), `Q8_0` (4) | `Q8_0` | `Q8_0` / `Q8_0` |
| `UD-Q8_K_XL` | `22.9 GB` | `NVFP4` (20), `BF16` (4) | `NVFP4` (20), `BF16` (4) | `BF16` | `BF16` / `BF16` |

> **Geometry Note:** Every `ffn_down_exps` tensor across all 5 quants uses a block size dividing `n_ff = 1152`: `Q2_0` (`QK=64`, 18 blocks), `NVFP4` (`QK=64`, 18 blocks), `MXFP4` (`QK=32`, 36 blocks), `IQ4_NL` (`QK=32`, 36 blocks), `Q8_0` (`QK=32`, 36 blocks), `BF16` (`1`). `256`-element K/IQ quants only appear on `ffn_gate_up_exps` and dense projections where `n_in ∈ {2304, 3072}` is divisible by 256.

### 1.4 Vision Projector (`mmproj-F16.gguf`, `422` tensors)

- **Metadata:** `general.architecture = "clip"`, `clip.vision.projector_type = "inkling2v"`, `clip.has_vision_encoder = true`, `image_size = 640`, `patch_size = 20`, `embedding_length = 1024`, `feed_forward_length = 4096`, `block_count = 23`, `attention.head_count = 16`, `projection_dim = 2304`, `spatial_merge_size = 2`, `layer_norm_epsilon = 1e-5`, `image_mean = image_std = [0.5, 0.5, 0.5]`, axial 2D RoPE `theta = 10000.0`.
- **Tensors:**
  - Root (`8`): `v.class_embd` (`[1024] F32`), `v.class_position_embd.weight` (`[1024] F32`), `v.patch_embd.weight` (`[20, 20, 3, 1024] F16`), `v.position_embd.weight` (`[1024, 1024] F32`), `v.pre_ln.{weight,bias}` (`[1024] F32`), `mm.1.weight` (`[4096, 4096] F16`), `mm.2.weight` (`[4096, 2304] F16`).
  - Per vision block `v.blk.{0..22}` (`18` tensors × 23 = `414`): `ln{1,2}.{weight,bias}` (`[1024] F32`), `ls{1,2}.weight` (`[1024] F32`), `attn_{q,k,v,out}.weight` (`[1024, 1024] F16`) + `.bias` (`[1024] F32`), `ffn_up.weight` (`[1024, 4096] F16`) + `.bias` (`[4096] F32`), `ffn_down.weight` (`[4096, 1024] F16`) + `.bias` (`[1024] F32`).

### 1.5 DSpark Speculative Draft (`dspark-Inkling-2-Mini-Q8_0.gguf`, `58` tensors)

- **Metadata:** `general.architecture = "dflash"`, `dflash.block_count = 3`, `dflash.embedding_length = 2304`, `dflash.feed_forward_length = 9216`, `dflash.attention.head_count = 24`, `head_count_kv = 8`, `key_length = value_length = 128`, `rope.dimension_count = 128`, `rope.freq_base = 1e6`, `layer_norm_rms_epsilon = 1e-6`, `dflash.attention.sliding_window = 1025`, `sliding_window_pattern = [True, False, True]`, `dflash.block_size = 8`, `dflash.target_layers = [5, 23, 41, 48]` (visit indices: end of prelude, end of pass 0, end of pass 1, and final `output_norm`!), `sample_from_anchor = false`, `has_confidence_head = false`, `has_markov_context = true`, `final_logit_softcapping = 30.0`, `tokenizer.ggml.mask_token_id = 0`.
- **Tensors:**
  - Root (`10`): `token_embd_norm.weight` (`[2304] F32`), `output_norm.weight` (`[2304] F32`), `mask_embd.weight` (`[2304, 7] F32`), `markov_ctx_mix.weight` (`[4] F32`), `markov_ctx_norm.weight` (`[2304] F32`), `joint_proj.weight` (`[5120, 768] BF16`, `2*2304 + 2*256 -> 3*256`), `joint_proj.bias` (`[768] F32`), `markov_w1.weight` (`[256, 200058] BF16`), `markov_w2.weight` (`[256, 200058] BF16`), `markov_w2.bias` (`[200058] F32`).
  - Per block `blk.{0..2}` (`16` tensors × 3 = `48`): `attn_norm`, `ffn_norm`, `ctx_norm` (`[2304] F32`), `ctx_mix` (`[4] F32`), `attn_{q,k,v}_norm` / `attn_k_ctx_norm` (`[128] F32`), `attn_q`, `attn_output` (`[2304, 3072]` / `[3072, 2304] Q8_0`), `attn_{k,v}`, `attn_{k,v}_ctx` (`[2304, 1024] Q8_0`), `ffn_{gate,up,down}` (`[2304, 9216]` / `[9216, 2304] Q8_0`). Shares `token_embd` and `output` from the target model.

---

## 2. Per-Token Compute Graph

Let `n_embd = 2304`, `n_head = 24`, `n_head_kv = 8`, `d_head = 128`, `n_rel = 16`, `n_conv = 4`, `n_expert = 128`, `k = 8`, `n_ff = 1152`, `eps = 1e-6`.

### 2.1 Inputs & Prelude Setup
1. **Token / Image Embedding:**
   - For text tokens: `cur = rms_norm(token_embd[tok], token_embd_norm, 1e-6)`.
   - For multimodal image tokens: raw projected vision embeddings bypass `token_embd_norm`.
2. **Position Log-Scale (`tau`):**
   - For each token at position `pos`: `tau = 1.0 + 0.1 * log(max(1.0, (pos + 1.0) / 8192.0))`.
   - Multiplies `Qcur` and `Rcur` on **full-attention layers only** (`!is_swa`).

### 2.2 Depth-Wise Attention Residuals (`mix`) & Loop Schedule
- `blocks` stores `[blk.0 input, blk.6 input, blk.12 input, blk.18 input]` as `ip % 6 == 0` is encountered (`inkling2.cpp:398-403`).
  - On `ip % 6 == 0` (`blk.0, 6, 12, 18`), `blocks.push_back(inpSA)` and **the attention output `cur` is NOT added to `inpSA`** (`cur` becomes the new residual stream, while `inpSA` enters `blocks`).
  - On `ip % 6 != 0`, `cur = inpSA + cur`.
- `mix(blocks, cur, query)` (`[n_embd, n_queries, n_tokens]`):
  - Forms `states = [rms_norm_no_w(blocks[m-1]), ..., rms_norm_no_w(blocks[0]), rms_norm_no_w(cur)]` (normalized with `1e-6`, no learned gamma, cached per unique `blocks` prefix).
  - `scores = softmax((states^T @ query) / sqrt(2304))`, output = `sum_s scores[s] * states[s]`.
- **Loop Execution (`inkling2-loop.cpp:87-120`):**
  1. Visits `0..5`: run physical `0..5` (slot `0..5`). Save `prelude = cur` and `prelude_blocks = blocks`.
  2. Pass `pass = 0`: run physical `6..17` (slot `6..17`), no loop controller.
  3. Pass `pass = 1` (slots `24..35`) and `pass = 2` (slots `36..47`):
     - At start of pass: `bank = blocks[prelude_blocks.size() + 1 .. end]` + `bank_out = cur`; reset `cur = prelude`, `blocks = prelude_blocks`.
     - For `ip in 6..17`: `messages = mix(bank, bank_out, loop_msg_query[ip])` (`4` vectors: `{Q, K, V, FFN}`).
     - Each `ctrl in {Q, K, V, FFN}` applies `control(inp, msg, loop[ip], ctrl)`:
       - `gate_in = [rms_norm_no_w(inp); rms_norm_no_w(msg)]` (`[4608, n_tokens]`)
       - `g = ctrl_down[ctrl] @ gate_in` (`[64, n_tokens]`)
       - `gain = tanh(ctrl_gain[ctrl] @ g)`, `forget = tanh(ctrl_forget[ctrl] @ g)`
       - `out = (1 - forget) * inp + gain * msg`

### 2.3 Per-Layer Attention + Causal Short Convolution
1. **Attention Input Mix & Norm:**
   - `inputs[0..2]` (`Q, K, V` inputs): if `attn_res_query` exists (`ip > 0`), `mix(blocks, cur, attn_res_query)` (`1` vector copied to 3 on SWA; `3` distinct vectors on Full).
   - If `pass > 0`, apply `control(inputs[j], messages[j], loop, j)` for `j = 0, 1, 2`.
   - SWA: `rms_norm(inputs[j], attn_norm, 1e-6)` (computed once if `pass == 0`, 3 times if `pass > 0`).
   - Full: `rms_norm(inputs[0..2], attn_{q,k,v}_inp_norm, 1e-6)`.
2. **Projections & Convolutions (`convolve`):**
   - `Qcur = wq @ inputs[0]` (`[3072]`)
   - `Kcur = convolve(wk @ inputs[1], attn_k_conv, is_swa ? null : attn_k_conv_proj @ inputs[1], state, offset=0)` (`[1024]`)
   - `Vcur = convolve(wv @ inputs[2], attn_v_conv, is_swa ? null : attn_v_conv_proj @ inputs[2], state, offset=1024)` (`[1024]`)
   - `Rcur = attn_rel @ inputs[0]` (`[384] = [16, 24]`)
   - `convolve(cur, weight, dynamic, state, off)`:
     - Prepends `n_conv - 1 = 3` past frames from recurrent slot `state[off : off + C]` (for this sequence) to `cur`, stores new trailing 3 frames back into `state`.
     - Static causal conv: `out[c] = sum_{l=0..3} x[t - 3 + l, c] * weight[l, c]`.
     - Dynamic taps (Full layers K/V only): `dynamic` reshaped `[4, 8, n_tokens]`, `out += sum_{lag=0..3} tap[lag, h] * x[t - lag, h, :]`.
     - Residual & variance scale: `out = (cur + out) / sqrt((dynamic ? 2 : 1) * 4 + 1)` (`1/sqrt(5)` static, `1/3` dynamic).
3. **Clipping, Norms, & Relative-Position Attention:**
   - `Qcur = clip(reshape(Qcur, [128, 24]), attn_q_clip, 22.627417)` where `clip(x, s, t) = t * (x*s) / max(||x*s||_2, t)`.
   - `Kcur = clip(reshape(Kcur, [128, 8]), null, 22.627417)`.
   - `Vcur = rms_norm_no_w(reshape(Vcur, [128, 8]), 1e-6)`.
   - `Rcur = clip(reshape(Rcur, [16, 24]), attn_rel_clip, 8.0)`.
   - On Full layers: `Qcur *= tau`, `Rcur *= tau`.
   - `sinks = attn_sink_proj @ inputs[0]` (`[24]`).
   - `table = pad_right(attn_rel_bias, 1, 0.0f)^T @ Rcur - reshape(sinks, [1, 24, n_tokens])` (`[1025, 24, n_tokens]`; column `1024` holds `-sinks[h]` for out-of-extent distances `>= 1024`).
   - Attention score for query `t`, head `h`, cached key `j`:
     `logit = (Qcur[h] . Kcur_cache[j, h/3]) / sqrt(128) + table[min(pos_t - pos_j, 1024), h]` (plus causal / SWA `-inf` mask).
   - Softmax with a **zero sink** (`exp(logit) / (exp(0) + sum_j exp(logit_j))` — equivalent to adding an un-biased `0` sink logit after subtracting `sinks[h]` from every key logit!).
   - Output gate & post-conv: `cur = convolve(wo @ (attn_out * sigmoid(attn_gate @ inputs[0])), attn_post_conv, null, state, offset=2048)`.
4. **Block Residual Update:** `if (ip % 6 == 0) blocks.push_back(inpSA); else cur = inpSA + cur;` -> `ffn_inp = cur`.

### 2.4 MoE Routing, SITU Experts, & Post-Conv
1. **FFN Input Mix & Norm:** `cur = mix(blocks, ffn_inp, ffn_res_query)`; if `pass > 0`, `cur = control(cur, messages[3], loop, FFN)`; `cur = rms_norm(cur, ffn_norm, 1e-6)`.
2. **Router:**
   - `logits = ffn_gate_inp @ cur` (`F32`, `[128]`).
   - `probs = sigmoid(logits)`.
   - `sel_probs = probs + exp_probs_b`; `ids = top_k(sel_probs, 8)`.
   - `w = probs[ids]`; `w = (w / (sum(w) + 1e-20f)) * 8.0f`.
3. **Experts (SITU):**
   - For each routed expert `e` in `ids`:
     - `gate_up = (ffn_gate_up_exps[e] @ cur) * ffn_gate_up_exps_scale[e]` (scale = `1.0f` if non-NVFP4).
     - `gate = gate_up[0:1152]`, `up = gate_up[1152:2304]`.
     - `h = (4.0f * tanh(gate / 4.0f) * sigmoid(gate)) * (25.0f * tanh(up / 25.0f))` (**SITU**).
     - `out_e = (ffn_down_exps[e] @ h) * ffn_down_exps_scale[e]`.
   - Reduce: `moe_out = sum_{j=0..7} w[j] * out_{ids[j]}`.
4. **FFN Post-Conv & Residual:** `cur = ffn_inp + convolve(moe_out, ffn_post_conv, null, state, offset=4352)`.

### 2.5 Output Head & Sampling
- `cur = rms_norm(mix(blocks, cur, output_res_query), output_norm, 1e-6)`.
- `logits = output.weight @ cur` (`[201024]`).
- `logits = 30.0f * tanh(logits / 30.0f)`.
- Slice unpadded vocab: `logits = logits[0 : 200058]`.
- Sampler: `top_k = 0`, `top_p = 1.0`, `min_p = 0.0`, `temperature = 1.0`.

### 2.6 Vision (`inkling2v`) & DSpark Compute Flows
- **Vision:** Resize image to `640×640`, mean/std `0.5`, `conv2d` patch embed (`20×20`, `3 -> 1024`, `32×32 = 1024` patches) + bilinear-resized `position_embd`, prepend `class_embd + class_position_embd`, 23 ViT layers (`ln1` LayerNorm + MHA with 2D axial RoPE + `ls1` LayerScale; `ln2` LayerNorm + GELU_ERF MLP + `ls2`), drop CLS, `2×2` spatial merge (`1024 -> 256` tokens of `4096` dim), 2-layer MLP (`mm.1 -> GELU_ERF -> mm.2` -> `2304`), injected directly as raw embeddings (skipping `token_embd_norm`).
- **DSpark:** Target captures `t_layer_inp` at visits `{5, 23, 41, 48}` (4 × `2304` floats/token). Inject batch mixes those 4 taps per draft layer via `ctx_mix` (`[4]`), applies `ctx_norm`, projects `k_ctx`/`v_ctx` + `k_ctx_norm` + RoPE (`theta=1e6`, `d=128`) into draft KV (`blk.0,2` SWA=1025, `blk.1` Full). Draft batch feeds `[norm(tok_embd(anchor)), mask_embd[0..6]]` through 3 dense GQA+SwiGLU layers (non-causal), projects `output.weight`, and chains 7 autoregressive steps through the gated RNN Markov head (`joint_proj` + `markov_w1` + `markov_w2` + softcap `30.0`).

---

## 3. Reuse Map Against Strata's Existing Codebase

| Component | Strata Asset | Verdict | Required Changes / New Files |
| --- | --- | --- | --- |
| GGUF v3 parser & split reader | `include/strata/artifact/gguf_reader.hpp` | **Extend** | Add `block_geometry()` cases `19` (`IQ1_S`: 256/50), `39` (`MXFP4`: 32/17), `40` (`NVFP4`: 64/36), `41` (`Q1_0`: 128/18); generalize `check_architecture()` (`lines 588-611`) to return an `ArchKind` (`Qwen4Exp` vs `Inkling2Loop`) instead of hard-rejecting non-`qwen4exp`. |
| Model geometry & planner | `include/strata/core/layout.hpp`, `include/strata/plan/plan.hpp` | **Extend** | Parameterize `ModelGeometry` / `plan::Geometry` for `inkling2_loop` (`n_phys=24, n_slots=48, n_embd=2304, n_head=24, n_head_kv=8, head_dim=128, n_expert=128, k=8, n_ff=1152, n_swa=1024, n_conv=4, conv_ch=6656`); add variable `expert_blob` sizing + `NVFP4`/`.scale` bytes. |
| Dense weights & head/embed | `src/core/native_dense.cpp`, `src/core/native_head.hpp` | **Reuse + Extend** | `NativeEmbed` & `NativeHead` reuse `native_mmvq` (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) and `iq_embed_rows` (`IQ4_XS`, `BF16`). Add `token_embd_norm`, `output_res_query`, logit softcap `30.0`, vocab slice `200058`, and Inkling tensor suffixes (`attn_gate`, `attn_rel`, `attn_sink_proj`, `attn_*_conv_proj`, `loop_*`) to `NativeDense::eligible()`. |
| Dense GEMV (`Q*`/`IQ*`/`BF16`) | `include/strata/kernels/native_mmvq.hpp`, `iq_kernels.hpp`, `bf16_gemv.hpp` | **Reuse + Minor Gap** | `native_mmvq` handles `Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS`; `iq_mmvq` handles `IQ3_XXS` (used on `attn_q` in `UD-IQ1_S`); `bf16_gemv_fp32_mmvf_multi` handles `BF16` (`attn_sink_proj`, `attn_*_conv_proj`, `Q8_K_XL`). Add F32 GEMV (`n_tok=1..8`) for F32 loop controllers (`[4608,64]`, `[64,2304]`) and `ffn_gate_inp` (`[2304,128]`), or convert loop weights to BF16/F16 at load if exact/lossless. |
| Norm & elementwise ops | `include/strata/kernels/elementwise.hpp` | **Reuse + New** | Reuse `rms_norm_weighted` (no `1+w` fold — matches Inkling!). Add `l2_clip_scaled(x, scale, threshold)` (`clip()`), `depth_mix()` (`mix()`), `loop_control()` (`control()`), `tau_compute()`. |
| Causal short convolution | `include/strata/kernels/gdn.hpp` (`gdn_conv_step`), `src/prefill/kernels.cu` | **Adapt / New** | `gdn_conv_step` already implements `n_conv=4` ring update in `(3, C)` layout! Extend/add multi-token (`n_tok=1..8`) and prefill chunk forms, plus optional dynamic per-head tap accumulation (`attn_{k,v}_conv_proj`) and `1/sqrt((dyn?2:1)*4+1)` residual scale. |
| KV cache (`kv_q8` / FP16) | `include/strata/kernels/kv_q8.hpp`, `qsa.hpp` (`QsaAttnPools`) | **Reuse + Adapt** | Reuse `kv_q8` / FP16 `[page][kv_head][page_size][head_dim]` storage (no `kv_rot` needed!). Adapt SWA ring slot mapping (`pos % 1024`) for 40 SWA slots. |
| Attention kernel | `include/strata/kernels/qsa_decode_attn.hpp`, `qsa_prompt_attn.hpp` | **New** | `qsa_decode_attn` & `native_flash_attn` assume `head_dim=256`, no relative-position bias table, and no per-query sink logits. Write `inkling_attn_step` / `inkling_attn_batch` (`head_dim=128`, `n_head=24`, `n_head_kv=8`, `table[min(dist,1024), h]`, zero sink). |
| MoE router | `include/strata/kernels/native_router.hpp` | **New** | `native_router_top10` hardcodes 512 experts, top-10, softmax, no bias. Write `inkling_router_top8` (`128` experts, `sigmoid`, `+ exp_probs_b` for selection, unbiased L1 norm `eps=1e-20`, `* 8.0`). |
| MoE grouped experts | `src/kernels/cuda/iq_kernels.cu`, `src/helpers/hip_helper.cu` | **Extend** | Parameterize `n_embd=2304, n_ff=1152, k=8`; add `SITU` (`beta=4.0, lb=25.0`) activation alongside `SwiGLU`; add `NVFP4` (`40`) + per-expert `.scale`, `IQ1_S` (`19`), `Q3_K` (`11`), `MXFP4` (`39`), `BF16` (`30`) kernels; ensure `n_ff % 32 == 0` (no `% 256` assumption on `down`). |
| Expert source & cache | `src/core/expert_source.cpp`, `expert_cache.cpp`, `foreign_experts.cpp` | **Extend** | Remove compile-time `H=2560, FF=640, NE=512` (`expert.hpp`) in favor of runtime geometry; support `ffn_gate_up_exps` + `.scale` directly from GGUF without requiring `experts.bin`; key cache by physical layer `0..23`. |
| Session & Verifier | `include/strata/core/session.hpp`, `src/core/verify.cpp` | **Extend** | Decouple `n_phys=24` weights from `n_slot=48` state; run `0..5 -> (6..17)×3 -> 18..23` loop with `blocks` stack and `prelude` snapshot; wire `ForeignExperts` cleanly into non-CPU-miss decode. |
| Prefill | `src/prefill/prefill.cpp` | **New / Defer** | Current `Prefill` is hardcoded to `N=2560, HC=4, C=10240, K=10, NE=512` GDN+QSA. Needs an Inkling chunked prefill driver (can start with `session` micro-batching `n_tok=1..8` and add HIP-batched prefill later). |
| Vision & DSpark | `src/core/mtp.hpp`, `tools/` | **New (Phase 2+)** | Existing `MtpDrafter` is `qwen4exp` single-layer MoE MTP. DSpark needs 3-layer dense diffusion + RNN Markov head; `inkling2v` needs ViT + 2D RoPE + patch merger. |

---

## 4. Concrete Helper-ABI Plan (CUDA0 Dense + HIP0 Experts)

### 4.1 Target Placement on RTX 4060 (8 GB) + Radeon Pro V620 (32 GB)

| Tier | Device | Holds | `UD-Q4_K_XL` Footprint |
| --- | --- | --- | --- |
| Primary | `CUDA0` (RTX 4060, 8 GB) | Dense weights (`attn_*`, `conv`, `loop_*`, `norm`, `router`), `output.weight` (`Q8_0`), KV cache (`40` SWA + `8` full), shortconv state (`3.66 MiB`), `blocks` + scratch, optional hot CUDA0 expert cache | Dense + output: `~1.32 GiB`<br>`kv_q8` @ 32K: `~0.60 GiB`<br>Workspace/CUDA ctx: `~0.5 GiB`<br>Remaining for hot experts: `~4.8 GiB` (~1,050 NVFP4 experts) |
| Host RAM | System RAM | `token_embd.weight` (`469 MiB` via `NativeEmbed` mapped host), GGUF mmap (fallback only if helper doesn't fit 100%) | `~0.47 GiB` |
| Helper | `HIP0` (Radeon Pro V620, 32 GB) | **All remaining physical experts** (`24 × 128 = 3,072` physical experts; `blk.6..17` stored **once**, used on all 3 loop passes) | Total for all 3,072 experts: `14.71 GiB` (leaving `>16 GiB` free on V620 even with `0` experts on CUDA0!) |

### 4.2 `strata_helper_abi.h` Extensions (`STRATA_HELPER_ABI_VERSION 2` or Backward-Compatible v1 Tail)

To keep existing `qwen4exp` workers working while supporting Inkling 2 Mini, bump `STRATA_HELPER_ABI_VERSION` to `2` (or append a `struct_size`-gated v2 tail to `strata_helper_api` + extend `open_params`/`launch`):

1. **Activation & Geometry in `strata_helper_open_params`:**
   - Existing fields: `n_slots`, `slot_bytes`, `max_entries`, `max_tokens`, `n_embd` (`2304`), `n_ff` (`1152`), `native` (`1`).
   - Add:
     ```c
     int32_t act_op;          /* 0 = SwiGLU (Qwen), 1 = SITU (Inkling) */
     float   act_beta;        /* SITU gate softcap: 4.0f */
     float   act_linear_beta; /* SITU up softcap:   25.0f */
     const float* slot_gu_scale; /* nullable; n_slots F32 outer scales for gate_up (1.0f if none) */
     const float* slot_d_scale;  /* nullable; n_slots F32 outer scales for down (1.0f if none) */
     ```
   - Storing `slot_gu_scale[s]` and `slot_d_scale[s]` on the worker device at `open()` avoids changing `fill_slot()`'s raw GGUF blob format and avoids sending scale arrays on every `begin()` launch!
2. **Dynamic `k` and Arbitrary `n_embd`/`n_ff` in `ForeignExperts` & `RemoteExpertOpt`:**
   - Remove `k != 10` check in `src/core/foreign_experts.cpp:249` (parameterize `k_` at `open()`/`begin()`, `k = 8` for Inkling, `10` for Qwen).
   - Remove compile-time `H = 2560`, `K = 10` in `src/core/remote_expert_opt.cu:14-15` (pass `n_embd`, `k` into `RemoteExpertOpt::init(n_embd, k, max_tok)` and `reduce_experts` kernel).
   - Lift `ForeignExperts::begin()` / `hip_helper.cu`'s `MAXT = 8` cap when called from prefill (`max_tokens` passed in `open_params`, e.g., `512` for batched prefill chunks, `8` for decode/verify).

### 4.3 Blob Layout, Quantization, & Dequantization Responsibilities

- **Host -> HIP0 Blob Layout (`fill_slot` at startup):**
  - Inkling GGUFs store `blk.<l>.ffn_gate_up_exps.weight` (`[n_embd, 2 * n_ff, n_expert]`) with rows `0..n_ff-1` = gate and `n_ff..2*n_ff-1` = up (`conversion/inkling2.py:85,319`), followed by `blk.<l>.ffn_down_exps.weight` (`[n_ff, n_embd, n_expert]`).
  - Therefore, expert `(l, e)`'s concatenated raw slice `[gate_up_slice(e) | down_slice(e)]` matches Strata's `[gate | up | down]` `NativeExpertLayout` **byte-for-byte with zero repacking**!
  - `gu_scale = blk.<l>.ffn_gate_up_exps.scale[e]` (or `1.0f` if absent) and `d_scale = blk.<l>.ffn_down_exps.scale[e]` are uploaded once at `open()`.
- **Per-Layer Execution Split (`CUDA0` <-> `HIP0`):**
  1. `CUDA0` runs attention + shortconv + FFN mix/control/norm + `ink_router_top8` -> writes normed F32 `x` (`[n_tok, 2304]`), `ids` (`[n_tok, 8]`), and `weights` (`[n_tok, 8]`) to mapped pinned host memory and rings doorbell (`doorbell_publish`).
  2. Host wakes `ForeignExperts::begin_reduced()` with `gu_type`, `d_type`, `x`, and slot grouping; `HIP0` (`hip_helper.cu`) copies `x` (`9.0 KiB` for `n_tok=1`, `72 KiB` for `n_tok=8`) and group metadata over PCIe.
  3. **`HIP0` quantizes activations and runs grouped experts:**
     - `quantize_q8_1_rows(d_x, n_tok, 2304, d_q8)` produces `Q8_1` (`36 B / 32 elems`).
     - Gate/Up GEMV (`gu_type` ∈ `{NVFP4, Q8_0, IQ1_S, IQ2_*, IQ3_*, Q3_K, BF16}`):
       - For `NVFP4`: implement `vec_dot_nvfp4_q8_1` (ported from `llama.cpp` `ggml/src/ggml-cuda/vecdotq.cuh:334-362`, using `kvalues_mxfp4`, `__builtin_amdgcn_perm` on HIP, `dp4a`, and UE4M3->FP32 scale), then multiply row output by `d_slot_gu_scale[slot]`.
       - For `BF16` (`UD-Q8_K_XL` layers `20..23`): either `BF16 × F32` dot directly from `d_x` or `Q8_1` dequant fallback.
     - Activation + Intermediate Quantization:
       - Apply **SITU** (`4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25)`) instead of SwiGLU, then quantize `h` (`[1152]`) to `Q8_1` (`1152 / 32 = 36` blocks).
     - Down GEMV (`d_type` ∈ `{NVFP4, MXFP4, Q2_0, IQ4_NL, Q8_0, BF16}`) -> multiply by `d_slot_d_scale[slot]`.
     - `reduce_experts_kernel` reduces the `HIP0`-owned experts per token using `weights` -> returns **one F32 vector `[n_tok, 2304]`** over PCIe (`9 KiB` at `n_tok=1`!).
  4. `CUDA0` finishes any primary-cached hits (if `CUDA0` caches hot experts) + `RemoteExpertOpt::copy_rows` / `moe_combine` + `ffn_post_conv` + residual add.

### 4.4 How `foreign_helper` / `--helper-worker` and BACKLOG #7 Fit In

- **Why BACKLOG.md #7 exists:** `src/program/generate.cpp:2597-2600` rejects `o.resident_cpu_experts && remote_caches` outright (`--resident-cpu-experts does not support remote expert caches`), even though `FileExpertSource::pin_cache_complement()` (`src/core/expert_source.cpp:2526`) already accepts `additional_gpu_pairs` and `generate.cpp:7214-7218` already populates `stage_pairs` for CUDA `--layer-split`.
- **Two-mode resolution:**
  1. **100% GPU-resident mode (the common Inkling case on 4060 + V620):** When `primary_slots + helper_slots == n_phys * n_expert` (`3,072`), **zero experts live on the CPU**! No CPU expert arena (`--no-pool` or 0-byte complement) is needed at decode time; `CUDA0` + `HIP0` hold every expert. Note: `Verifier::ar_on()` (`src/core/verify.cpp:1399,2731`) must **not** bypass the host loop when `ForeignExperts` owns experts—either keep the doorbell service active for `ForeignExperts` (only skipping CPU pool work when 100% of misses are owned by `ForeignExperts`), or add a lightweight `ForeignExperts` dispatch hook that runs without `ExpertPool` threads.
  2. **Coexistence fix (BACKLOG #7, needed when a helper GPU holds `< 100%` of experts or on Qwen 34 GB):**
     - In `generate.cpp:2597`: allow `o.resident_cpu_experts && foreign_helper` (while keeping any unsupported multi-device cases guarded as needed).
     - In `generate.cpp:7214-7218`: append `(layer, expert)` pairs where `foreign->holds(l, e)` is true into `stage_pairs` (`additional_gpu_pairs`), and preserve CUDA0's `lend_from` / `stage_lend_regions` so `pin_cache_complement()` pins **only** the remaining unheld experts into RAM.
     - In `setup.py`: when `--helper-worker` is configured (or Inkling's total experts fit on V620), omit `--resident-experts` if 100% covered or pair `--resident-experts` safely once #7 is fixed.

---

## 5. Ordered Implementation Plan & Synthetic-Test Strategy

Every step below is independently buildable and testable **without downloading the 8–23 GB weights**.

### Synthetic-Test Strategy (Zero Large Downloads)
Extend `tools/iq_fixture.py` and `tests/core/gguf_fixture.hpp` to generate:
1. **Micro-quant fixtures (`tools/iq_fixture.py`):** Synthetic `NVFP4`, `MXFP4`, `IQ1_S`, `Q3_K`, `Q2_0`, `Q8_0` blocks validated against `llama.cpp` `e18d1b215`'s `gguf-py` / reference C dequantizer.
2. **Tiny `inkling2_loop` GGUF fixture (`n_embd=256`, `n_head=4`, `n_head_kv=2`, `head_dim=64`, `n_ff=128`, `n_expert=8`, `k=2`, `n_phys=6`, `core_start=2`, `core_end=4`, `loop.count=3`, `gate_rank=16`, `attn_res.block_size=2`, `n_swa=16`, `n_relative=8`, `n_relative_extent=16`, `n_conv=4`, `vocab=512`):**
   - Total size **< 5 MB**!
   - Crucially, **can be loaded and executed verbatim by upstream `llama.cpp` (`e18d1b215` `llama-cli`/`llama-perplexity` or `llama-simple`)** as a golden ground-truth oracle to dump per-layer activations and final logits!
   - Also exercises `NVFP4` + `.scale` + `Q8_0` mixed layers, looped blocks, SWA + full-attn layers, and `dspark` / `mmproj` headers.

### Implementation Steps

| Step | Scope | Key Files | Independent Test / Gate |
| --- | --- | --- | --- |
| **S0** | **GGUF Reader & Arch Guard + `NVFP4`/`IQ1_S`/`MXFP4` geometry** | `include/strata/artifact/gguf_reader.hpp` | Unit test parsing synthetic `inkling2_loop` GGUF + checking `tensor_payload_bytes()` for `NVFP4`, `MXFP4`, `IQ1_S`, `Q2_0`. |
| **S1** | **HIP/CUDA `NVFP4`, `SITU`, `IQ1_S`, `Q3_K`, `MXFP4`, `BF16` Expert Kernels + ABI v2** | `include/strata/helper/strata_helper_abi.h`, `src/helpers/hip_helper.cu`, `src/kernels/cuda/iq_kernels.cu`, `src/core/foreign_experts.cpp`, `src/core/remote_expert_opt.cu` | Extend `tests/core/helper_abi_test.cpp` and `tests/helper/hip_worker_parity.cpp` with `NVFP4`+`.scale` and `SITU` (`n_embd=2304, n_ff=1152, k=8`); check HIP0 vs CUDA-worker vs FP32 oracle parity. |
| **S2** | **BACKLOG #7 Fix (`foreign_helper` + `--resident-cpu-experts`)** | `src/program/generate.cpp`, `src/core/expert_source.cpp`, `setup.py` | Unit/smoke test verifying `make_cache_complement_plan` subtracts `ForeignExperts` pairs and `generate` accepts `--resident-experts --helper-worker`. |
| **S3** | **Inkling Dense/Loop/Conv/Clip/Mix/Router CUDA Kernels** | New `src/kernels/cuda/inkling_ops.cu` + `include/strata/kernels/inkling_ops.hpp`, `gdn.hpp` | Parity tests (`inkling_ops_parity`) comparing `clip`, `mix`, `control`, `convolve` (static+dynamic), `inkling_router_top8`, `SITU`, logit softcap against NumPy/PyTorch reference. |
| **S4** | **Inkling Attention + Relative-Position Bias + Zero-Sink Kernel (`head_dim=128`)** | New `src/kernels/cuda/inkling_attn.cu`, `kv_q8.hpp` | Parity test (`inkling_attn_parity`) across SWA (`pos > 1024`) and Full (`tau` scaling + `extent=1024` sink fallback) vs PyTorch/ggml reference. |
| **S5** | **Inkling Model Loader, Planner & Single-GPU Session Loop** | `include/strata/core/layout.hpp`, `plan.hpp`, `native_dense.cpp`, `native_head.hpp`, new `src/core/inkling_session.cpp` | Run tiny 5 MB `inkling2_loop` GGUF on `CUDA0` alone; verify per-visit hidden states and output logits match `llama.cpp` `e18d1b215` within FP16/Q8_1 tolerance (`<1e-2` logit max-diff). |
| **S6** | **Dual-GPU CUDA0 + HIP0 Wiring (Decode & Verify)** | `src/core/verify.cpp`, `src/core/session.cpp`, `src/program/generate.cpp` | Run tiny `inkling2_loop` GGUF with `CUDA0` dense + `HIP0` all-experts; verify bitwise/near-identical logits vs S5 single-GPU run. |
| **S7** | **Batched Prefill for Inkling** | `src/prefill/inkling_prefill.cpp` (or micro-batched `n_tok=32..128` via `ForeignExperts::begin_reduced`) | Prompt-eval parity test (`512+` token prompt crossing `n_swa=1024` and `log_scale_floor=8192` boundaries) against `llama.cpp` `e18d1b215`. |
| **S8** | **DSpark Drafter & `inkling2v` Vision Projector (Optional Phase 2)** | `src/core/dspark.cpp`, `src/vision/inkling2v.cpp` | Synthetic 3-layer DSpark + 2-layer ViT fixture parity vs `llama.cpp` `e18d1b215`. |

### Implementation status (2026-11-30)

- S0–S6 are implemented in the native engine; the `--serve` and HTTP layers, sampling, chat-boundary
  stripping and the low-bit expert kernels are also in place. S8 (DSpark, vision) is not implemented.
- **S7 (batched prefill)** is implemented for chunks of up to 8 tokens in `src/prefill/inkling_prefill.cpp`
  and `src/prefill/inkling_experts.cu`, exposed as `--prefill N`. On `UD-Q4_K_XL` with the V620 helper the
  21-token prompt went from 5.65 to 16.38 tok/s with identical greedy IDs; see `docs/INKLING2.md`. The
  512+ token `llama.cpp` gate listed above has not been run.
- The hot-cache mitigation in 6.1(1) is implemented as the opt-in `--expert-cache` CUDA0 primary cache.
  It held 727 slots / 3.03 GiB and covered 75% of routed evals but did **not** improve decode
  (10.13 vs 11.52 tok/s); the ~1,050-expert / 4.8 GiB estimate did not fit beside the live 8082 service.

---

## 6. Explicit Feasibility Risks & Smallest Useful First Vertical Slice

### 6.1 Feasibility Risks

1. **48-Visit Serial Loop & PCIe Roundtrip Overhead (`CUDA0` <-> `HIP0`):**
   - Unlike Qwen (48 layers, 1 visit each), Inkling runs 48 MoE calls per token (blocks 6–17 run 3×). On `CUDA0` + `HIP0`, each layer without CPU misses still incurs a host-coordinated PCIe roundtrip (`x` H2D -> HIP0 kernel -> `sum` D2H -> CUDA0 read), i.e., **48 PCIe roundtrips per token** (~20–40 µs/roundtrip = ~1.0–2.0 ms/token overhead alone).
   - *Mitigation:* Cache the hottest `blk.6..17` experts (hit 3× per token!) in `CUDA0`'s free `~4.8 GiB` VRAM (~1,050 NVFP4 experts = ~34% of physical experts, potentially >60–75% of routed hits in the loop core!), and keep `begin_reduced` active so `HIP0` returns `[n_tok, 2304]` (`9 KiB`) instead of `8 × [n_tok, 2304]` (`72 KiB`).
   - *Causal floor:* the 48 visits of one token are chained - `shortconv` consumes `d_moe_out_` to produce the next visit's activation - so double-buffered helper streams cannot overlap them. The engine now stages the MoE activation beside the router payload under one `cudaStreamSynchronize` instead of a second D2H + sync inside `eval_moe()`, and skips that D2H entirely when no CPU expert needs it. Independent verify-window token groups use `STRATA_HELPER_CAP_PIPELINE` slots (see `docs/SECOND_GPU.md`); the host combine at `inkling_session.cpp:1046` remains a scalar loop for a later lane.
2. **No `experts.bin` / GGUF-Direct Expert Loading for `ffn_gate_up_exps` + `.scale`:**
   - Strata's `FileExpertSource` / `iq_pack.py` expects `native_experts.txt` + 3 separate tensors (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`). Inkling GGUFs store merged `ffn_gate_up_exps` + companion `.scale` tensors. Teaching `ExpertSource` to open `inkling2_loop` GGUFs directly (via `GgufModel`) avoids a 17 GB repack step, but requires handling merged `gate_up` offsets and `.scale` parsing cleanly.
3. **`NVFP4` & `BF16` Support in `hip_helper.cu` on `gfx1030` (V620):**
   - `gfx1030` (RDNA2) has native FP16/BF16 instructions and `__builtin_amdgcn_perm` / `dp4a` (`s_dot4_i32_i8` / `v_dot4_i32_i8`), so `vec_dot_nvfp4_q8_1` works efficiently, **but** `gfx1030` has no hardware FP4 tensor cores. Also, `UD-IQ1_S` / `UD-Q2_K_XL` mix `IQ1_S` / `MXFP4` / `Q2_0`, and `UD-Q8_K_XL` uses `BF16` experts—each format missing from `iq_kernels.cu` needs a tested kernel before that quant tier works.
4. **Long-Context Relative-Position Attention (`1M` trained context):**
   - `llama.cpp` computes a dense `kq_mask` + `self_rel_pos` of size `[n_kv, n_tokens]` per attention call when flash-attn indexed bias isn't supported. For Strata's custom CUDA attention kernel (`inkling_attn`), computing distance `pos_q - pos_k` on the fly inside the attention kernel (and reading `bias_table[min(dist, 1024), h]`) eliminates the `[n_kv, n_tokens]` host-uploaded `self_rel_pos` tensor completely and works with `kv_q8` / `kv_q4` paged KV!
5. **`Prefill` Without `ForeignExperts`:**
   - Today `src/prefill/prefill.cpp` only reads `ExpertSource` (RAM/disk) on `CUDA0` and does not invoke `ForeignExperts::begin/finish`. Without adding batched `HIP0` prefill (S7), long prompt prefill on a 4060 would stream `15.8 GB` from host RAM/NVMe over PCIe on `CUDA0` instead of computing experts in `HIP0`'s 32 GB VRAM.
6. **Non-`256` `n_ff = 1152` Traps:**
   - Any existing helper/buffer/dequantizer assuming `n_ff % 256 == 0` (such as flat `iq_dequant_f16` or `256`-wide reductions) will assert or mis-index on `n_ff = 1152`. Every Inkling path must enforce `n_ff % 32 == 0` (`36 × 32`) or `n_ff % 64 == 0` (`18 × 64`).

### 6.2 Smallest Useful First Vertical Slice

**Target:** Text-only `Inkling-2-Mini-UD-Q4_K_XL.gguf` (single file, only **two** expert formats: `NVFP4` on `blk.0..19` and `Q8_0` on `blk.20..23`, plus `Q8_0` dense/embed/output and `BF16`/`F32` small tensors—zero `IQ*` or `MXFP4` needed!) running on **RTX 4060 (dense + attention + loop + KV + head) + V620 (`HIP0`, all 3,072 experts)**:
- **Includes:** Steps **S0 + S1 (`NVFP4` & `Q8_0` + `SITU` only) + S3 + S4 + S5 + S6** + minimal `n_tok <= 8` loop prefill.
- **Excludes initially:** `UD-IQ1_S`/`Q2_K_XL`/`Q3_K_XL` (`IQ1_S`, `IQ2_*`, `IQ3_*`, `Q3_K`, `MXFP4` expert kernels), chunked GEMM prefill (S7), `mmproj-F16.gguf` vision, and `dspark` speculative decoding (S8).
- **Why this slice is smallest & highest-value:** `Q4_K_XL` (`17.6 GB`) is Unsloth's recommended quant, fits 100% of its `15.80 GB` experts on the V620 with `>16 GiB` headroom, only needs **2** expert dtypes (`NVFP4` + `Q8_0`) and **1** dense quant dtype (`Q8_0`), and unlocks full dual-GPU CUDA+HIP end-to-end text inference verified against `llama.cpp` `e18d1b215`.
