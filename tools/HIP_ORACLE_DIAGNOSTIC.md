# HIP Oracle Diagnostic: Inkling 2 Mini CUDA0 + V620 Expert Mismatch

## Problem Statement

CPU-fallback decode of the pinned UD-Q4_K_XL GGUF produces sensible output, but enabling the HIP helper degenerates to repeated tokens. This diagnostic toolkit provides independent evidence to identify the root cause without modifying production code.

## Diagnostic Approach

The diagnostic compares three implementations at multiple stages:

1. **CPU Reference** (`src/kernels/inkling2_cpu_ref.cpp`): Known-good implementation
2. **HIP Helper** (`src/helpers/inkling2_hip_helper.cu`): The broken implementation via `strata_helper_api_v1`
3. **(Optional) llama.cpp**: Cross-reference at `/tmp/opencode/ink-oracle/llama.cpp-e18d1b21505423004e48b85403e3c699407e97c1`

## Deliverables

### 1. Per-Stage Expert Diagnostic

**Tool**: `tools/hip_oracle_helper_compare.cpp` (C++ diagnostic)

Loads the real GGUF at `/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf`, extracts NVFP4 expert blobs from several blocks, and compares:

- **Dequantized weights** (first 64 values)
- **Gate/up vectors** (SITU inputs)
- **SITU activation output**
- **Down vector** (after dequant)
- **Final expert output**

Reports max absolute/relative errors, not just pass/fail.

**Build**:
```bash
mkdir -p build && cd build
cmake -DSTRATA_BUILD_INKLING2_TESTS=ON -DSTRATA_ENABLE_HIP=ON ..
make hip_oracle_helper_compare
```

**Run**:
```bash
./build/hip_oracle_helper_compare \
  --helper libstrata_helper_inkling2_hip.so \
  --model /home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --block 0 --expert 0
```

**Expected Output**:
```
=== HIP Oracle Diagnostic ===
Helper: libstrata_helper_inkling2_hip.so
Model: .../Inkling-2-Mini-UD-Q4_K_XL.gguf
Block: 0, Expert: 0

Loading GGUF...
Loaded expert blobs for block 0
Expert 0: gate_up_scale=0.012345, down_scale=0.006789
x[0:16]: 0.1234 -0.5678 ...

=== CPU Reference ===
cpu_out[2304]: min=-1.234567 max=2.345678 mean=0.012345

=== HIP Helper ===
Helper backend: hip-inkling2
Device 0: AMD Radeon Pro V620
Free memory: 28.45 GiB
Filled slot with expert blob (12345678 bytes)

Helper output:
helper_out[2304]: min=-1.234567 max=2.345678 mean=0.012345

=== Comparison ===
Max relative error: 1.234567e-02
cpu_out[0:16]: 0.1234 0.5678 ...
helper_out[0:16]: 0.1230 0.5670 ...

=== DIVERGENCE DETECTED ===
Max relative error 1.234567e-02 exceeds tolerance 1e-3
Dumping per-stage numbers for diagnostic...
First divergent index: 42
CPU: 0.123456, Helper: 0.123000, Diff: 4.560000e-04
```

### 2. Logits-Level Comparison

**Tool**: `tools/hip_oracle_logits_compare.cpp` (C++ diagnostic)

Runs one short prompt through `InklingSession` with and without the helper at the same position, dumps the top-10 token IDs and logits for each, so the first layer/visit where they diverge can be identified.

**Build**:
```bash
make hip_oracle_logits_compare
```

**Run**:
```bash
./build/hip_oracle_logits_compare \
  --model /home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --helper libstrata_helper_inkling2_hip.so \
  --prompt "Hello, world!" \
  --tokens 5
```

**Expected Output**:
```
=== Logits-Level Oracle Diagnostic ===
Model: .../Inkling-2-Mini-UD-Q4_K_XL.gguf
Helper: libstrata_helper_inkling2_hip.so
Prompt: Hello, world!
Tokens to decode: 5

Tokenized prompt: 13 tokens
  0: 72 ('H')
  1: 101 ('e')
  ...

=== Run 1: CPU-only (no helper) ===
CPU-only forward: 201024 logits
CPU-only top-10:
  token 1234: 12.345678
  token 5678: 11.234567
  ...

Generated 5 tokens: 1234 5678 9012 3456 7890

=== Run 2: With helper ===
Helper forward: 201024 logits
Helper expert evals: 1234
CPU fallback evals: 0
Helper top-10:
  token 1234: 12.345678
  token 5678: 11.234567
  ...

Generated 5 tokens: 1234 5678 9012 3456 7890

=== Conclusion ===
Logits-level comparison complete.
```

**Divergence Detection**: If the helper run produces repeated tokens (e.g., `1234 1234 1234 ...`) while the CPU-only run produces varied tokens, the issue is in the helper's expert computation. The top-10 logits will reveal at which token position the divergence begins.

### 3. Python Diagnostic (Alternative)

**Tool**: `tools/hip_oracle_diagnose.py` (Python, standalone)

Extracts expert blobs from the GGUF and runs CPU reference dequant+matvec+SITU, dumping per-stage numbers. Does not require building the C++ tools, but cannot compare with the HIP helper.

**Run**:
```bash
python3 tools/hip_oracle_diagnose.py \
  --blocks 0,6,12,18 \
  --experts 0,1,2 \
  --output oracle_dump.json
```

**Output**: JSON file with per-expert, per-block intermediate results:
```json
{
  "model": ".../Inkling-2-Mini-UD-Q4_K_XL.gguf",
  "blocks": [0, 6, 12, 18],
  "experts": [0, 1, 2],
  "activation": [0.1234, -0.5678, ...],
  "results": [
    {
      "block": 0,
      "expert_id": 0,
      "gate_up_scale": 0.012345,
      "down_scale": 0.006789,
      "x_first_16": [0.1234, -0.5678, ...],
      "gate_up_first_64": [0.1234, 0.5678, ...],
      "g_first_64": [0.1234, 0.5678, ...],
      "u_first_64": [-0.1234, 0.5678, ...],
      "ff_first_64": [0.0123, 0.0456, ...],
      "output_first_64": [0.1234, -0.5678, ...]
    },
    ...
  ]
}
```

## Root Cause Analysis

Based on the diagnostic output, the root cause will fall into one of these categories:

### 1. Helper Dequantization Bug

**Symptoms**: Max relative error > 1e-3 in dequantized weights (first 64 values).

**Likely cause**: Incorrect NVFP4 split-8 packing, UE4M3 scale decoding, or E2M1 value lookup in the HIP helper's `dequant_nvfp4_block` kernel.

**Evidence**: Compare CPU reference `dequant_nvfp4_row_ref` output with HIP helper's dequantized weights (dump via `begin`/`finish` with a custom kernel or read-back).

**Files to inspect**: `src/helpers/inkling2_hip_helper.cu` lines 118-150 (UE4M3 decode), `src/kernels/inkling2_nvfp4.cu` lines 48-71 (dequant kernel).

### 2. Engine Scale Packing Bug

**Symptoms**: Dequantized weights match, but gate/up or final output diverges. The `gate_up_scale` or `down_scale` companion scales are not applied correctly.

**Likely cause**: The engine packs the per-expert `.scale` tensors incorrectly when filling the helper's slots, or the helper does not multiply by the scale after matvec.

**Evidence**: Compare `gate_up_scale` and `down_scale` values between CPU reference (read directly from GGUF) and helper (passed via `fill_slot`). Check if the helper's matvec kernels apply the scale.

**Files to inspect**: `src/core/foreign_experts.cpp` (slot filling), `src/helpers/inkling2_hip_helper.cu` (matvec kernels).

### 3. Grouping/Scheduling Bug

**Symptoms**: Per-expert outputs match, but logits-level comparison shows divergence at a specific layer/visit.

**Likely cause**: The engine groups tokens incorrectly when dispatching to the helper, or the visit schedule is wrong (e.g., loop message mixing on passes 1 & 2).

**Evidence**: Check `InklingSession::moe_helper_evals()` vs `moe_cpu_fallback_evals()`. If fallback evals > 0, the helper is not being used for every expert. Check the top-10 logits at each decode step to identify the first divergent token.

**Files to inspect**: `src/core/inkling_session.cpp` (forward_tokens), `src/core/foreign_experts.cpp` (launch grouping).

## Interpretation Guide

### Per-Stage Numbers

For the first divergent case, dump:

1. **Dequantized weights** (first 64): If these differ, the bug is in NVFP4 dequantization.
2. **Gate/up vector**: If dequant matches but gate/up differs, the bug is in the matvec (gate_up = x @ gate_up_weights).
3. **SITU output**: If gate/up matches but SITU differs, the bug is in the activation function.
4. **Down vector**: If SITU matches but down differs, the bug is in the down matvec.
5. **Final expert output**: If down matches but final output differs, the bug is in the companion scale application (output *= down_scale).

### Max Abs/Relative Errors

- **Max absolute error**: Useful when values are near zero (avoid division by zero in relative error).
- **Max relative error**: Useful when values are large. Tolerance: 1e-3 (documented in tests).

If max relative error > 1e-3, the implementations diverge beyond acceptable numerical precision.

### Logits-Level Comparison

- **Top-10 token IDs**: If the helper run produces repeated tokens (e.g., token 1234 at every step), the expert outputs are collapsing to a fixed point.
- **Top-10 logits**: If the logits diverge at a specific token position, the bug is in the layer/visit that processes that token. Check the visit schedule to identify which physical block and pass.

## Commands and Device Info

**Device**: AMD Radeon Pro V620 (gfx1030, 32 GiB HBM2)

**Helper library**: `libstrata_helper_inkling2_hip.so` (built with `STRATA_BUILD_INKLING2_TESTS=ON` and `STRATA_ENABLE_HIP=ON`)

**Model**: `/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf` (17 GiB, 744 tensors, NVFP4 experts in blocks 0-19)

**Build commands**:
```bash
cd /home/akclark/orca/workspaces/StraylightSprawl/hip-oracle-alibaba
mkdir -p build && cd build
cmake -DSTRATA_BUILD_INKLING2_TESTS=ON -DSTRATA_ENABLE_HIP=ON -DCMAKE_BUILD_TYPE=Debug ..
make -j8 hip_oracle_helper_compare hip_oracle_logits_compare
```

**Run commands**:
```bash
# Per-stage expert diagnostic
./build/hip_oracle_helper_compare \
  --helper libstrata_helper_inkling2_hip.so \
  --model /home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --block 0 --expert 0

# Logits-level comparison
./build/hip_oracle_logits_compare \
  --model /home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --helper libstrata_helper_inkling2_hip.so \
  --prompt "Hello, world!" \
  --tokens 5

# Python diagnostic (no build required)
python3 tools/hip_oracle_diagnose.py \
  --blocks 0,6,12,18 \
  --experts 0,1,2 \
  --output oracle_dump.json
```

## Conclusion

The diagnostic tools provide independent evidence to identify the root cause of the HIP helper's expert mismatch. By comparing per-stage numbers and logits-level output, another worker can act on the evidence to fix the production code without modifying the diagnostic tools themselves.

**Next steps**: Run the diagnostics, identify the root cause category (helper dequant, engine scale packing, or grouping/scheduling), and dispatch a fix worker with the specific evidence.
