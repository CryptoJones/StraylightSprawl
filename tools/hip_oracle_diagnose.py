#!/usr/bin/env python3
"""
HIP Oracle Diagnostic: Extract expert blobs from real GGUF and dump per-stage numbers.

This tool extracts NVFP4 expert blobs from several blocks of the Inkling 2 Mini model,
runs CPU reference dequant+matvec+SITU, and dumps intermediate results for comparison
with the HIP helper output.

Usage:
    python3 tools/hip_oracle_diagnose.py [--blocks 0,6,12,18] [--experts 0,1,2] [--output oracle_dump.json]
"""

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np

# GGUF constants
GGUF_MAGIC = 0x46554747  # 'GGUF'
GGUF_VERSION_3 = 3

# Tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_NVFP4 = 40

# Inkling 2 Mini dimensions
N_EMBD = 2304
N_FF_EXP = 1152
N_EXPERT = 128
N_EXPERT_USED = 8
K_NVFP4_BLOCK_SIZE = 64
K_NVFP4_SUBBLOCK_SIZE = 16

# E2M1 value table
E2M1_VALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)

# SITU activation parameters
ACT_BETA = 4.0
ACT_LINEAR_BETA = 25.0


def ue4m3_to_float(v: int) -> float:
    """Decode UE4M3 scale byte to float (with 0.5x factor per llama.cpp convention)."""
    sign = (v >> 7) & 1
    exp = (v >> 3) & 0xF
    mant = v & 0x7

    if exp == 0:
        # Subnormal
        val = (1.0 / 128.0) * (mant / 8.0)
    else:
        # Normal
        val = (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)

    return (-val if sign else val) * 0.5


def dequant_nvfp4_row(blob: bytes, n_elements: int) -> np.ndarray:
    """Dequantize one NVFP4 row to FP32 (CPU reference)."""
    n_blocks = n_elements // K_NVFP4_BLOCK_SIZE
    result = np.zeros(n_elements, dtype=np.float32)

    for block_idx in range(n_blocks):
        block_offset = block_idx * 36
        block_data = blob[block_offset:block_offset + 36]

        # Decode scales for each sub-block
        scales = [ue4m3_to_float(block_data[i]) for i in range(4)]

        # Split-8 packing: lo nibbles for elements 0-31, hi nibbles for elements 32-63
        for i in range(32):
            byte = block_data[4 + i]
            lo = byte & 0xF
            hi = (byte >> 4) & 0xF

            # Lo nibble -> element i
            subblock_lo = i // 16  # 0 for i<16, 1 for i>=16
            result[block_idx * 64 + i] = scales[subblock_lo] * E2M1_VALUES[lo]

            # Hi nibble -> element 32+i
            subblock_hi = 2 + (i // 16)  # 2 for i<16, 3 for i>=16
            result[block_idx * 64 + 32 + i] = scales[subblock_hi] * E2M1_VALUES[hi]

    return result


def situ_activation(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """SITU activation: (beta * tanh(g/beta) * sigmoid(g)) * (linear_beta * tanh(u/linear_beta))."""
    g_scaled = g / ACT_BETA
    u_scaled = u / ACT_LINEAR_BETA
    sigmoid_g = 1.0 / (1.0 + np.exp(-g))

    return (ACT_BETA * np.tanh(g_scaled) * sigmoid_g) * (ACT_LINEAR_BETA * np.tanh(u_scaled))


class GGUFReader:
    """Minimal GGUF v3 reader for extracting expert tensors."""

    def __init__(self, path: Path):
        self.path = path
        self.file = open(path, 'rb')
        self.tensors: Dict[str, Dict] = {}
        self._read_header()
        self._read_kv_pairs()
        self._read_tensor_info()

    def _read_header(self):
        """Read GGUF header."""
        magic = struct.unpack('<I', self.file.read(4))[0]
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic: {magic}")

        self.version = struct.unpack('<I', self.file.read(4))[0]
        if self.version != GGUF_VERSION_3:
            raise ValueError(f"Unsupported GGUF version: {self.version}")

        self.n_tensors = struct.unpack('<Q', self.file.read(8))[0]
        self.n_kv = struct.unpack('<Q', self.file.read(8))[0]

    def _read_string(self) -> str:
        """Read a GGUF string (length-prefixed)."""
        length = struct.unpack('<Q', self.file.read(8))[0]
        return self.file.read(length).decode('utf-8')

    def _skip_value(self, value_type: int):
        """Skip a GGUF value."""
        if value_type == 0:  # UINT8
            self.file.read(1)
        elif value_type == 1:  # INT8
            self.file.read(1)
        elif value_type == 2:  # UINT16
            self.file.read(2)
        elif value_type == 3:  # INT16
            self.file.read(2)
        elif value_type == 4:  # UINT32
            self.file.read(4)
        elif value_type == 5:  # INT32
            self.file.read(4)
        elif value_type == 6:  # FLOAT32
            self.file.read(4)
        elif value_type == 7:  # BOOL
            self.file.read(1)
        elif value_type == 8:  # STRING
            self._read_string()
        elif value_type == 9:  # ARRAY
            arr_type = struct.unpack('<I', self.file.read(4))[0]
            arr_len = struct.unpack('<Q', self.file.read(8))[0]
            for _ in range(arr_len):
                self._skip_value(arr_type)
        elif value_type == 10:  # UINT64
            self.file.read(8)
        elif value_type == 11:  # INT64
            self.file.read(8)
        elif value_type == 12:  # FLOAT64
            self.file.read(8)

    def _read_kv_pairs(self):
        """Read all KV pairs."""
        self.kv_pairs = {}
        for _ in range(self.n_kv):
            key = self._read_string()
            value_type = struct.unpack('<I', self.file.read(4))[0]
            self._skip_value(value_type)

    def _read_tensor_info(self):
        """Read all tensor info headers."""
        # Remember where tensor data starts (after all tensor info)
        tensor_info_start = self.file.tell()

        # First pass: read all tensor info
        tensor_infos = []
        for _ in range(self.n_tensors):
            name = self._read_string()
            n_dims = struct.unpack('<I', self.file.read(4))[0]
            dims = [struct.unpack('<Q', self.file.read(8))[0] for _ in range(n_dims)]
            tensor_type = struct.unpack('<I', self.file.read(4))[0]
            data_offset = struct.unpack('<Q', self.file.read(8))[0]

            # Align to 32 bytes
            pos = self.file.tell()
            alignment = 32
            if pos % alignment != 0:
                self.file.read(alignment - (pos % alignment))

            tensor_infos.append({
                'name': name,
                'dims': dims,
                'type': tensor_type,
                'offset': data_offset
            })

        # Calculate where tensor data actually starts
        tensor_data_start = self.file.tell()

        # Now store tensors with absolute offsets
        for info in tensor_infos:
            self.tensors[info['name']] = {
                'dims': info['dims'],
                'type': info['type'],
                'offset': tensor_data_start + info['offset']
            }

    def read_tensor_data(self, name: str) -> bytes:
        """Read raw tensor data."""
        if name not in self.tensors:
            raise KeyError(f"Tensor not found: {name}")

        tensor = self.tensors[name]
        self.file.seek(tensor['offset'])

        # Calculate size
        n_elements = 1
        for d in tensor['dims']:
            n_elements *= d

        if tensor['type'] == GGML_TYPE_NVFP4:
            # NVFP4: 36 bytes per 64 elements
            n_bytes = (n_elements // 64) * 36
        elif tensor['type'] == GGML_TYPE_F32:
            n_bytes = n_elements * 4
        elif tensor['type'] == GGML_TYPE_Q8_0:
            # Q8_0: 2 bytes scale + n_elements bytes
            n_blocks = n_elements // 32
            n_bytes = n_blocks * 34
        else:
            raise ValueError(f"Unsupported tensor type: {tensor['type']}")

        return self.file.read(n_bytes)

    def close(self):
        self.file.close()


def extract_expert_blobs(reader: GGUFReader, block_idx: int) -> Dict:
    """Extract expert blobs for one block."""
    prefix = f"blk.{block_idx}."

    # Read expert weights
    gate_up_weight = reader.read_tensor_data(f"{prefix}ffn_gate_up_exps.weight")
    gate_up_scale = reader.read_tensor_data(f"{prefix}ffn_gate_up_exps.scale")
    down_weight = reader.read_tensor_data(f"{prefix}ffn_down_exps.weight")
    down_scale = reader.read_tensor_data(f"{prefix}ffn_down_exps.scale")

    # Parse scales (F32 array, one per expert)
    gate_up_scales = struct.unpack(f'<{N_EXPERT}f', gate_up_scale)
    down_scales = struct.unpack(f'<{N_EXPERT}f', down_scale)

    return {
        'block': block_idx,
        'gate_up_weight': gate_up_weight,
        'gate_up_scales': gate_up_scales,
        'down_weight': down_weight,
        'down_scales': down_scales,
    }


def compute_expert_cpu(expert_blobs: Dict, expert_id: int, x: np.ndarray) -> Dict:
    """Compute one expert's output using CPU reference."""
    # Extract this expert's blob
    gu_row_bytes = (2 * N_FF_EXP // 64) * 36
    d_row_bytes = (N_EMBD // 64) * 36

    gu_offset = expert_id * N_EMBD * gu_row_bytes
    d_offset = expert_id * N_FF_EXP * d_row_bytes

    gu_blob = expert_blobs['gate_up_weight'][gu_offset:gu_offset + N_EMBD * gu_row_bytes]
    d_blob = expert_blobs['down_weight'][d_offset:d_offset + N_FF_EXP * d_row_bytes]

    gu_scale = expert_blobs['gate_up_scales'][expert_id]
    d_scale = expert_blobs['down_scales'][expert_id]

    # Step 1: Dequantize gate_up and compute matvec
    gate_up = np.zeros(2 * N_FF_EXP, dtype=np.float32)
    for row in range(N_EMBD):
        row_offset = row * gu_row_bytes
        row_blob = gu_blob[row_offset:row_offset + gu_row_bytes]
        dequant_row = dequant_nvfp4_row(row_blob, 2 * N_FF_EXP)
        gate_up += x[row] * dequant_row
    gate_up *= gu_scale

    # Step 2: SITU activation
    g = gate_up[:N_FF_EXP]
    u = gate_up[N_FF_EXP:]
    ff = situ_activation(g, u)

    # Step 3: Dequantize down and compute matvec
    out = np.zeros(N_EMBD, dtype=np.float32)
    for row in range(N_FF_EXP):
        row_offset = row * d_row_bytes
        row_blob = d_blob[row_offset:row_offset + d_row_bytes]
        dequant_row = dequant_nvfp4_row(row_blob, N_EMBD)
        out += ff[row] * dequant_row
    out *= d_scale

    return {
        'expert_id': expert_id,
        'gate_up': gate_up,
        'ff': ff,
        'output': out,
    }


def main():
    parser = argparse.ArgumentParser(description='HIP Oracle Diagnostic')
    parser.add_argument('--blocks', type=str, default='0,6,12,18',
                        help='Comma-separated block indices to analyze')
    parser.add_argument('--experts', type=str, default='0,1,2',
                        help='Comma-separated expert indices to analyze')
    parser.add_argument('--output', type=str, default='oracle_dump.json',
                        help='Output JSON file')
    parser.add_argument('--model', type=str,
                        default='/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf',
                        help='Path to GGUF model')

    args = parser.parse_args()

    blocks = [int(b) for b in args.blocks.split(',')]
    experts = [int(e) for e in args.experts.split(',')]

    print(f"Loading model from {args.model}")
    reader = GGUFReader(Path(args.model))

    print(f"Found {reader.n_tensors} tensors")
    print(f"Analyzing blocks: {blocks}, experts: {experts}")

    # Generate a random activation vector
    np.random.seed(42)
    x = np.random.randn(N_EMBD).astype(np.float32) * 0.1

    results = []

    for block_idx in blocks:
        print(f"\n=== Block {block_idx} ===")
        expert_blobs = extract_expert_blobs(reader, block_idx)

        for expert_id in experts:
            print(f"  Expert {expert_id}...")
            cpu_result = compute_expert_cpu(expert_blobs, expert_id, x)

            # Dump first 64 dequantized weights, gate/up vectors, SITU output, down vector, final output
            result = {
                'block': block_idx,
                'expert_id': expert_id,
                'gate_up_scale': expert_blobs['gate_up_scales'][expert_id],
                'down_scale': expert_blobs['down_scales'][expert_id],
                'x_first_16': x[:16].tolist(),
                'gate_up_first_64': cpu_result['gate_up'][:64].tolist(),
                'g_first_64': cpu_result['gate_up'][:N_FF_EXP][:64].tolist(),
                'u_first_64': cpu_result['gate_up'][N_FF_EXP:N_FF_EXP+64].tolist(),
                'ff_first_64': cpu_result['ff'][:64].tolist(),
                'output_first_64': cpu_result['output'][:64].tolist(),
            }
            results.append(result)

            print(f"    gate_up_scale: {result['gate_up_scale']:.6f}")
            print(f"    down_scale: {result['down_scale']:.6f}")
            print(f"    gate_up[0:8]: {result['gate_up_first_64'][:8]}")
            print(f"    ff[0:8]: {result['ff_first_64'][:8]}")
            print(f"    output[0:8]: {result['output_first_64'][:8]}")

    reader.close()

    # Write results
    output = {
        'model': args.model,
        'blocks': blocks,
        'experts': experts,
        'activation': x.tolist(),
        'results': results,
    }

    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nResults written to {args.output}")


if __name__ == '__main__':
    main()
