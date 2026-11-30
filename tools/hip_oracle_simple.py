#!/usr/bin/env python3
"""
HIP Oracle Diagnostic (Simplified): Extract expert blobs from real GGUF using C++ helper.

This tool uses the C++ hip_oracle_helper_compare to load the GGUF and compare CPU vs HIP outputs.
The Python wrapper just provides a convenient interface and collects the output.

Usage:
    python3 tools/hip_oracle_simple.py [--block <idx>] [--expert <id>]
"""

import argparse
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='HIP Oracle Diagnostic (Simplified)')
    parser.add_argument('--block', type=int, default=0, help='Block index to analyze')
    parser.add_argument('--expert', type=int, default=0, help='Expert index to analyze')
    parser.add_argument('--helper', type=str, default='', help='Path to HIP helper library')
    parser.add_argument('--model', type=str,
                        default='/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf',
                        help='Path to GGUF model')

    args = parser.parse_args()

    print(f"=== HIP Oracle Diagnostic ===")
    print(f"Block: {args.block}, Expert: {args.expert}")
    print(f"Model: {args.model}")

    # Check if C++ diagnostic is built
    cpp_tool = Path("build/hip_oracle_helper_compare")
    if not cpp_tool.exists():
        print(f"\nC++ diagnostic not built yet.")
        print(f"Build with:")
        print(f"  mkdir -p build && cd build")
        print(f"  cmake -DSTRATA_BUILD_INKLING2_TESTS=ON -DSTRATA_ENABLE_HIP=ON ..")
        print(f"  make hip_oracle_helper_compare")
        print(f"\nAlternatively, use the manual diagnostic approach:")
        print(f"  1. Extract expert blobs from GGUF using a GGUF reader")
        print(f"  2. Run CPU reference dequant+matvec+SITU")
        print(f"  3. Compare with HIP helper output via strata_helper_api_v1")
        return 0

    # Run C++ diagnostic
    cmd = [str(cpp_tool)]
    if args.helper:
        cmd.extend(['--helper', args.helper])
    cmd.extend(['--model', args.model])
    cmd.extend(['--block', str(args.block)])
    cmd.extend(['--expert', str(args.expert)])

    print(f"\nRunning: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False)

    return result.returncode

if __name__ == '__main__':
    sys.exit(main())
