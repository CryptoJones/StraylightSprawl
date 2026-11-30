#!/bin/bash
# Test script for HIP Oracle Diagnostic tools
# Verifies that the diagnostic tools can be built and run

set -e

echo "=== HIP Oracle Diagnostic Test ==="

# Check if model exists
MODEL="/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf"
if [ ! -f "$MODEL" ]; then
    echo "ERROR: Model not found at $MODEL"
    exit 1
fi

echo "Model found: $MODEL"

# Test Python diagnostic (no build required)
echo ""
echo "=== Testing Python Diagnostic ==="
python3 tools/hip_oracle_diagnose.py --blocks 0 --experts 0 --output /tmp/oracle_test.json

if [ -f /tmp/oracle_test.json ]; then
    echo "Python diagnostic output: /tmp/oracle_test.json"
    echo "File size: $(stat -c%s /tmp/oracle_test.json) bytes"
    echo "First 10 lines:"
    head -10 /tmp/oracle_test.json
else
    echo "ERROR: Python diagnostic did not produce output"
    exit 1
fi

# Check if C++ tools are built
if [ ! -f build/hip_oracle_helper_compare ]; then
    echo ""
    echo "=== C++ Tools Not Built ==="
    echo "Build with:"
    echo "  mkdir -p build && cd build"
    echo "  cmake -DSTRATA_BUILD_INKLING2_TESTS=ON -DSTRATA_ENABLE_HIP=ON .."
    echo "  make hip_oracle_helper_compare hip_oracle_logits_compare"
    exit 0
fi

echo ""
echo "=== Testing C++ Diagnostic ==="
./build/hip_oracle_helper_compare \
    --model "$MODEL" \
    --block 0 --expert 0

echo ""
echo "=== Test Complete ==="
