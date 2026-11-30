# Vendored Inkling 2 build report

Upstream: `strata-upstream/ik2` `c234774038d1c9249cb33637d27b895d47b39786` (Niko1221/Strata PR #6506).
Worktree: `CryptoJones/vendor-inkling2-engine` at `/home/akclark/orca/workspaces/StraylightSprawl/trumpetfish`.
205 upstream files copied byte-identical (`git show` compared equal). Added files: this tree's `CMakeLists.txt`, `PATCHES.md`, `BUILD_REPORT.md`, and a 32-line off-by-default `STRATA_VENDOR_INKLING2` ExternalProject hook at the end of the repo `CMakeLists.txt`.

## Configure and build (both ninja exit 0)

```sh
cmake -S third_party/strata-inkling2 -B build/vendor-inkling2-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF \
  -DSTRATA_INK_CUDA_ARCHS=89 -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_INK_BUILD_KERNEL_TESTS=ON
ninja -C build/vendor-inkling2-cuda -j 10

cmake -S third_party/strata-inkling2 -B build/vendor-inkling2-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_HIP_ARCHS=gfx1030 -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_INK_BUILD_KERNEL_TESTS=ON \
  -DSTRATA_ROCM_BITCODE_PATH=/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode
ninja -C build/vendor-inkling2-hip -j 10
```

CUDA 13.1.115 at `/usr/local/cuda-13.1`. `cuobjdump -lelf` on `ink_kernel_test` shows `sm_89` cubins. `strings` on the HIP `strata-inkling` contains `gfx1030`. hipcc is `/usr/bin/hipcc` (HIP 7.1.52801, Ubuntu clang 21.1.8). One host warning in `ink_hybrid.cuh` (`fscanf` unused-result) and one HIP sign-compare in `ink_hip_ops.hip.h:4087`. Neither was patched.

Binaries:

- `build/vendor-inkling2-cuda/src/inkling2/strata-inkling` (11M) and `build/vendor-inkling2-cuda/ink_kernel_test` (6.5M)
- `build/vendor-inkling2-hip/src/inkling2/strata-inkling` (3.7M) and `build/vendor-inkling2-hip/ink_hip_test` (1.1M)

`strata-inkling --version` prints `strata-inkling 0.1.69` for both.

## Tests

Host tests from the CUDA build:

- `sk_tier_test`: PASS (avx2 yes, avx512+vnni no)
- `ink_host_sk_test`: OK
- `ink_host_simd_test`: PASS (avx512 skipped)
- `ink_expert_split_test`: OK (552 checks, 0 failures; one MX8/MX8 note that 2304/2304 outputs were not finite)
- `strata_v1_1_inkling2_test`: no fixture shipped. Prints `Usage: strata_v1_1_inkling2_test <fixture.strata>` and returns 2.

`ink_kernel_test` on the RTX 4060 Laptop (sm_89, 24 SMs): sm_120a SF4/MX8 skipped, unembed screen 4/4 exact, `ALL INK CUDA KERNEL TESTS PASSED!` exit 0.

`ink_hip_test` on the V620: `AMD Radeon Pro V620 (gfx1030, CUs=36)`, SF4/MX8/k3-flash-swa/loop-control PASS, `OVERALL: PASS` exit 0. The card already had ~15 GiB carved by the process on port 8082 (`carve=15.08/29.98 GiB`).

## Decode

Model: `/home/akclark/source/repos/StraylightSprawl/Strata-data/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf` (17G, sha256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`).

`--info` (CUDA binary): `arch=inkling2_loop format=gguf build=GGUF-NVFP4 layers=24 visits=48 hidden=2304 vocab=200058 experts=128`.

The CLI has no text prompt. `--bench` is the path that prints tok/s. Caps were set so the existing `strata` process on 127.0.0.1:8082 (pid 3480519, 2264 MiB on the 4060 and ~15 GiB on the V620) was left running. It was still listening afterward, and both GPUs returned to that process's footprint.

```sh
build/vendor-inkling2-cuda/src/inkling2/strata-inkling --bench --native "$MODEL" \
  --prompt-len 8 --gen 8 --max-context 64 --draft off \
  --vram-experts-gb 1.5 --ram-experts-gb 12 --vram-reserve-mib 4096 --kv fp16 --gpu 0
```

CUDA result: experts `0 GPU0 / 3072 host`, then `[bench] backend=cuda format=gguf parallel=1 gpus=1 kv=fp16 prompt=8 gen=8 | prefill=1.2 ppts (6.44s) | decode=1.2 tps agg (1.2 tps/slot, 6.90s)`.

```sh
build/vendor-inkling2-hip/src/inkling2/strata-inkling --bench --native "$MODEL" \
  --prompt-len 8 --gen 8 --max-context 64 --draft off \
  --vram-experts-gb 1.5 --ram-experts-gb 12 --vram-reserve-mib 12288 --kv fp16 --gpu 0
```

HIP result: `native lossless GGUF_RAW GPU kernels active for 512/3072 experts`, warning that 176 experts (1.39 GiB) fit neither VRAM nor RAM and are re-read each token, then `[bench] backend=hip format=gguf parallel=1 gpus=1 kv=fp16 prompt=8 gen=8 | prefill=0.7 ppts (11.79s) | decode=0.7 tps agg (0.7 tps/slot, 11.84s)`.

## Not done

Metal and SYCL were not configured. CUDA arches other than sm_89 and HIP arches other than gfx1030 were not built. No commit.
