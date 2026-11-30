# Standalone entry for the vendored Niko1221 Inkling 2 engine (PR #6506, strata-upstream/ik2 @ c23477403).
# This directory is the engine root. Upstream src/inkling2/CMakeLists.txt sets the engine root to
# CMAKE_SOURCE_DIR when inkling2 is not itself the top-level source directory, which is this tree.
cmake_minimum_required(VERSION 3.24)
project(strata_inkling_vendor VERSION 0.1.69 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(STRATA_ENABLE_CUDA "Build the Inkling 2 CUDA plugin" OFF)
option(STRATA_ENABLE_HIP "Build the Inkling 2 HIP plugin" OFF)
option(STRATA_ENABLE_SYCL "Build the Inkling 2 SYCL plugin" OFF)
option(STRATA_BUILD_TESTS "Build the upstream host tests gated on STRATA_BUILD_TESTS" ON)
option(STRATA_INK_BUILD_KERNEL_TESTS "Build ink_kernel_test (CUDA) and ink_hip_test (HIP)" ON)

# enable_language(CUDA) inside src/inkling2 does not install the CUDA compile
# rules in this directory, so ink_kernel_test could not be a .cu target here.
if(STRATA_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    if(DEFINED STRATA_INK_CUDA_ARCHS AND NOT "${STRATA_INK_CUDA_ARCHS}" STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "${STRATA_INK_CUDA_ARCHS}" CACHE STRING "CUDA architectures" FORCE)
    endif()
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

add_subdirectory(src/inkling2)

if(STRATA_INK_BUILD_KERNEL_TESTS AND STRATA_ENABLE_CUDA)
  if(NOT DEFINED STRATA_INK_CUDA_ARCHS OR "${STRATA_INK_CUDA_ARCHS}" STREQUAL "")
    set(STRATA_INK_CUDA_ARCHS "89")
  endif()
  add_executable(ink_kernel_test src/inkling2/cuda/ink_kernel_test.cu)
  target_include_directories(ink_kernel_test PRIVATE
    src/inkling2/cuda
    src/inkling2
    src/hy4flash/run
    include
    third_party/stb
    third_party/zstd-dec)
  target_link_libraries(ink_kernel_test PRIVATE strata_inkling_cuda_sm120 CUDA::cudart CUDA::cublas)
  set_target_properties(ink_kernel_test PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${STRATA_INK_CUDA_ARCHS}"
    CUDA_RUNTIME_LIBRARY Shared)
  target_compile_options(ink_kernel_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
endif()

if(STRATA_INK_BUILD_KERNEL_TESTS AND STRATA_ENABLE_HIP)
  if(NOT DEFINED STRATA_HIP_CXX OR "${STRATA_HIP_CXX}" STREQUAL "")
    find_program(STRATA_HIP_CXX NAMES hipcc HINTS "$ENV{ROCM_PATH}/bin" "/opt/rocm/bin" "/usr/bin")
  endif()
  if(NOT STRATA_HIP_CXX)
    message(FATAL_ERROR "ink_hip_test: hipcc not found")
  endif()
  if(NOT DEFINED STRATA_HIP_ARCHS OR "${STRATA_HIP_ARCHS}" STREQUAL "")
    set(STRATA_HIP_ARCHS "gfx1030")
  endif()
  string(REPLACE "," ";" _vendor_hip_archs "${STRATA_HIP_ARCHS}")
  set(_vendor_hip_flags "")
  foreach(_a IN LISTS _vendor_hip_archs)
    if(NOT "${_a}" STREQUAL "")
      list(APPEND _vendor_hip_flags "--offload-arch=${_a}")
    endif()
  endforeach()
  if(DEFINED STRATA_ROCM_BITCODE_PATH AND NOT "${STRATA_ROCM_BITCODE_PATH}" STREQUAL "")
    list(APPEND _vendor_hip_flags "--rocm-device-lib-path=${STRATA_ROCM_BITCODE_PATH}")
  endif()
  set(_vendor_hip_test "${CMAKE_CURRENT_BINARY_DIR}/ink_hip_test")
  add_custom_command(
    OUTPUT "${_vendor_hip_test}"
    COMMAND "${STRATA_HIP_CXX}" -x hip -O3 -std=c++20
            ${_vendor_hip_flags}
            -I${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2/hip
            -I${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2
            -I${CMAKE_CURRENT_SOURCE_DIR}
            -I${CMAKE_CURRENT_SOURCE_DIR}/include
            -I${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
            -I${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec
            -DINKLING_ENABLE_HIP=1
            "${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2/hip/ink_hip_test.hip.cpp"
            -o "${_vendor_hip_test}"
            -lamdhip64
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2/hip/ink_hip_test.hip.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2/hip/ink_hip_ops.hip.h"
    COMMENT "Compiling ink_hip_test (${STRATA_HIP_ARCHS})"
    VERBATIM)
  # The output file is ink_hip_test. A target of the same name makes ninja
  # report two rules for that path, so the phony target is named separately.
  add_custom_target(vendor_ink_hip_test ALL DEPENDS "${_vendor_hip_test}")
endif()
