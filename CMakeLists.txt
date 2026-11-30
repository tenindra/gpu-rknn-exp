cmake_minimum_required(VERSION 3.24)   # CMAKE_CUDA_ARCHITECTURES=native
project(gpu_rknn_exp LANGUAGES CXX)

option(RKNN_BUILD_CUDA  "Build rknn-cuda, rknn-prune-stats and the CUDA tests (needs a CUDA toolkit)" ON)
option(RKNN_BUILD_OPTIX "Build rknn-optix and rknn-index-stats (needs RKNN_BUILD_CUDA and the OptiX 9 SDK)" ON)
option(RKNN_FAST_MATH   "Compile all device code (CUDA kernels and OptiX IR) with --use_fast_math" OFF)

if(RKNN_BUILD_OPTIX AND NOT RKNN_BUILD_CUDA)
  message(FATAL_ERROR "RKNN_BUILD_OPTIX needs RKNN_BUILD_CUDA")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# Release only: binaries are timed, and a Debug build runs host code much
# slower without warning.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  message(FATAL_ERROR "CMAKE_BUILD_TYPE is ${CMAKE_BUILD_TYPE}; only Release is built, since the binaries "
                      "are timed. Configure a new build directory, or pass -DCMAKE_BUILD_TYPE=Release.")
endif()
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Host code flags beyond CMAKE_<LANG>_FLAGS_<CONFIG> (-O3 -DNDEBUG in
# Release), for every host translation unit in every binary, including the
# host half of .cu files. -march=native targets the build machine's CPU,
# matching CMAKE_CUDA_ARCHITECTURES=native on the GPU; -funroll-loops is
# there for the CPU methods' hot loops.
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>
                    $<$<COMPILE_LANGUAGE:CXX>:-funroll-loops>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=native>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-funroll-loops>)

# rknn-build-rtree writes the .rtree files the method binaries read (-f, -u).
# Three method executables, one per kind of hardware machinery:
#   rknn-cpu    CPU competitors; links no CUDA or OptiX
#   rknn-cuda   CUDA methods (cuda-scan*, cuda-infzone, cuda-slice); links
#               CUDA, no OptiX
#   rknn-optix  every ray-tracing method; links CUDA and OptiX, plus the
#               cuda-scan kernel as its --verify referee (not a method)
# All run the same driver, and all host code is compiled by one compiler
# with one set of flags, set in this file.

# ---------------------------------------------------------------- core ----
# Core library (host-only).
add_library(rknn_core STATIC
  src/core/points.cpp
  src/core/point_set.cpp
  src/core/dataset.cpp
  src/core/ordering.cpp
  src/core/queries.cpp
  src/core/result.cpp
  src/index/rtree.cpp
  src/index/pointer_rtree.cpp
  src/index/rtree_file.cpp
)
target_include_directories(rknn_core PUBLIC src)

# Offline preprocessing: one point file -> one .rtree file.
add_executable(rknn-build-rtree src/tools/build_rtree.cpp)
target_link_libraries(rknn-build-rtree PRIVATE rknn_core)

# Command line, measurement protocol, CSV, --dump/--verify.
add_library(rknn_driver STATIC
  src/driver/driver.cpp
  src/methods/registry.cpp
)
target_link_libraries(rknn_driver PUBLIC rknn_core)

# ----------------------------------------------------------- rknn-cpu ----
# Single-threaded, as the published algorithms are: no OpenMP anywhere.
add_library(rknn_cpu_methods STATIC
  src/methods/cpu_methods.cpp
  src/methods/cpu_slice/cpu_slice.cpp
  src/methods/cpu_infzone/cpu_infzone.cpp
  src/methods/cpu_tplpp/cpu_tplpp.cpp
)
target_link_libraries(rknn_cpu_methods PUBLIC rknn_core)

add_executable(rknn-cpu src/driver/cpu_main.cpp)
target_link_libraries(rknn-cpu PRIVATE rknn_driver rknn_cpu_methods)

# ---------------------------------------------------------- rknn-cuda ----
if(RKNN_BUILD_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  # One floating-point policy for all device code: a pruner's tests must
  # compute the same thing in a CUDA kernel and in ray generation (OptiX IR;
  # see cmake/OptixIr.cmake), whichever binary they are in.
  if(RKNN_FAST_MATH)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
  endif()

  # Pruners' host halves; shared by rknn-cuda and rknn-optix. No OptiX.
  add_library(rknn_prune STATIC
    src/prune/sixr/sixr.cpp
    src/prune/12r/12r.cpp
    src/prune/slice/slice.cpp
    src/prune/tplpp/tplpp.cpp
  )
  target_link_libraries(rknn_prune PUBLIC rknn_core CUDA::cudart)

  # ScanEngine<Pruner>: the cuda-scan* methods, cuda-scan also the referee.
  add_library(rknn_scan STATIC
    src/engine/scan/scan_methods.cpp
    src/engine/scan/scan_kernel.cu
  )
  target_link_libraries(rknn_scan PUBLIC rknn_prune)

  add_library(rknn_cuda_methods STATIC
    src/methods/cuda_methods.cpp
    src/methods/cuda_infzone/cuda_infzone.cpp
    src/methods/cuda_infzone/cuda_infzone_kernel.cu
    src/methods/cuda_slice/cuda_slice.cpp
    src/methods/cuda_slice/cuda_slice_kernel.cu
  )
  target_link_libraries(rknn_cuda_methods PUBLIC rknn_scan)

  add_executable(rknn-cuda src/driver/cuda_main.cpp)
  target_link_libraries(rknn-cuda PRIVATE rknn_driver rknn_cuda_methods)

  # Pruning power over every user with no query run.
  add_executable(rknn-prune-stats src/tools/prune_stats.cpp)
  target_link_libraries(rknn-prune-stats PRIVATE rknn_prune)
endif()

# --------------------------------------------------------- rknn-optix ----
if(RKNN_BUILD_OPTIX)
  find_package(OptiX 9.0 REQUIRED)     # -DOptiX_ROOT=/path/to/optix-sdk
  include(OptixIr)

  add_library(rknn_optix_methods STATIC
    src/methods/optix_methods.cpp
    # standalone RT methods
    src/methods/rt_rknn/rt_rknn.cpp
    src/methods/rt_infzone/rt_infzone.cpp
    # RtEngine<Pruner, Placement>
    src/engine/rt/cone_scene.cpp
    src/engine/rt/rt_methods.cpp
    src/engine/rt/rt_prepass.cu
    # OptiX host wrapper (the only files that include the OptiX host API)
    src/optix/optix_context.cpp
    src/optix/optix_pipeline.cpp
    src/optix/optix_program.cpp
    src/optix/optix_mesh_scene.cpp
  )
  target_link_libraries(rknn_optix_methods PUBLIC rknn_prune OptiX::OptiX)

  # The cone scene's tessellation (engine/rt/cone_scene.cpp): quads per band
  # ring and each band's top over the one below. Compile-time, so a sweep of
  # them rebuilds once per value into a build directory of its own; the
  # defaults are what every other measurement uses. Host code alone reads
  # them, so they reach that one file.
  set(RKNN_CONE_SEGMENTS 16   CACHE STRING "Cone scene: quads per band ring (>= 3)")
  set(RKNN_CONE_GROWTH   1.25 CACHE STRING "Cone scene: each band's top over the one below (> 1)")
  set_property(SOURCE src/engine/rt/cone_scene.cpp APPEND PROPERTY COMPILE_DEFINITIONS
               RKNN_CONE_SEGMENTS=${RKNN_CONE_SEGMENTS} RKNN_CONE_GROWTH=${RKNN_CONE_GROWTH})

  # OptiX device programs, compiled to OptiX IR at build time and embedded in
  # the binary (cmake/OptixIr.cmake): nothing is looked up on disk at runtime.
  # One module per pruner Query placed in ray generation, a pruner-free
  # candidate-list module for the CUDA pre-pass placement, and the
  # competitors' own modules.
  rknn_add_optix_ir(rknn_optix_methods rt_cone            src/engine/rt/device/rt_cone.cu)
  rknn_add_optix_ir(rknn_optix_methods rt_sixr            src/engine/rt/device/rt_sixr.cu)
  rknn_add_optix_ir(rknn_optix_methods rt_12r             src/engine/rt/device/rt_12r.cu)
  rknn_add_optix_ir(rknn_optix_methods rt_slice           src/engine/rt/device/rt_slice.cu)
  rknn_add_optix_ir(rknn_optix_methods rt_tplpp           src/engine/rt/device/rt_tplpp.cu)
  rknn_add_optix_ir(rknn_optix_methods rt_candidates      src/engine/rt/device/rt_candidates.cu)
  rknn_add_optix_ir(rknn_optix_methods rt_rknn            src/methods/rt_rknn/device/rt_rknn.cu)
  rknn_add_optix_ir(rknn_optix_methods rt_infzone         src/methods/rt_infzone/device/rt_infzone.cu)
  rknn_write_ir_table(rknn_optix_methods)

  add_executable(rknn-optix src/driver/optix_main.cpp)
  # rknn_scan: the --verify referee only.
  target_link_libraries(rknn-optix PRIVATE rknn_driver rknn_optix_methods rknn_scan)

  # rknn-index-stats: indexing time. Here rather than beside
  # rknn-prune-stats because the cone scene's number includes the OptiX GAS
  # build. No driver and no method: it constructs one structure per
  # process and times it, the cone scene, the facility R-tree or one of the
  # user side's.
  add_executable(rknn-index-stats src/tools/index_stats.cpp)
  target_link_libraries(rknn-index-stats PRIVATE rknn_optix_methods)
endif()

enable_testing()
add_subdirectory(tests)
