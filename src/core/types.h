// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Types shared by host code, CUDA kernels and OptiX device programs.
// Must stay compilable by g++, nvcc and nvcc --optix-ir: <cstdint> only.
#include <cstdint>

// Force-inlined on the device: a pruner test called from ray generation or a
// kernel must compile to the same code as writing it inline there.
#if defined( __CUDACC__ )
#define RKNN_HOSTDEV __host__ __device__ __forceinline__
#else
#define RKNN_HOSTDEV inline
#endif

// For pointers that never alias another pointer in scope: every read-only
// device pointer in launch parameters and kernel signatures. Lets the
// compiler keep loads it would otherwise repeat (g++, nvcc and --optix-ir
// all accept it).
#define RKNN_RESTRICT __restrict__

namespace rknn {

// Exact non-negative integer coordinates shifted to the input frame's min
// corner (core/point_set.h), each < kMaxCoordinate = 2^26.
struct Point2u
{
    uint32_t x, y;
};

// A dataset's coordinates as seen by a kernel or ray program (device
// pointers, current user order). Trivially copyable.
struct DatasetView
{
    const Point2u* RKNN_RESTRICT users;
    const Point2u* RKNN_RESTRICT facilities;
    uint32_t       n_users;
    uint32_t       n_facilities;
};

// Where the pointers inside a pruner's per-query data point.
enum class MemSpace : uint8_t
{
    Host,
    Device,
};

#if defined( __CUDACC__ )
// The one device-side result write (core/result.h layout): bit i % 32 of
// word i / 32, set with an atomic OR so concurrent threads never lose a bit.
// Used by the scan kernel, the pre-pass and ray generation alike.
__device__ __forceinline__ void set_result_bit( uint32_t* bits, uint32_t i )
{
    atomicOr( &bits[i >> 5], 1u << ( i & 31u ) );
}
#endif

}  // namespace rknn
