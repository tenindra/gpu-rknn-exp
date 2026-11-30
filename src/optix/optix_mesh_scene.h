// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The per-query scene of rt-rknn and rt-infzone: a triangle soup rebuilt per
// query. Laid out as the cone scene's (OptixGas): one build input of
// unindexed triangles, so that a triangle's primitive index is its place in
// the soup, which is how each any-hit finds the triangle's data in a flat
// device array, and header-only SBT records (OptixProgram). OptixGas builds
// its scene once and waits; this one is rebuilt per query without waiting.
// Like optix_context.h, this header does not include the OptiX SDK.
#include <cstdint>
#include <memory>

#include "optix/optix_context.h"

namespace rknn {

// A geometry acceleration structure over up to max_triangles triangles,
// rebuilt per query from pinned staging the caller fills: three float xyz
// vertices per triangle. The staging, the device vertices and the GAS
// buffers are allocated here for max_triangles (the GAS buffers grown if
// OptiX asks more of a smaller scene, which it is not expected to);
// build() uploads the staging asynchronously and enqueues the build on the
// stream (no wait).
// Build flags: PREFER_FAST_TRACE (matching OptixGas); geometry flag
// REQUIRE_SINGLE_ANYHIT_CALL (at most one call per triangle per ray).
// Shared edges as in optix/optix_program.cpp, where the intersector's
// tie-break, which no flag controls, was tested on OptiX 9.0: rt-rknn relies
// on it for split occluders (methods/rt_rknn), whereas rt-infzone relies
// only on intersector watertightness inside cut sectors (methods/rt_infzone).
class OptixMeshGas
{
public:
    OptixMeshGas( const OptixContext& ctx, uint32_t max_triangles );
    ~OptixMeshGas();
    OptixMeshGas( const OptixMeshGas& )            = delete;
    OptixMeshGas& operator=( const OptixMeshGas& ) = delete;

    float* vertices();  // pinned, 9 floats (3 xyz vertices) per triangle, max_triangles of them

    // The first n_triangles triangles. n_triangles may be 0: then
    // traversable() is 0, which optixTrace treats as an empty scene (every
    // ray misses).
    void     build( uint32_t n_triangles );
    uint64_t traversable() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rknn
