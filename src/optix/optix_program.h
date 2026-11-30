// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

#include "optix/embedded_ir.h"
#include "optix/optix_context.h"

namespace rknn {

// Geometry acceleration structure over a device triangle soup
// (3 float xyz vertices per triangle).
class OptixGas
{
public:
    OptixGas( const OptixContext& ctx, const float* d_vertices, uint32_t n_vertices );
    ~OptixGas();
    OptixGas( const OptixGas& )            = delete;
    OptixGas& operator=( const OptixGas& ) = delete;

    uint64_t traversable() const;  // OptixTraversableHandle
    // Device bytes the built GAS occupies, exactly as OptiX reports it from
    // optixAccelComputeMemoryUsage (rknn-index-stats' bytes column; the temp
    // buffer is freed in the constructor and is not part of it). temp_bytes()
    // is that temp buffer's, as reported there: its peak_bytes column.
    uint64_t bytes() const;
    uint64_t temp_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One module (from embedded IR), one raygen, one miss and one any-hit
// program, the pipeline and a header-only shader binding table.
//
// Per-launch data uses OptiX launch parameters: the device program declares
//     extern "C" { __constant__ Params params; }
// the pipeline is compiled with pipelineLaunchParamsVariableName = "params",
// and optixLaunch() is given a device buffer holding a Params. Every program
// (raygen, any-hit, miss) reads the same `params`.
class OptixProgram
{
public:
    // Entry point names must match the device program:
    // __raygen__rknn, __miss__rknn, __anyhit__rknn.
    // num_payload_values is declared to the pipeline (numPayloadValues) and
    // must equal the registers the module's optixTrace passes: the cone
    // modules use kRtPayloadValues (engine/rt/rt_params.h); the competitors'
    // modules declare their own.
    OptixProgram( const OptixContext& ctx, EmbeddedIr ir, std::size_t params_size, uint32_t num_payload_values );
    ~OptixProgram();
    OptixProgram( const OptixProgram& )            = delete;
    OptixProgram& operator=( const OptixProgram& ) = delete;

    // Copies `size` (== params_size) bytes into the device launch-params
    // buffer allocated at construction, through a pinned staging copy,
    // asynchronously (stream order puts it before the next launch()).
    void set_launch_params( const void* params, std::size_t size );

    // optixLaunch over [0, width), width > 0. Asynchronous: the next call on
    // the stream (the result readback) waits for it.
    void launch( uint32_t width );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rknn
