// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "optix/optix_program.h"

#include <optix.h>
#include <optix_stubs.h>

#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>

#include "cuda/check.h"
#include "optix/optix_context_impl.h"
#include "optix/optix_pipeline.h"

namespace rknn {

namespace {

// Header-only SBT record: the programs take everything from `params`.
struct SbtRecord
{
    __align__( OPTIX_SBT_RECORD_ALIGNMENT ) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

}  // namespace

// ------------------------------------------------------------------ GAS ----

struct OptixGas::Impl
{
    OptixTraversableHandle handle = 0;
    void*                  d_gas  = nullptr;
    uint64_t               bytes  = 0;
    uint64_t               temp   = 0;
};

OptixGas::OptixGas( const OptixContext& ctx, const float* d_vertices, uint32_t n_vertices )
    : impl_( std::make_unique<Impl>() )
{
    // PREFER_FAST_TRACE: the scene is built once and traced per query.
    // REQUIRE_SINGLE_ANYHIT_CALL: the any-hit program counts a facility per
    // reported triangle, so a triangle may be reported at most once per ray.
    // The flag is per primitive (optix_types.h); that a ray exactly on an
    // edge or vertex shared by two triangles reaches one of them, not both,
    // is the built-in intersector's tie-break, which the flag does not
    // control. The count relies on both, and both were tested on OptiX 9.0
    // with rays exactly on shared edges and vertices: one call each.
    // No compaction: measured, it made the GAS about 30% smaller and the
    // queries 3 to 10% slower.
    const CUdeviceptr verts      = reinterpret_cast<CUdeviceptr>( d_vertices );
    uint32_t          geom_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
    OptixBuildInput   input      = {};
    input.type                              = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexBuffers       = &verts;
    input.triangleArray.numVertices         = n_vertices;
    input.triangleArray.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = 3 * sizeof( float );
    input.triangleArray.flags               = &geom_flags;
    input.triangleArray.numSbtRecords       = 1;

    OptixAccelBuildOptions options = {};
    options.buildFlags             = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    options.operation              = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes;
    optix_check( optixAccelComputeMemoryUsage( ctx.impl().context, &options, &input, 1, &sizes ),
                 "optixAccelComputeMemoryUsage" );

    impl_->bytes = sizes.outputSizeInBytes;
    impl_->temp  = sizes.tempSizeInBytes;
    void* d_temp = nullptr;
    cuda_check( cudaMalloc( &d_temp, sizes.tempSizeInBytes ), "cudaMalloc GAS temp" );
    cuda_check( cudaMalloc( &impl_->d_gas, sizes.outputSizeInBytes ), "cudaMalloc GAS" );
    const OptixResult r = optixAccelBuild( ctx.impl().context, nullptr, &options, &input, 1,
                                           reinterpret_cast<CUdeviceptr>( d_temp ), sizes.tempSizeInBytes,
                                           reinterpret_cast<CUdeviceptr>( impl_->d_gas ), sizes.outputSizeInBytes,
                                           &impl_->handle, nullptr, 0 );
    cudaDeviceSynchronize();
    cudaFree( d_temp );
    optix_check( r, "optixAccelBuild" );
}

OptixGas::~OptixGas()
{
    cudaFree( impl_->d_gas );
}

uint64_t OptixGas::traversable() const
{
    return impl_->handle;
}

uint64_t OptixGas::temp_bytes() const
{
    return impl_->temp;
}

uint64_t OptixGas::bytes() const
{
    return impl_->bytes;
}

// ------------------------------------------------------------- program ----

struct OptixProgram::Impl
{
    OptixPipelineParts      parts;
    OptixShaderBindingTable sbt         = {};
    void*                   d_sbt       = nullptr;
    void*                   d_params    = nullptr;
    void*                   h_params    = nullptr;  // pinned staging copy
    std::size_t             params_size = 0;
};

OptixProgram::OptixProgram( const OptixContext& ctx, EmbeddedIr ir, std::size_t params_size,
                            uint32_t num_payload_values )
    : impl_( std::make_unique<Impl>() )
{
    Impl& p = *impl_;
    p.parts  = create_pipeline( ctx, ir, num_payload_values );

    SbtRecord records[3];
    optix_check( optixSbtRecordPackHeader( p.parts.raygen, &records[0] ), "optixSbtRecordPackHeader" );
    optix_check( optixSbtRecordPackHeader( p.parts.miss, &records[1] ), "optixSbtRecordPackHeader" );
    optix_check( optixSbtRecordPackHeader( p.parts.hitgroup, &records[2] ), "optixSbtRecordPackHeader" );
    cuda_check( cudaMalloc( &p.d_sbt, sizeof records ), "cudaMalloc SBT" );
    cuda_check( cudaMemcpy( p.d_sbt, records, sizeof records, cudaMemcpyHostToDevice ), "cudaMemcpy SBT" );
    const CUdeviceptr base              = reinterpret_cast<CUdeviceptr>( p.d_sbt );
    p.sbt.raygenRecord                  = base;
    p.sbt.missRecordBase                = base + sizeof( SbtRecord );
    p.sbt.missRecordStrideInBytes       = sizeof( SbtRecord );
    p.sbt.missRecordCount               = 1;
    p.sbt.hitgroupRecordBase            = base + 2 * sizeof( SbtRecord );
    p.sbt.hitgroupRecordStrideInBytes   = sizeof( SbtRecord );
    p.sbt.hitgroupRecordCount           = 1;

    p.params_size = params_size;
    cuda_check( cudaMalloc( &p.d_params, params_size ), "cudaMalloc launch params" );
    cuda_check( cudaHostAlloc( &p.h_params, params_size, cudaHostAllocDefault ), "cudaHostAlloc launch params" );
}

OptixProgram::~OptixProgram()
{
    Impl& p = *impl_;
    destroy_pipeline( p.parts );
    cudaFree( p.d_sbt );
    cudaFree( p.d_params );
    cudaFreeHost( p.h_params );
}

void OptixProgram::set_launch_params( const void* params, std::size_t size )
{
    if( size != impl_->params_size )
        throw std::invalid_argument( "OptixProgram::set_launch_params: size does not match the module's params" );
    // Copy asynchronously through pinned staging so the host does not wait
    // for prior stream work (as a pageable cudaMemcpy would). Safe to reuse
    // because every query ends in a blocking readback.
    std::memcpy( impl_->h_params, params, size );
    cuda_check( cudaMemcpyAsync( impl_->d_params, impl_->h_params, size, cudaMemcpyHostToDevice, nullptr ),
                "cudaMemcpyAsync launch params" );
}

void OptixProgram::launch( uint32_t width )
{
    optix_check( optixLaunch( impl_->parts.pipeline, nullptr, reinterpret_cast<CUdeviceptr>( impl_->d_params ),
                              impl_->params_size, &impl_->sbt, width, 1, 1 ),
                 "optixLaunch" );
    // Not synchronised: the result readback that follows on the same stream
    // waits for the launch, and a wait here would only serve to attribute
    // the launch to its own phase, at a cost to the total.
}

}  // namespace rknn
