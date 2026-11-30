// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "optix/optix_mesh_scene.h"

#include <optix.h>
#include <optix_stubs.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

#include "cuda/check.h"
#include "optix/optix_context_impl.h"
#include "optix/optix_pipeline.h"

namespace rknn {

struct OptixMeshGas::Impl
{
    const OptixContext*    ctx           = nullptr;
    uint32_t               max_triangles = 0;
    float*                 h_vertices    = nullptr;  // pinned staging
    void*                  d_vertices    = nullptr;
    CUdeviceptr            vertex_ptr    = 0;  // the build input's one vertex buffer
    uint32_t               flags         = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
    OptixBuildInput        input         = {};
    void*                  d_temp        = nullptr;
    void*                  d_output      = nullptr;
    std::size_t            temp_size     = 0;
    std::size_t            output_size   = 0;
    OptixTraversableHandle handle        = 0;

    OptixAccelBuildOptions options() const
    {
        OptixAccelBuildOptions o = {};
        o.buildFlags             = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;  // as the cone scene's (OptixGas)
        o.operation              = OPTIX_BUILD_OPERATION_BUILD;
        return o;
    }

    // The build input over the first n triangles.
    void fill_input( uint32_t n )
    {
        input                                   = {};
        input.type                              = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexBuffers       = &vertex_ptr;
        input.triangleArray.numVertices         = 3 * n;
        input.triangleArray.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = 3 * sizeof( float );
        input.triangleArray.indexFormat         = OPTIX_INDICES_FORMAT_NONE;
        input.triangleArray.flags               = &flags;
        input.triangleArray.numSbtRecords       = 1;
    }

    void ensure_buffers( const OptixAccelBufferSizes& sizes )
    {
        if( sizes.tempSizeInBytes > temp_size )
        {
            cudaFree( d_temp );
            temp_size = sizes.tempSizeInBytes;
            cuda_check( cudaMalloc( &d_temp, temp_size ), "cudaMalloc mesh GAS temp" );
        }
        if( sizes.outputSizeInBytes > output_size )
        {
            cudaFree( d_output );
            output_size = sizes.outputSizeInBytes;
            cuda_check( cudaMalloc( &d_output, output_size ), "cudaMalloc mesh GAS" );
        }
    }
};

OptixMeshGas::OptixMeshGas( const OptixContext& ctx, uint32_t max_triangles ) : impl_( std::make_unique<Impl>() )
{
    Impl& p          = *impl_;
    p.ctx            = &ctx;
    p.max_triangles  = max_triangles;
    const std::size_t vbytes = std::size_t( std::max( max_triangles, 1u ) ) * 9 * sizeof( float );
    cuda_check( cudaHostAlloc( reinterpret_cast<void**>( &p.h_vertices ), vbytes, cudaHostAllocDefault ),
                "cudaHostAlloc mesh vertices" );
    cuda_check( cudaMalloc( &p.d_vertices, vbytes ), "cudaMalloc mesh vertices" );
    p.vertex_ptr = reinterpret_cast<CUdeviceptr>( p.d_vertices );

    // Temp and output buffers sized once for the largest scene the caller
    // may build (memory usage depends only on the count, not the
    // coordinates).
    if( max_triangles )
    {
        p.fill_input( max_triangles );
        OptixAccelBufferSizes  sizes;
        OptixAccelBuildOptions o = p.options();
        optix_check( optixAccelComputeMemoryUsage( ctx.impl().context, &o, &p.input, 1, &sizes ),
                     "optixAccelComputeMemoryUsage" );
        p.ensure_buffers( sizes );
    }
}

OptixMeshGas::~OptixMeshGas()
{
    Impl& p = *impl_;
    cudaFree( p.d_temp );
    cudaFree( p.d_output );
    cudaFree( p.d_vertices );
    cudaFreeHost( p.h_vertices );
}

float* OptixMeshGas::vertices()
{
    return impl_->h_vertices;
}

void OptixMeshGas::build( uint32_t n_triangles )
{
    Impl& p = *impl_;
    if( n_triangles > p.max_triangles )
        throw std::invalid_argument( "OptixMeshGas::build: more triangles than reserved" );
    p.handle = 0;
    if( n_triangles == 0 )
        return;
    cuda_check( cudaMemcpyAsync( p.d_vertices, p.h_vertices, std::size_t( n_triangles ) * 9 * sizeof( float ),
                                 cudaMemcpyHostToDevice, nullptr ),
                "cudaMemcpyAsync mesh vertices" );
    p.fill_input( n_triangles );
    OptixAccelBufferSizes  sizes;
    OptixAccelBuildOptions o = p.options();
    optix_check( optixAccelComputeMemoryUsage( p.ctx->impl().context, &o, &p.input, 1, &sizes ),
                 "optixAccelComputeMemoryUsage" );
    p.ensure_buffers( sizes );
    optix_check( optixAccelBuild( p.ctx->impl().context, nullptr, &o, &p.input, 1,
                                  reinterpret_cast<CUdeviceptr>( p.d_temp ), p.temp_size,
                                  reinterpret_cast<CUdeviceptr>( p.d_output ), p.output_size, &p.handle, nullptr, 0 ),
                 "optixAccelBuild" );
    // Not synchronised: the launch that follows on the stream waits for it.
}

uint64_t OptixMeshGas::traversable() const
{
    return impl_->handle;
}

}  // namespace rknn
