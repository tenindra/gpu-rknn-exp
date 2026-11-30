// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "optix/optix_pipeline.h"

#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <stdexcept>
#include <string>

#include "optix/optix_context_impl.h"

namespace rknn {

void optix_check( OptixResult r, const char* what )
{
    if( r != OPTIX_SUCCESS )
        throw std::runtime_error( std::string( what ) + ": " + optixGetErrorName( r ) );
}

OptixPipelineParts create_pipeline( const OptixContext& ctx, EmbeddedIr ir, uint32_t num_payload_values )
{
    OptixPipelineParts p;

    OptixModuleCompileOptions   module_options   = {};
    OptixPipelineCompileOptions pipeline_options = {};
    pipeline_options.usesMotionBlur                   = false;
    pipeline_options.traversableGraphFlags            = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipeline_options.numPayloadValues                 = int( num_payload_values );
    pipeline_options.numAttributeValues               = 2;
    pipeline_options.exceptionFlags                   = OPTIX_EXCEPTION_FLAG_NONE;
    pipeline_options.pipelineLaunchParamsVariableName = "params";
    pipeline_options.usesPrimitiveTypeFlags           = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    char   log[2048];
    size_t log_size = sizeof log;
    optix_check( optixModuleCreate( ctx.impl().context, &module_options, &pipeline_options,
                                    reinterpret_cast<const char*>( ir.data ), ir.size, log, &log_size, &p.module ),
                 "optixModuleCreate" );

    OptixProgramGroupOptions group_options = {};
    {
        OptixProgramGroupDesc desc    = {};
        desc.kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc.raygen.module            = p.module;
        desc.raygen.entryFunctionName = "__raygen__rknn";
        log_size                      = sizeof log;
        optix_check( optixProgramGroupCreate( ctx.impl().context, &desc, 1, &group_options, log, &log_size, &p.raygen ),
                     "optixProgramGroupCreate raygen" );
    }
    {
        OptixProgramGroupDesc desc  = {};
        desc.kind                   = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc.miss.module            = p.module;
        desc.miss.entryFunctionName = "__miss__rknn";
        log_size                    = sizeof log;
        optix_check( optixProgramGroupCreate( ctx.impl().context, &desc, 1, &group_options, log, &log_size, &p.miss ),
                     "optixProgramGroupCreate miss" );
    }
    {
        OptixProgramGroupDesc desc        = {};
        desc.kind                         = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc.hitgroup.moduleAH            = p.module;
        desc.hitgroup.entryFunctionNameAH = "__anyhit__rknn";
        log_size                          = sizeof log;
        optix_check( optixProgramGroupCreate( ctx.impl().context, &desc, 1, &group_options, log, &log_size, &p.hitgroup ),
                     "optixProgramGroupCreate hitgroup" );
    }

    OptixProgramGroup        groups[]     = { p.raygen, p.miss, p.hitgroup };
    OptixPipelineLinkOptions link_options = {};
    link_options.maxTraceDepth            = 1;
    log_size                              = sizeof log;
    optix_check( optixPipelineCreate( ctx.impl().context, &pipeline_options, &link_options, groups, 3, log, &log_size,
                                      &p.pipeline ),
                 "optixPipelineCreate" );
    OptixStackSizes stack_sizes = {};
    for( OptixProgramGroup g : groups )
        optix_check( optixUtilAccumulateStackSizes( g, &stack_sizes, p.pipeline ), "optixUtilAccumulateStackSizes" );
    uint32_t dss_traversal, dss_state, css;
    optix_check( optixUtilComputeStackSizes( &stack_sizes, 1, 0, 0, &dss_traversal, &dss_state, &css ),
                 "optixUtilComputeStackSizes" );
    optix_check( optixPipelineSetStackSize( p.pipeline, dss_traversal, dss_state, css, 1 ),
                 "optixPipelineSetStackSize" );
    return p;
}

void destroy_pipeline( OptixPipelineParts& p )
{
    if( p.pipeline )
        optixPipelineDestroy( p.pipeline );
    if( p.hitgroup )
        optixProgramGroupDestroy( p.hitgroup );
    if( p.miss )
        optixProgramGroupDestroy( p.miss );
    if( p.raygen )
        optixProgramGroupDestroy( p.raygen );
    if( p.module )
        optixModuleDestroy( p.module );
    p = {};
}

}  // namespace rknn
