// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "optix/optix_context.h"

// The OptiX function table is a single global per executable. This is the
// ONE translation unit that defines it; no other file may include
// optix_function_table_definition.h.
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <cuda_runtime.h>

#include <cstdio>

#include "cuda/check.h"
#include "optix/optix_context_impl.h"
#include "optix/optix_pipeline.h"

namespace rknn {

namespace {

// Errors and warnings only (levels 1 and 2); OptiX's info and print
// levels are noise for a benchmark.
void log_callback( unsigned int level, const char* tag, const char* message, void* )
{
    if( level <= 2 )
        std::fprintf( stderr, "[optix][%s] %s\n", tag, message );
}

}  // namespace

OptixContext::OptixContext() : impl_( std::make_unique<Impl>() )
{
    cuda_check( cudaFree( nullptr ), "cudaFree(0)" );  // make sure a CUDA context exists
    optix_check( optixInit(), "optixInit" );
    OptixDeviceContextOptions options = {};
    options.logCallbackFunction        = &log_callback;
    options.logCallbackLevel           = 2;
    optix_check( optixDeviceContextCreate( nullptr, &options, &impl_->context ), "optixDeviceContextCreate" );
}

OptixContext::~OptixContext()
{
    if( impl_->context )
        optixDeviceContextDestroy( impl_->context );
}

}  // namespace rknn
