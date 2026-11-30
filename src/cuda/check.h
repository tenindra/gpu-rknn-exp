// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace rknn {

// Every CUDA runtime call in host code goes through this: a failure is an
// exception the driver reports, never a silent wrong result.
inline void cuda_check( cudaError_t e, const char* what )
{
    if( e != cudaSuccess )
        throw std::runtime_error( std::string( what ) + ": " + cudaGetErrorString( e ) );
}

}  // namespace rknn
