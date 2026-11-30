// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "methods/cuda_infzone/cuda_infzone_kernel.h"

#include "cuda/check.h"

namespace rknn {

namespace {

constexpr uint32_t kBlock = 256;  // launch geometry, as scan_kernel.cu

__global__ void cuda_infzone_kernel( const Point2u* RKNN_RESTRICT users, const uint32_t n_users, const ZoneView z,
                                    uint32_t* RKNN_RESTRICT result_bits )
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i < n_users && zone_contains( z, users[i] ) )
        set_result_bit( result_bits, i );
}

}  // namespace

void cuda_infzone_launch( DatasetView d, ZoneView z, uint32_t* d_result_bits )
{
    if( d.n_users == 0 )
        return;
    const uint32_t grid = ( d.n_users + kBlock - 1 ) / kBlock;
    cuda_infzone_kernel<<<grid, kBlock>>>( d.users, d.n_users, z, d_result_bits );
    cuda_check( cudaGetLastError(), "cuda-infzone kernel launch" );
    // Not synchronised: the result readback that follows waits for it.
}

}  // namespace rknn
