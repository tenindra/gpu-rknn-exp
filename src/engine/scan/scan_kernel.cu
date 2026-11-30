// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "engine/scan/scan_kernel.h"

#include "core/exact.h"
#include "cuda/check.h"
#include "prune/all_device.h"

namespace rknn {

namespace {

constexpr uint32_t kBlock = 256;

// One thread per user. With NoPruneQuery the two tests are constant false
// and fold away, leaving the plain scan (cuda-scan, the referee).
// The scan needs no branch to skip q: displaces() is a strict '<' on the
// squared distance, and q is at exactly r2.
//
// __grid_constant__ on the Query is load-bearing, not decoration. A pruner
// indexes its per-region radii with the user's region, and without the
// annotation nvcc makes the parameter addressable by copying it to local
// memory: a small Query (<= 128 bytes, such as SixrQuery) spilled to local
// memory ahead of the bounds check on every thread. The annotation says the
// parameter is read-only for the grid's lifetime, so the index reads the
// parameter bank directly (LDC with a register offset). It belongs on every
// kernel that takes a Query by value: this one and rt_prepass.cu's
// classify_kernel. Above 128 bytes nvcc already does this on its own, which
// is why SliceQuery (192 bytes) never paid the spill.
template <class Query>
__global__ void scan_kernel( const __grid_constant__ Query query, const DatasetView d, const Point2u q_pt,
                              const uint32_t k, uint32_t* RKNN_RESTRICT result_bits )
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i >= d.n_users )
        return;
    const UserRef u{ d.users, i, q_pt };
    if( rejects( query, u ) )
        return;
    if( accepts( query, u ) )
    {
        set_result_bit( result_bits, i );
        return;
    }
    const UserToQuery g     = u.geometry();
    uint32_t          count = 0;
    for( uint32_t f = 0; f < d.n_facilities; ++f )
        if( displaces( g.u, d.facilities[f], g.r2 ) && ++count >= k )
            return;
    set_result_bit( result_bits, i );
}

}  // namespace

template <class Query>
void scan_launch( const Query& query, DatasetView d, Point2u q_pt, uint32_t k, uint32_t* d_result_bits )
{
    if( d.n_users == 0 )
        return;
    const uint32_t grid = ( d.n_users + kBlock - 1 ) / kBlock;
    scan_kernel<Query><<<grid, kBlock>>>( query, d, q_pt, k, d_result_bits );
    cuda_check( cudaGetLastError(), "scan kernel launch" );
    // Not synchronised: the result readback that follows waits for it.
}

// One instantiation per Query a cuda-scan* method uses (scan_methods.cpp).
template void scan_launch<NoPruneQuery>( const NoPruneQuery&, DatasetView, Point2u, uint32_t, uint32_t* );
template void scan_launch<SixrQuery>( const SixrQuery&, DatasetView, Point2u, uint32_t, uint32_t* );
template void scan_launch<TwelveRQuery>( const TwelveRQuery&, DatasetView, Point2u, uint32_t, uint32_t* );
template void scan_launch<SliceQuery>( const SliceQuery&, DatasetView, Point2u, uint32_t, uint32_t* );
template void scan_launch<TplppQuery>( const TplppQuery&, DatasetView, Point2u, uint32_t, uint32_t* );

}  // namespace rknn
