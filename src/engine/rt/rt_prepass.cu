// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "engine/rt/rt_prepass.h"

#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include "core/exact.h"
#include "cuda/check.h"
#include "cuda/device_buffer.h"
#include "prune/all_device.h"

namespace rknn {

namespace {

constexpr uint32_t kBlock = 256;

// Per user: rejected -> nothing; accepted -> result bit; else a candidate.
// __grid_constant__: see engine/scan/scan_kernel.cu.
template <class Query>
__global__ void classify_kernel( const __grid_constant__ Query query, const DatasetView d, const Point2u q_pt,
                                 uint32_t* RKNN_RESTRICT result_bits, uint8_t* RKNN_RESTRICT flags )
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i >= d.n_users )
        return;
    const UserRef u{ d.users, i, q_pt };
    uint8_t       candidate = 0;
    if( !rejects( query, u ) )
    {
        if( accepts( query, u ) )
            set_result_bit( result_bits, i );
        else
            candidate = 1;
    }
    flags[i] = candidate;
}

}  // namespace

struct Prepass::Impl
{
    uint32_t              n_users;
    DeviceBuffer<uint8_t> flags;
    DeviceBuffer<uint8_t> temp;
    DeviceBuffer<uint32_t> d_count;

    explicit Impl( uint32_t n ) : n_users( n ), flags( n ), d_count( 1 )
    {
        size_t temp_bytes = 0;
        cuda_check( cub::DeviceSelect::Flagged( nullptr, temp_bytes, thrust::counting_iterator<uint32_t>( 0 ),
                                                flags.data(), static_cast<uint32_t*>( nullptr ), d_count.data(),
                                                int( n ) ),
                    "cub::DeviceSelect::Flagged (size)" );
        temp = DeviceBuffer<uint8_t>( temp_bytes );
    }
};

Prepass::Prepass( uint32_t n_users ) : impl_( std::make_unique<Impl>( n_users ) ) {}
Prepass::~Prepass() = default;

template <class Query>
const uint32_t* Prepass::run( const Query& query, DatasetView d, Point2u q_pt, uint32_t* d_result_bits,
                              uint32_t* d_candidates )
{
    Impl& p = *impl_;
    if( p.n_users == 0 )
    {
        cuda_check( cudaMemsetAsync( p.d_count.data(), 0, sizeof( uint32_t ) ), "candidate count clear" );
        return p.d_count.data();
    }
    classify_kernel<Query><<<( p.n_users + kBlock - 1 ) / kBlock, kBlock>>>( query, d, q_pt, d_result_bits,
                                                                              p.flags.data() );
    cuda_check( cudaGetLastError(), "pre-pass classify launch" );
    size_t temp_bytes = p.temp.size();
    cuda_check( cub::DeviceSelect::Flagged( p.temp.data(), temp_bytes, thrust::counting_iterator<uint32_t>( 0 ),
                                            p.flags.data(), d_candidates, p.d_count.data(), int( p.n_users ) ),
                "cub::DeviceSelect::Flagged" );
    return p.d_count.data();
}

// Instantiated for rt-cone-slice-cudapre (rt_methods.cpp).
template const uint32_t* Prepass::run<SliceQuery>( const SliceQuery&, DatasetView, Point2u, uint32_t*, uint32_t* );

}  // namespace rknn
