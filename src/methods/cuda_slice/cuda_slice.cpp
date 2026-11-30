// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// SLICE (ICDE 2014), bichromatic: the pruning phase (Algorithms 1 and 2,
// prune/slice/slice_filter.h) on the host, its verification (Algorithm 3)
// as one CUDA kernel over every user (cuda_slice_kernel.cu). The host part
// runs cpu-slice's prune phase and packs the sorted sigLists into pinned
// staging for the kernel.
#include "methods/cuda_slice/cuda_slice.h"

#include <algorithm>

namespace rknn {

CudaSlice::~CudaSlice()
{
    if( h_sig_ )
        cudaFreeHost( h_sig_ );
}

void CudaSlice::build( const Dataset& ds, const BuildOptions& options )
{
    ds_ = &ds;
    filter_.reserve( ds.facility_tree );
    data_     = std::make_unique<DeviceDataset>( ds );
    readback_ = std::make_unique<ResultReadback>( uint32_t( ds.users.size() ) );
    const size_t capacity = size_t( kSlices ) * ds.facilities.size();
    d_sig_                = DeviceBuffer<SliceSigEntry>( capacity );
    cuda_check( cudaHostAlloc( reinterpret_cast<void**>( &h_sig_ ), std::max<size_t>( capacity, 1 ) * sizeof( SliceSigEntry ),
                               cudaHostAllocDefault ),
                "cudaHostAlloc cuda-slice sigLists" );
    clock_ = PhaseClock( options.phases );
}

ResultView CudaSlice::query( uint32_t q, uint32_t k, PhaseTimes& t )
{
    const Point2u q_pt = ds_->facilities[q];
    clock_.start();
    filter_.run( ds_->frame, ds_->facility_tree, q_pt, k );
    SliceVerifyView v;
    v.q      = q_pt;
    v.k      = k;
    uint32_t n = 0;
    for( uint32_t s = 0; s < kSlices; ++s )
    {
        v.bound2[s]     = filter_.bound2[s];
        v.first[s]      = n;
        v.kth_lower2[s] = pack_slice_sig( filter_.sig[s], filter_.bound2[s], q_pt, k, h_sig_ + n );
        n += uint32_t( filter_.sig[s].size() );
    }
    v.first[kSlices] = n;
    v.entries        = d_sig_.data();
    clock_.lap( t.filter );

    // Upload through the pinned staging asynchronously; nothing here waits
    // for the device.
    if( n )
        cuda_check( cudaMemcpyAsync( d_sig_.data(), h_sig_, n * sizeof( SliceSigEntry ), cudaMemcpyHostToDevice, nullptr ),
                    "cudaMemcpyAsync cuda-slice sigLists" );
    readback_->clear_device();
    cuda_slice_launch( data_->view(), v, readback_->device_bits() );
    const ResultView result = readback_->fetch();
    clock_.lap( t.verify );
    return result;
}

std::unique_ptr<Method> make_cuda_slice()
{
    return std::make_unique<CudaSlice>();
}

}  // namespace rknn
