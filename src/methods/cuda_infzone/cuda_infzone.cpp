// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// InfZone (ICDE 2011), bichromatic: the pruning phase (Algorithm 1,
// shared/influence_zone.h) on the host, the containment phase (Section IV-A)
// as one CUDA kernel over every user (cuda_infzone_kernel.cu) running
// shared/zone_device.h's test, the same code cpu-infzone runs on the host.
#include "methods/cuda_infzone/cuda_infzone.h"

#include <algorithm>
#include <stdexcept>

namespace rknn {

CudaInfzone::~CudaInfzone()
{
    if( h_polygon_ )
        cudaFreeHost( h_polygon_ );
}

void CudaInfzone::build( const Dataset& ds, const BuildOptions& options )
{
    ds_ = &ds;
    zone_.reserve( ds.facility_tree );
    data_     = std::make_unique<DeviceDataset>( ds );
    readback_ = std::make_unique<ResultReadback>( uint32_t( ds.users.size() ) );
    clock_    = PhaseClock( options.phases );
}

// Before this query's first device call, so the frees' implicit wait finds
// the device idle (the previous query ended in a readback).
void CudaInfzone::grow( uint32_t n )
{
    if( n <= capacity_ )
        return;
    capacity_  = uint32_t( zone_.edges.capacity() );
    d_polygon_ = DeviceBuffer<ZoneEdge>( capacity_ );
    if( h_polygon_ )
        cudaFreeHost( h_polygon_ );
    h_polygon_ = nullptr;
    cuda_check( cudaHostAlloc( reinterpret_cast<void**>( &h_polygon_ ), capacity_ * sizeof( ZoneEdge ),
                               cudaHostAllocDefault ),
                "cudaHostAlloc cuda-infzone polygon" );
}

ResultView CudaInfzone::query( uint32_t q, uint32_t k, PhaseTimes& t )
{
    clock_.start();
    zone_.build( ds_->frame, ds_->facility_tree, ds_->facilities[q], k );
    clock_.lap( t.filter );

    ZoneView       z = zone_.view();
    const uint32_t n = z.n;
    // The zone always holds q and is closed by the frame, so its polygon
    // has at least three vertices.
    if( n == 0 )
        throw std::runtime_error( "cuda-infzone: empty polygon" );
    grow( n );
    // The polygon goes up through the pinned staging copy asynchronously, so
    // nothing here waits for the device.
    std::copy( z.edges, z.edges + n, h_polygon_ );
    z.edges = d_polygon_.data();
    cuda_check( cudaMemcpyAsync( d_polygon_.data(), h_polygon_, n * sizeof( ZoneEdge ), cudaMemcpyHostToDevice, nullptr ),
                "cudaMemcpyAsync cuda-infzone polygon" );
    readback_->clear_device();
    cuda_infzone_launch( data_->view(), z, readback_->device_bits() );
    const ResultView result = readback_->fetch();
    clock_.lap( t.verify );
    return result;
}

std::unique_ptr<Method> make_cuda_infzone()
{
    return std::make_unique<CudaInfzone>();
}

}  // namespace rknn
