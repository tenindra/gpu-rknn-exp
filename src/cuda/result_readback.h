// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>

#include "core/result.h"
#include "cuda/check.h"

namespace rknn {

// The one result path for every GPU method: kernels and ray programs set bits
// in a device bitmask (core/result.h layout, set_result_bit in core/types.h);
// fetch() copies it into pinned host memory allocated once, up front, so no
// timed query ever allocates, zero-fills host memory, or does a pageable copy.
class ResultReadback
{
public:
    explicit ResultReadback( uint32_t n_users ) : n_users_( n_users ), words_( result_words( n_users ) )
    {
        cuda_check( cudaMalloc( reinterpret_cast<void**>( &d_bits_ ), words_ * sizeof( uint32_t ) ),
                    "cudaMalloc result bits" );
        cuda_check( cudaHostAlloc( reinterpret_cast<void**>( &h_bits_ ), words_ * sizeof( uint32_t ),
                                   cudaHostAllocDefault ),
                    "cudaHostAlloc result bits" );
    }

    ~ResultReadback()
    {
        cudaFree( d_bits_ );
        cudaFreeHost( h_bits_ );
    }

    ResultReadback( const ResultReadback& )            = delete;
    ResultReadback& operator=( const ResultReadback& ) = delete;

    uint32_t* device_bits() const { return d_bits_; }

    // Zero the device bitmask (device-side, no host traffic). Bits past
    // n_users stay zero because no kernel ever sets them. Every method
    // enqueues it after its query's uploads, just before the first kernel
    // or launch that sets bits: the launch waits for those copies, which
    // start sooner when no memset is queued ahead of them.
    void clear_device()
    {
        cuda_check( cudaMemset( d_bits_, 0, words_ * sizeof( uint32_t ) ), "cudaMemset result bits" );
    }

    // Device-to-host copy into the pinned staging buffer; synchronises.
    ResultView fetch()
    {
        cuda_check( cudaMemcpy( h_bits_, d_bits_, words_ * sizeof( uint32_t ), cudaMemcpyDeviceToHost ),
                    "cudaMemcpy result bits" );
        return { h_bits_, n_users_ };
    }

private:
    uint32_t* d_bits_  = nullptr;
    uint32_t* h_bits_  = nullptr;
    uint32_t  n_users_ = 0;
    uint32_t  words_   = 0;
};

}  // namespace rknn
