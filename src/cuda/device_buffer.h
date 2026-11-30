// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <utility>
#include <vector>

#include "cuda/check.h"

namespace rknn {

// Owning device allocation of n elements of trivially copyable T. Move-only.
template <class T>
class DeviceBuffer
{
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer( std::size_t n ) : size_( n )
    {
        if( n )
            cuda_check( cudaMalloc( reinterpret_cast<void**>( &ptr_ ), n * sizeof( T ) ), "cudaMalloc" );
    }

    // Allocates and copies `host` up (synchronous; untimed setup only).
    explicit DeviceBuffer( const std::vector<T>& host ) : DeviceBuffer( host.size() )
    {
        if( size_ )
            cuda_check( cudaMemcpy( ptr_, host.data(), size_ * sizeof( T ), cudaMemcpyHostToDevice ),
                        "cudaMemcpy to device" );
    }

    ~DeviceBuffer()
    {
        if( ptr_ )
            cudaFree( ptr_ );
    }

    DeviceBuffer( DeviceBuffer&& other ) noexcept { swap( other ); }
    DeviceBuffer& operator=( DeviceBuffer&& other ) noexcept
    {
        swap( other );
        return *this;
    }
    DeviceBuffer( const DeviceBuffer& )            = delete;
    DeviceBuffer& operator=( const DeviceBuffer& ) = delete;

    T*          data() const { return ptr_; }
    std::size_t size() const { return size_; }

private:
    void swap( DeviceBuffer& other ) noexcept
    {
        std::swap( ptr_, other.ptr_ );
        std::swap( size_, other.size_ );
    }

    T*          ptr_  = nullptr;
    std::size_t size_ = 0;
};

}  // namespace rknn
