// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>

#include "core/dataset.h"
#include "core/types.h"
#include "cuda/device_buffer.h"

namespace rknn {

// Exact coordinates uploaded once per process, in the Dataset's order.
class DeviceDataset
{
public:
    explicit DeviceDataset( const Dataset& ds ) : users_( ds.users ), facilities_( ds.facilities ) {}

    DatasetView view() const
    {
        return { users_.data(), facilities_.data(), uint32_t( users_.size() ),
                 uint32_t( facilities_.size() ) };
    }

private:
    DeviceBuffer<Point2u> users_;
    DeviceBuffer<Point2u> facilities_;
};

}  // namespace rknn
