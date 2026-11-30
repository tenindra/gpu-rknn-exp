// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// cuda-infzone's containment kernel: shared/zone_device.h's zone_contains, one
// thread per user. Compilable by g++ and nvcc.
#include <cstdint>

#include "core/types.h"
#include "shared/zone_device.h"

namespace rknn {

// Sets the result bit of every user the zone contains; z.edges is a device
// pointer. Blocks of 256. Asynchronous: the result readback that follows
// waits for it.
void cuda_infzone_launch( DatasetView d, ZoneView z, uint32_t* d_result_bits );

}  // namespace rknn
