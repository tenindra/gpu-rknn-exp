// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// cuda-infzone: InfZone (Cheema, Lin, Zhang, Zhang, ICDE 2011), bichromatic,
// with its pruning phase on the host and its containment phase as a CUDA
// kernel over every user. The zone is shared/influence_zone.h, built exactly
// as cpu-infzone builds it; the kernel is shared/zone_device.h's containment
// test (Section III-C), the code cpu-infzone runs on the host: outside
// beyond r_max, inside within r_min, otherwise by the angle-sorted star
// polygon (Lemma 11). No verification, no count. Every user is decided
// exactly, so the answers are cpu-infzone's.
#include <cstdint>
#include <memory>

#include "core/timer.h"
#include "cuda/device_buffer.h"
#include "cuda/device_dataset.h"
#include "cuda/result_readback.h"
#include "methods/cuda_infzone/cuda_infzone_kernel.h"
#include "methods/method.h"
#include "shared/influence_zone.h"

namespace rknn {

class CudaInfzone final : public Method
{
public:
    ~CudaInfzone() override;
    void       build( const Dataset& ds, const BuildOptions& options ) override;
    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override;

private:
    void grow( uint32_t n );

    const Dataset*                  ds_ = nullptr;
    InfluenceZone                   zone_;
    std::unique_ptr<DeviceDataset>  data_;
    std::unique_ptr<ResultReadback> readback_;
    // The zone's packed polygon (InfluenceZone::edges) for the kernel,
    // refilled per query: device buffer and pinned staging, grown with the
    // zone's own vectors (method.h), so to their capacity.
    DeviceBuffer<ZoneEdge> d_polygon_;
    ZoneEdge*              h_polygon_ = nullptr;
    uint32_t               capacity_  = 0;
    PhaseClock             clock_;
};

std::unique_ptr<Method> make_cuda_infzone();

}  // namespace rknn
