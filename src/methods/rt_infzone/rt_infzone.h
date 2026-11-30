// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// rt-infzone: InfZone (ICDE 2011) with its pruning phase on the host, as
// cpu-infzone and cuda-infzone build it, and its containment phase traced
// rather than searched -- the zone's sector fan.
// It is the ray-traced member of the InfZone family, the one that meets
// rt-rknn on its own ground: both trace, per query, over a scene built
// per query, and they differ in the algorithm, the zone deciding a
// user outright where RT-RkNN counts occluders per user.
#include <cstdint>
#include <memory>
#include <vector>

#include "core/timer.h"
#include "cuda/device_buffer.h"
#include "cuda/result_readback.h"
#include "methods/method.h"
#include "methods/rt_infzone/rt_infzone_params.h"
#include "optix/optix_mesh_scene.h"
#include "optix/optix_program.h"
#include "shared/influence_zone.h"

namespace rknn {

class RtInfzone final : public Method
{
public:
    ~RtInfzone() override;
    void       build( const Dataset& ds, const BuildOptions& options ) override;
    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override;

private:
    void     grow( uint32_t n );
    uint32_t build_fan( Point2u q );  // returns the extra triangles' count

    const Dataset* ds_  = nullptr;
    double         pad_ = 0;  // F32: how far every edge of a sector's piece is pushed out
    InfluenceZone  zone_;
    std::unique_ptr<OptixContext>     ctx_;
    DeviceBuffer<Point2u>             users_;  // uploaded in build(); the facilities stay on the host
    std::unique_ptr<ResultReadback>   readback_;
    // The fan's GAS, the polygon's device and pinned copies (with the extra
    // triangles' sectors right after the n edges, so one copy uploads
    // both), and the fan scratch, grown with the zone's own vectors
    // (method.h), so to their capacity: capacity_ polygon vertices, and at
    // most kMaxFanPieces triangles a sector (rt_infzone.cpp).
    std::unique_ptr<OptixMeshGas>     gas_;
    std::unique_ptr<OptixProgram>     program_;
    DeviceBuffer<ZoneEdge>            d_polygon_;
    ZoneEdge*                         h_polygon_ = nullptr;
    std::vector<double>               ox_, oy_, lens_;
    uint32_t                          capacity_  = 0;
    PhaseClock                        clock_;
};

std::unique_ptr<Method> make_rt_infzone();

}  // namespace rknn
