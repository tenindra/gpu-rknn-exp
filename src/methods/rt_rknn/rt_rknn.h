// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// rt-rknn: the competitor's GPU method (Bai, Chen, Wahib, "RT-RkNN",
// PVLDB 2026), re-implemented on this project's OptiX 9 wrapper, loader,
// result path and timing protocol so the comparison differs only in the
// algorithm. Per query, as published (Algorithm 1): InfZone's pruning
// (shared/influence_zone.h, prune() only: the competitor runs only what
// its algorithm needs), one occluder per kept bisector (Definition 3.1's
// triangle, or two triangles for a nearly axis-parallel bisector so that
// the float32 pad can be derived), a BVH over them, one ray per user
// (Algorithm 2).
#include <cstdint>
#include <memory>

#include "core/timer.h"
#include "cuda/device_buffer.h"
#include "cuda/result_readback.h"
#include "methods/method.h"
#include "methods/rt_rknn/rt_rknn_params.h"
#include "optix/optix_mesh_scene.h"
#include "optix/optix_program.h"
#include "shared/influence_zone.h"

namespace rknn {

class RtRknn final : public Method
{
public:
    ~RtRknn() override;
    void       build( const Dataset& ds, const BuildOptions& options ) override;
    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override;

private:
    // A query's scene: its occluders, one height each, and their triangles,
    // one or two each.
    struct Counts
    {
        uint32_t occluders, triangles;
    };
    Counts build_occluders( Point2u q );

    const Dataset* ds_  = nullptr;
    double         pad_ = 0;  // F32: the frame grows outward and each bisector moves towards q by it
    InfluenceZone  zone_;
    // Declaration order is destruction order in reverse: everything that
    // lives in the OptiX context is declared after it.
    std::unique_ptr<OptixContext>   ctx_;
    DeviceBuffer<Point2u>           users_;  // uploaded in build(); the facilities stay on the host
    std::unique_ptr<ResultReadback> readback_;
    std::unique_ptr<OptixMeshGas>   gas_;
    std::unique_ptr<OptixProgram>   program_;
    // The occluders' data, one entry per triangle at its primitive index:
    // pinned staging filled with the scene, and its device copy.
    DeviceBuffer<RtRknnHit> d_hits_;
    RtRknnHit*              h_hits_ = nullptr;
    PhaseClock              clock_;
};

std::unique_ptr<Method> make_rt_rknn();

}  // namespace rknn
