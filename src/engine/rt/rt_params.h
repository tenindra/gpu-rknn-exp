// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Launch parameters of the cone-scene RT modules (the device-side `params`
// global; see optix/optix_program.h). Host (RtEngine) and device
// (rt_programs.h) instantiate the same template with the same query type,
// so the layouts cannot drift.
//
// Launch parameters are copied into constant memory for every launch, so
// keep this struct small: anything sized by the data (the candidate list, a
// pruner's tables) lives behind a pointer. Small fixed-size tables may sit
// inline, as Six-regions' and SLICE's radii do: a warp whose users read
// different entries serialises on the constant cache, against one upload
// less per query; measure where it matters (prune/pruner.h).
#include <cstdint>

#include "core/types.h"

namespace rknn {

// Payload registers every cone-scene module uses, declared to OptiX at
// pipeline creation (numPayloadValues) and used by rt_programs.h:
//   p0        count of displacing facilities so far
//   p1, p2    the user's exact coordinates (so the any-hit program never
//             reloads params.users)
//   p3, p4    r2 = dist2(u, q), low and high words
// Declare exactly what is used: every declared payload value is reserved
// in every program, used or not.
constexpr uint32_t kRtPayloadValues = 5;

// Rays start one unit below the ground plane and run to
// r + tmax_pad - kRayOriginZ, so a cone apex at z = 0 (a user standing on a
// facility) is strictly inside the ray interval rather than at tmin.
constexpr float kRayOriginZ = -1.0f;

template <class Query>
struct RtLaunchParams
{
    const Point2u* RKNN_RESTRICT  users;              // device, exact, current user order
    const Point2u* RKNN_RESTRICT  facilities;         // device, exact
    const uint32_t* RKNN_RESTRICT triangle_facility;  // device, ConeScene::triangle_facility
    const uint32_t* RKNN_RESTRICT candidates;         // device; candidate-list module only
    const uint32_t* RKNN_RESTRICT candidate_count;    // device, the pre-pass's count; candidate-list module only
    uint32_t*       result_bits;        // device, core/result.h layout
    uint64_t        traversable;        // cone scene GAS handle
    float           tmax_pad;           // ConeScene::tmax_pad (per dataset)
    Point2u         q_pt;
    uint32_t        k;
    Query           query;              // pruner data, MemSpace::Device (scalars + pointers)
};

}  // namespace rknn
