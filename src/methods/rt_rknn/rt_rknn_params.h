// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// rt-rknn's launch parameters and per-occluder data: the device-side
// `params` global of methods/rt_rknn/device/rt_rknn.cu and the array its
// any-hit reads by primitive index. Host and device share this header, so
// the layouts cannot drift. <cstdint> and core/types.h only.
#include <cstdint>

#include "core/types.h"

namespace rknn {

// Payload registers, declared to OptiX at pipeline creation, laid out as the
// cone scene's (engine/rt/rt_params.h): Algorithm 2's count (its isRkNN is
// the count below k after the trace), plus the user's exact coordinates and
// r2, so the any-hit program reloads neither params.users nor q.
//   p0      count of displacing facilities so far
//   p1, p2  the user's coordinates
//   p3, p4  r2 = dist2(u, q), low and high words
constexpr uint32_t kRtRknnPayloadValues = 5;

// One occluder triangle's data, at its primitive index in params.hits: the
// facility whose bisector it is, for the exact any-hit test, and how many
// facilities share that location (the zone merges their bisectors into one
// line).
struct RtRknnHit
{
    Point2u  facility;
    uint32_t weight;
};

struct RtRknnParams
{
    const Point2u* RKNN_RESTRICT   users;        // device, exact, current user order
    uint32_t*                      result_bits;  // device, core/result.h layout
    const RtRknnHit* RKNN_RESTRICT hits;         // device, one per triangle of this query's scene
    uint64_t                       traversable;  // this query's occluder scene (0: empty)
    Point2u                        q;
    uint32_t                       k;
    float                          z_origin;  // Definition 3.3: above every occluder
    float                          tmax;      // reaches below the lowest occluder
};

}  // namespace rknn
