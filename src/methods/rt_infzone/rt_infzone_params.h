// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// rt-infzone's launch parameters: the device-side `params` global of
// methods/rt_infzone/device/rt_infzone.cu. Host and device share this
// header. <cstdint>, core/types.h and shared/zone_types.h only.
#include <cstdint>

#include "core/types.h"
#include "shared/zone_types.h"

namespace rknn {

// Payload registers:
//   p0  inside (0 until a hit in the user's own sector says otherwise)
//   p1, p2  the user's doubled offset from q, X and Y as int32 (both below
//           2^27, so they fit) -- the any-hit never reloads params.users.
constexpr uint32_t kRtInfzonePayloadValues = 3;

struct RtInfzoneParams
{
    const Point2u* RKNN_RESTRICT  users;        // device, exact, current user order
    uint32_t*                     result_bits;  // device, core/result.h layout
    const ZoneEdge* RKNN_RESTRICT polygon;      // device, this query's zone, angular order
    const uint32_t* RKNN_RESTRICT extra_sector; // device, the sector of fan triangle n + e
    uint64_t                      traversable;  // this query's fan
    uint32_t                      n;            // polygon vertices == sectors; fan triangle i < n is sector i's
    Point2u                       q;
    int64_t                       rmax2_up;  // >= r_max^2 (Lemma 10)
    int64_t                       rmin2;     // d2 < rmin2: within r_min (Lemma 9), in the zone
    float                         tmax;
};

}  // namespace rknn
