// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include "core/exact.h"
#include "core/types.h"
#include "prune/slice/slice_device.h"  // slice_of: the plane cut into 12 equal regions

namespace rknn {

// 12-Region for the GPU: twelve 30-degree regions around q, and per region
// two squared radii, so the per-user test is the user's region plus two
// compares:
//   reject: d2(u, q) beyond the region's reject radius (at least k
//           facilities beat q for every user that far out in this region);
//   accept: d2(u, q) within the region's accept radius (fewer than k
//           facilities can beat q for any user that close in this region).
// No angles and no facilities are touched per user. A user coincident with
// q is always an answer: it gets region 0, r2 = 0 is never beyond a reject
// radius (all radii are >= 0, facilities at q's location are excluded from
// them) and 0 <= accept2.
//
// prepare() derives the radii from the facilities (prune/12r/12r.h,
// prune/region_radii.h). f's region offset from u's bounds the angle D at q
// between them, so no angle is evaluated. At offset 0, D is at most 30
// degrees and at +-1 at most 60, so the reject radius is the k-th smallest
// of ceil(d2/3) over the region's own facilities and d2 over those of s+-1.
// At offsets 0 and +-1, D is at least 0, at +-2 at least 30 degrees and at
// +-3 at least 60, so the accept radius is the k-th smallest of floor(d2/4)
// over s and s+-1, floor(d2/3) over s+-2 and d2 over s+-3. Beyond offset 3,
// f beats no user of the region.

struct TwelveRQuery
{
    int64_t reject2[12];  // k-th smallest reject bound per region; INT64_MAX = nobody rejected
    int64_t accept2[12];  // k-th smallest accept bound per region; INT64_MAX = everybody accepted
};

RKNN_HOSTDEV bool rejects( const TwelveRQuery& query, const UserRef& u )
{
    const UserToQuery g = u.geometry();
    return g.r2 > query.reject2[slice_of( g.dx, g.dy, g.dx2, g.dy2 )];
}

RKNN_HOSTDEV bool accepts( const TwelveRQuery& query, const UserRef& u )
{
    const UserToQuery g = u.geometry();
    return g.r2 <= query.accept2[slice_of( g.dx, g.dy, g.dx2, g.dy2 )];
}

}  // namespace rknn
