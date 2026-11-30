// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include "core/exact.h"
#include "core/types.h"

namespace rknn {

// SLICE for the GPU: the plane around q cut into 12 equal slices, and
// SLICE's filtering reduced to two squared radii per slice, so the per-user
// test is the user's slice plus two compares:
//   reject: d2(u, q) beyond the slice's reject radius (SLICE's bounding
//           arc: at least k facilities beat q for every user that far out
//           in this slice);
//   accept: d2(u, q) within the slice's accept radius (fewer than k
//           facilities can beat q for any user that close in this slice).
// No angles and no facilities are touched per user. A user coincident with
// q is always an answer (strict tie rule): it gets slice 0, r2 = 0 is never
// beyond a reject radius (radii are >= 0; facilities at q's location are
// excluded from them) and 0 <= accept2.

// SLICE has 12 slices (the paper's t; its experiments' default). The count
// keeps slice membership exact in integers: a boundary at 30 or 60 degrees
// is decided by comparing dy^2 against tan^2 dx^2 with the signs of dx and
// dy, and tan^2 of 30 and 60 degrees is 1/3 and 3. The radii travel inline
// in the launch parameters (prune/pruner.h, "Where per-query data lives").
constexpr uint32_t kSlices = 12;

struct SliceQuery
{
    int64_t reject2[kSlices];  // SLICE's bounding arc r_B per slice; INT64_MAX = nobody rejected
    int64_t accept2[kSlices];  // k-th smallest lower arc per slice, at most r_B; INT64_MAX = everybody accepted
};

// Slice of the direction (dx, dy) from q: slice s covers angles [30 s,
// 30 (s + 1)). dx2, dy2 are the squares the caller already has. By quadrant
// (its first ray, counter-clockwise: +x, +y, -x, -y), then the angle phi
// from that ray within the quadrant: tan^2 phi = a / b with a, b the
// squared offsets across and along the ray. The 30- and 60-degree
// boundaries are never hit by integer points (tan irrational). (0, 0)
// maps to slice 0 (q itself).
RKNN_HOSTDEV uint32_t slice_of( int64_t dx, int64_t dy, int64_t dx2, int64_t dy2 )
{
    uint32_t quadrant;
    int64_t  a, b;
    if( dx > 0 && dy >= 0 )
    {
        quadrant = 0;
        a        = dy2;
        b        = dx2;
    }
    else if( dx <= 0 && dy > 0 )
    {
        quadrant = 1;
        a        = dx2;
        b        = dy2;
    }
    else if( dx < 0 && dy <= 0 )
    {
        quadrant = 2;
        a        = dy2;
        b        = dx2;
    }
    else if( dx >= 0 && dy < 0 )
    {
        quadrant = 3;
        a        = dx2;
        b        = dy2;
    }
    else
        return 0;
    return quadrant * 3 + ( 3 * a < b ? 0u : a < 3 * b ? 1u : 2u );
}

RKNN_HOSTDEV bool rejects( const SliceQuery& query, const UserRef& u )
{
    const UserToQuery g = u.geometry();
    return g.r2 > query.reject2[slice_of( g.dx, g.dy, g.dx2, g.dy2 )];
}

RKNN_HOSTDEV bool accepts( const SliceQuery& query, const UserRef& u )
{
    const UserToQuery g = u.geometry();
    return g.r2 <= query.accept2[slice_of( g.dx, g.dy, g.dx2, g.dy2 )];
}

}  // namespace rknn
