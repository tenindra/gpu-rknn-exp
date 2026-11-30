// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The influence zone's containment test (InfZone, ICDE 2011, Section III-C
// and Lemma 11) in the one form host and CUDA code share (<cstdint>,
// core/types.h and core/exact.h only). shared/influence_zone.h builds the
// zone on the host and packs its polygon into ZoneEdge; cpu-infzone runs
// zone_contains on the host and cuda-infzone in a CUDA kernel.
// rt-infzone traces the same polygon as a triangle fan (methods/rt_infzone)
// and cannot include this header in its OptiX module -- see below.
//
// Coordinates are doubled and relative to q (X = 2 (x - qx)), as in
// influence_zone.h. Exact throughout: the angle test's products are
// below 2^108, the side test's below 2^55 (int64).
//
// The 2^108 products are `__int128`, which nvcc accepts in CUDA device
// code but `nvcc --optix-ir` rejects outright (checked with CUDA
// 13.0). So cpu-infzone and cuda-infzone use this header, and rt-infzone,
// an OptiX module, uses the 64-bit emulation in shared/zone_device_rt.h;
// tests/test_zone_cross.cpp holds the two to the same answers.
#include <cstdint>

#include "core/exact.h"
#include "core/types.h"
#include "shared/zone_types.h"

namespace rknn {

RKNN_HOSTDEV __int128 zone_join( int64_t hi, uint64_t lo )
{
    return ( __int128( hi ) << 64 ) | lo;
}

// The sector (edge index) whose angular range holds the direction (X, Y):
// the last polygon vertex at or before it, counter-clockwise from +X,
// cyclic. Angular order: the upper half (Y > 0, or Y == 0 and X > 0) first,
// then the lower; within a half, by the cross product. Exact binary
// search; n >= 3.
RKNN_HOSTDEV uint32_t zone_sector( const ZoneEdge* RKNN_RESTRICT edges, uint32_t n, int64_t X, int64_t Y )
{
    const uint32_t lower = Y < 0 || ( Y == 0 && X < 0 );
    uint32_t       lo = 0, hi = n;
    while( lo < hi )
    {
        const uint32_t  mid = ( lo + hi ) / 2;
        const ZoneEdge& e   = edges[mid];
        bool            before;  // the direction comes before vertex mid
        if( lower != e.lower )
            before = lower < e.lower;
        else
            before = __int128( X ) * zone_join( e.yhi, e.ylo ) - __int128( Y ) * zone_join( e.xhi, e.xlo ) > 0;
        if( before )
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo == 0 ? n - 1 : lo - 1;
}

// Inside the polygon: on q's side of (or on) the edge of the point's sector.
RKNN_HOSTDEV bool zone_inside( const ZoneEdge* RKNN_RESTRICT edges, uint32_t n, int64_t X, int64_t Y )
{
    const ZoneEdge& e = edges[zone_sector( edges, n, X, Y )];
    return e.a * X + e.b * Y <= e.c;
}

// Containment: outside beyond r_max, inside within r_min (the distance from
// q to the zone's nearest bisector edge, InfluenceZone::rmin2), otherwise
// by the polygon.
RKNN_HOSTDEV bool zone_contains( const ZoneView& z, Point2u u )
{
    const int64_t dx = coord_diff( u.x, z.q.x ), dy = coord_diff( u.y, z.q.y );
    const int64_t d2 = dx * dx + dy * dy;
    if( d2 > z.rmax2_up )
        return false;
    if( d2 < z.rmin2 )
        return true;
    return zone_inside( z.edges, z.n, 2 * dx, 2 * dy );
}

}  // namespace rknn
