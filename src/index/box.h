// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// An exact integer box and its distance primitives, apart from
// index/rtree.h so that device code can use them: this header needs nothing
// beyond core/ (no standard containers), so it compiles under g++, nvcc
// and nvcc --optix-ir, as a pruner's <family>_device.h must. RTree::Box is
// this type.
#include <cstdint>

#include "core/exact.h"
#include "core/types.h"

namespace rknn {

// Exact integer bounding box, inclusive on both ends.
struct Box
{
    Point2u lo, hi;
};

// Exact squared minimum and maximum distance from a point to a box, for
// best-first traversals and count bounds. Same widening rule as core/exact.h:
// the box bounds and p are all < 2^26, so each difference fits int32.
RKNN_HOSTDEV int64_t mindist2( Point2u p, const Box& b )
{
    const int64_t dx = p.x < b.lo.x ? coord_diff( b.lo.x, p.x ) : p.x > b.hi.x ? coord_diff( p.x, b.hi.x ) : 0;
    const int64_t dy = p.y < b.lo.y ? coord_diff( b.lo.y, p.y ) : p.y > b.hi.y ? coord_diff( p.y, b.hi.y ) : 0;
    return dx * dx + dy * dy;
}

RKNN_HOSTDEV int64_t maxdist2( Point2u p, const Box& b )
{
    const int64_t dx0 = coord_diff( p.x, b.lo.x ), dx1 = coord_diff( b.hi.x, p.x );
    const int64_t dy0 = coord_diff( p.y, b.lo.y ), dy1 = coord_diff( b.hi.y, p.y );
    const int64_t dx  = dx0 > dx1 ? dx0 : dx1;  // both non-negative when p is inside;
    const int64_t dy  = dy0 > dy1 ? dy0 : dy1;  // outside, the far side wins
    return dx * dx + dy * dy;
}

RKNN_HOSTDEV bool box_contains( const Box& b, Point2u p )
{
    return p.x >= b.lo.x && p.x <= b.hi.x && p.y >= b.lo.y && p.y <= b.hi.y;
}

RKNN_HOSTDEV Box box_union( Box a, const Box& b )
{
    a.lo.x = a.lo.x < b.lo.x ? a.lo.x : b.lo.x;
    a.lo.y = a.lo.y < b.lo.y ? a.lo.y : b.lo.y;
    a.hi.x = a.hi.x > b.hi.x ? a.hi.x : b.hi.x;
    a.hi.y = a.hi.y > b.hi.y ? a.hi.y : b.hi.y;
    return a;
}

}  // namespace rknn
