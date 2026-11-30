// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Exact integer geometry: THE distance and tie rule of the project.
// Every method, every pruner's soundness test and the cuda-scan referee
// decide RkNN membership through these functions and nothing else.
//
// Definition used throughout: u is in RkNN(q, k) iff fewer than k facilities
// other than q are strictly closer to u than q is.
//
// Everything a method looks at BEFORE this judge (which users, nodes,
// vertices, ray lengths) is a locator; the numeric policy for locators,
// exact integers first and source-derived tolerances otherwise, is in
// core/tolerance.h.
#include "core/types.h"

namespace rknn {

// Signed difference of two coordinates. Both are < kMaxCoordinate = 2^26
// (make_point_set), so the true difference fits in int32 and every dist2 is
// < 2^53: the unsigned subtraction wraps modulo
// 2^32 and the int32 conversion recovers it exactly (modular conversion is
// what g++ and nvcc do, and what C++20 requires).
//
// Widening style is load-bearing for speed: subtract in 32 bits, THEN widen
// and square, so the compiler can prove each square is a 32x32 -> 64-bit
// multiply (one widening instruction). Widening before the subtraction
// forces a full 64x64 multiply.
RKNN_HOSTDEV int64_t coord_diff( uint32_t a, uint32_t b )
{
    return int32_t( a - b );
}

RKNN_HOSTDEV int64_t dist2( Point2u a, Point2u b )
{
    const int64_t dx = coord_diff( a.x, b.x );
    const int64_t dy = coord_diff( a.y, b.y );
    return dx * dx + dy * dy;
}

// Is facility f strictly closer to u than q is? r2 = dist2(u, q).
// Strict '<' means q itself (distance r2) never counts, so callers need no
// "skip q" branch.
RKNN_HOSTDEV bool displaces( Point2u u, Point2u f, int64_t r2 )
{
    return dist2( u, f ) < r2;
}

// A user's position relative to q, computed via UserRef::geometry() so the
// pruner test and refinement share the same differences and squares.
struct UserToQuery
{
    Point2u u;
    int64_t dx, dy;    // u - q
    int64_t dx2, dy2;  // squares
    int64_t r2;        // dist2(u, q)
};

RKNN_HOSTDEV UserToQuery user_to_query( Point2u u, Point2u q )
{
    UserToQuery g;
    g.u   = u;
    g.dx  = coord_diff( u.x, q.x );
    g.dy  = coord_diff( u.y, q.y );
    g.dx2 = g.dx * g.dx;
    g.dy2 = g.dy * g.dy;
    g.r2  = g.dx2 + g.dy2;
    return g;
}

// The user a pruner test decides: position in the user array (host or
// device, whichever the caller runs on), plus q. geometry() is pure and
// force-inlined: when both tests and the engine call it, the compiler
// computes it once. Checked on nvcc -O3 output: Six-regions via UserRef
// compiles to exactly the inline code.
struct UserRef
{
    const Point2u* RKNN_RESTRICT users;
    uint32_t                     index;
    Point2u                      q;

    RKNN_HOSTDEV UserToQuery geometry() const { return user_to_query( users[index], q ); }
};

}  // namespace rknn
