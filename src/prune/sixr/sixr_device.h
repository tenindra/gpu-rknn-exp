// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include "core/exact.h"
#include "core/types.h"

namespace rknn {

// Six-regions for the GPU: six 60-degree sectors around q, a squared reject
// radius per sector and one shared squared accept radius (computed in one
// facility walk: prune/sixr/sixr.h, prune/region_radii.h). Per user: sector
// lookup (exact int64 dy^2 vs. 3 dx^2; irrational sqrt(3) avoids ties) plus
// two compares, with no angles or facilities touched. A user at q (r2 = 0)
// maps to sector 3 and is always accepted (radii >= 0, d2 == 0 excluded).
//
// The reject radius is Six-regions' own filter. A facility of u's sector is
// within 60 degrees of u at q, so it beats q for every u farther from q
// than it is: every user of a sector beyond its k-th nearest facility is
// beaten k times.
//
// The accept radius is an addition to the published algorithm. A facility f
// beats q for u only if d(u,f) < d(u,q), and then d(q,f) <= d(q,u) + d(u,f)
// < 2 d(u,q). So for a user with d(u,q) at most half of d_k, q's k-th
// nearest facility overall, only facilities closer to q than d_k can beat
// q, and there are fewer than k of them. Squared and in integers: r2 <=
// floor(d_k^2 / 4), which is exact because r2 is an integer.

struct SixrQuery
{
    int64_t reject2[6];  // k-th nearest facility of the sector, squared; INT64_MAX = nobody rejected
    int64_t accept2;     // floor(d_k^2 / 4); INT64_MAX = everybody accepted
};

// Sector of the direction (dx, dy) from q: s covers angles [60s, 60(s+1))
// degrees. dx2, dy2 are the squares the caller already has. (0, 0) maps
// to sector 3 (q itself).
RKNN_HOSTDEV int sixr_sector( int64_t dx, int64_t dy, int64_t dx2, int64_t dy2 )
{
    const int64_t t3 = 3 * dx2;
    if( dy > 0 )
        return dy2 > t3 ? 1 : ( dx > 0 ? 0 : 2 );
    if( dy < 0 )
        return dy2 > t3 ? 4 : ( dx < 0 ? 3 : 5 );
    return dx > 0 ? 0 : 3;
}

RKNN_HOSTDEV bool rejects( const SixrQuery& query, const UserRef& u )
{
    const UserToQuery g = u.geometry();
    return g.r2 > query.reject2[sixr_sector( g.dx, g.dy, g.dx2, g.dy2 )];
}

RKNN_HOSTDEV bool accepts( const SixrQuery& query, const UserRef& u )
{
    return u.geometry().r2 <= query.accept2;
}

}  // namespace rknn
