// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include "core/exact.h"
#include "core/types.h"

namespace rknn {

// TPL++ for the GPU: S_fil, the output of its filtering (prune/tplpp/
// tplpp_filter.h, on the host once per query), as bisectors, nearest
// facility first, and one squared accept radius:
//   reject: at least k bisectors have u on their pruned side (TPL's
//           candidate count, stopping at k);
//   accept: d2(u, q) within the accept radius (fewer than k facilities can
//           beat q for any user that close).
// Everything else goes to the ray or the scan, which replace TPL's
// verification of its candidates. Neither test needs the other (the
// soundness test checks each alone).
//
// Accept radius (beyond TPL++): r2 <= floor(d_k^2 / 4), derived in
// prune/sixr/sixr_device.h; prepare() reads d_k from S_fil (tplpp.cpp).
//
// Exact int64 in the doubled frame (shared/bisector_box.h, core/tolerance.h):
// |a|, |b| < 2^26 and |X|, |Y| < 2^27, so each product is one 32x32 -> 64
// multiply (a X + b Y < 2^54, c < 2^53). A user at q (X = Y = 0) is pruned
// by no bisector (c > 0) and has r2 = 0 <= accept2: always accepted.

struct TplppBisector
{
    int32_t a, b;  // f - q
    int64_t c;     // a^2 + b^2: u is strictly closer to f than to q iff a X + b Y > c
};

struct TplppQuery
{
    const TplppBisector* RKNN_RESTRICT sfil;  // host or device memory (MemSpace)
    uint32_t                           n_sfil, k;
    int64_t                            accept2;  // floor(d_k^2 / 4); INT64_MAX = everybody accepted
};

RKNN_HOSTDEV bool rejects( const TplppQuery& query, const UserRef& u )
{
    const UserToQuery g = u.geometry();
    const int32_t     X = int32_t( 2 * g.dx ), Y = int32_t( 2 * g.dy );
    uint32_t          count = 0;
    for( uint32_t i = 0; i < query.n_sfil; ++i )
    {
        const TplppBisector& l = query.sfil[i];
        if( int64_t( l.a ) * X + int64_t( l.b ) * Y > l.c && ++count >= query.k )
            return true;
    }
    return false;
}

RKNN_HOSTDEV bool accepts( const TplppQuery& query, const UserRef& u )
{
    return u.geometry().r2 <= query.accept2;
}

}  // namespace rknn
