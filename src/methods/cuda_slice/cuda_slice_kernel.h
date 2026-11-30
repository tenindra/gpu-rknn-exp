// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// cuda-slice's verification kernel: SLICE's Algorithm 3 (isRkNN), one thread
// per user, against the packed sigLists of prune/slice/slice_filter.h; the
// scan itself is shared/slice_verify.h's, the code cpu-slice runs. The
// published per-user loop, not cpu-slice's per-node rearrangement of it,
// which decides the same: with no user tree there are no boxes to inherit
// a count from. Compilable by g++ and nvcc.
#include <cstdint>

#include "core/exact.h"
#include "core/types.h"
#include "prune/slice/slice_device.h"
#include "shared/slice_verify.h"

namespace rknn {

// The per-query state the kernel reads. entries is a device pointer; the
// slice s's sigList, sorted by lower arc, is entries[first[s], first[s + 1]).
struct SliceVerifyView
{
    const SliceSigEntry* RKNN_RESTRICT entries;
    uint32_t                          first[kSlices + 1];
    int64_t                           bound2[kSlices];      // r_B
    int64_t                           kth_lower2[kSlices];  // INT64_MAX if fewer than k significant
    Point2u                           q;
    uint32_t                          k;
};

// Algorithm 3 for one user: outside its slice's r_B it is no answer; within
// the k-th lower arc it is; otherwise the slice's whole list is scanned
// from a count of zero.
RKNN_HOSTDEV bool slice_is_rknn( const SliceVerifyView& v, Point2u u )
{
    const UserToQuery g = user_to_query( u, v.q );
    const uint32_t    s = slice_of( g.dx, g.dy, g.dx2, g.dy2 );
    if( g.r2 > v.bound2[s] )
        return false;
    if( g.r2 <= v.kth_lower2[s] )
        return true;
    return slice_scan( v.entries + v.first[s], v.first[s + 1] - v.first[s], g.r2, 2 * g.dx, 2 * g.dy, v.k, 0 );
}

// Sets the result bit of every user Algorithm 3 accepts. Blocks of 256.
// Asynchronous: the result readback that follows waits for it.
void cuda_slice_launch( DatasetView d, const SliceVerifyView& v, uint32_t* d_result_bits );

}  // namespace rknn
