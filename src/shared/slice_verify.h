// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// SLICE's per-user verification scan (Yang, Cheema, Lin, Zhang, ICDE 2014,
// Algorithm 3, isRkNN) in the one form host and device code share: g++,
// nvcc and OptiX IR compile it (<cstdint> and core/types.h
// only). cpu-slice runs it on the host over a leaf's straddling
// facilities with the count its walk inherited; cuda-slice runs it in a
// CUDA kernel over a slice's whole list from zero. The lists are packed by
// pack_slice_sig (prune/slice/slice_filter.h) from the filter's sigLists.
//
// Coordinates are doubled and relative to q (X = 2 (x - qx)), so a
// facility's bisector with q is a X + b Y = c with (a, b) = f - q and
// c = a^2 + b^2, and a user is strictly closer to f than to q iff
// a X + b Y > c: |a|, |b| < 2^26, |X|, |Y| < 2^27, products below 2^54,
// exact in int64 with the strict tie rule.
#include <cstdint>

#include "core/types.h"

namespace rknn {

// A significant facility of one slice: its lower arc, squared, and its
// bisector with q. 32 bytes; only int64 fields, so host and device lay it
// out alike.
struct SliceSigEntry
{
    int64_t lower2, a, b, c;
};

// The scan over n entries in ascending lower-arc order for a user at
// squared distance r2 from q and doubled offset (X, Y), with `count`
// facilities already known to be strictly closer than q: an answer unless
// k facilities are strictly closer. A facility whose lower arc reaches the
// user cannot prune it (Lemma 2), nor can any after it, so the scan stops
// there; otherwise each facility is tested by its bisector and the k-th
// closer one rejects the user.
RKNN_HOSTDEV bool slice_scan( const SliceSigEntry* RKNN_RESTRICT entries, uint32_t n, int64_t r2, int64_t X,
                              int64_t Y, uint32_t k, uint32_t count )
{
    if( count >= k )
        return false;
    for( uint32_t j = 0; j < n; ++j )
    {
        const SliceSigEntry& e = entries[j];
        if( r2 <= e.lower2 )
            return true;
        if( e.a * X + e.b * Y > e.c && ++count >= k )
            return false;
    }
    return true;
}

}  // namespace rknn
