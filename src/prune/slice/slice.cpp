// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "prune/slice/slice.h"

#include <algorithm>

namespace rknn {

Slice::Index Slice::build( const Dataset& ds, const BuildOptions& )
{
    SliceIndex index;
    index.ds = &ds;
    index.filter.reserve( ds.facility_tree );
    return index;
}

// SLICE's pruning phase, then per slice r_B as the reject radius and the
// k-th smallest lower arc of the significant facilities as the accept
// radius. Capped at r_B so that it is sound on its own (the soundness test
// checks accepts() without rejects()): with fewer than k significant
// facilities nobody inside r_B has k facilities that can beat q, and
// beyond r_B the accept must not reach.
Slice::Query Slice::prepare( Index& index, Point2u q_pt, uint32_t k, MemSpace )
{
    SliceFilter<false>& f = index.filter;
    f.run( index.ds->frame, index.ds->facility_tree, q_pt, k );
    SliceQuery out;
    for( uint32_t s = 0; s < kSlices; ++s )
    {
        out.reject2[s] = f.bound2[s];
        out.accept2[s] = std::min( f.kth_lower2( s, k ), f.bound2[s] );
    }
    return out;
}

}  // namespace rknn
