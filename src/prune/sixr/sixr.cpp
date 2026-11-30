// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "prune/sixr/sixr.h"

#include <algorithm>

namespace rknn {

namespace {

constexpr uint32_t kSectors = 6;

}  // namespace

Sixr::Index Sixr::build( const Dataset& ds, const BuildOptions& )
{
    SixrIndex index;
    index.facility_tree = &ds.facility_tree;
    index.scratch.reserve( ds.facility_tree );
    return index;
}

Sixr::Query Sixr::prepare( Index& index, Point2u q_pt, uint32_t k, MemSpace )
{
    SixrQuery out;
    std::fill_n( out.reject2, kSectors, INT64_MAX );
    out.accept2     = INT64_MAX;
    uint32_t taken = 0;
    region_walk( *index.facility_tree, index.scratch, q_pt, k, kSectors, sixr_sector,
                 [&]( uint32_t s, uint32_t before_in_sector, int64_t d2 ) {
                     if( ++taken == k )  // no sector freezes before this: these are the k nearest overall
                         out.accept2 = d2 / 4;
                     if( before_in_sector + 1 == k )
                         out.reject2[s] = d2;
                 } );
    return out;
}

}  // namespace rknn
