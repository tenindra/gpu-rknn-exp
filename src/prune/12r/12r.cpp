// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "prune/12r/12r.h"

namespace rknn {

namespace {

constexpr uint32_t kRegions = 12;
static_assert( kRegions == kSlices, "the regions are slice_of's" );
static_assert( kRegions <= kMaxRegions, "region scratch too small for 12 regions" );

}  // namespace

TwelveR::Index TwelveR::build( const Dataset& ds, const BuildOptions& )
{
    TwelveRIndex index;
    index.facility_tree = &ds.facility_tree;
    index.scratch.reserve( ds.facility_tree );
    return index;
}

TwelveR::Query TwelveR::prepare( Index& index, Point2u q_pt, uint32_t k, MemSpace )
{
    TwelveRQuery out;
    quant_region_radii( *index.facility_tree, index.scratch, q_pt, k, kRegions, slice_of, out.reject2, out.accept2 );
    return out;
}

}  // namespace rknn
