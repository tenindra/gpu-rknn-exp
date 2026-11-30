// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>

#include "index/tree.h"
#include "prune/pruner.h"
#include "prune/region_radii.h"
#include "prune/sixr/sixr_device.h"

namespace rknn {

// Radii are inline in SixrQuery (sixr_device.h): upload* are no-ops.
struct SixrIndex
{
    const Tree*   facility_tree = nullptr;
    RegionScratch scratch;  // per-query scratch, reserved in build()
};

// Per sector the k-th nearest facility is the reject radius, and a quarter
// of the k-th nearest facility's squared distance overall is the one accept
// radius (sixr_device.h).
struct Sixr
{
    using Query = SixrQuery;
    using Index = SixrIndex;
    static constexpr const char* name = "sixr";

    static Index build( const Dataset& ds, const BuildOptions& options );
    static void  upload( Index& ) {}
    static Query prepare( Index& index, Point2u q_pt, uint32_t k, MemSpace space );
    static void  upload_query( Index&, const Query& ) {}
};

}  // namespace rknn
