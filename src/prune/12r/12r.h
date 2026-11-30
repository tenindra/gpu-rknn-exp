// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>

#include "index/tree.h"
#include "prune/12r/12r_device.h"
#include "prune/pruner.h"
#include "prune/region_radii.h"

namespace rknn {

// Radii are inline in TwelveRQuery (12r_device.h): upload* are no-ops.
struct TwelveRIndex
{
    const Tree*   facility_tree = nullptr;
    RegionScratch scratch;  // per-query scratch, reserved in build()
};

// The reject and accept radii of 12r_device.h, from one ordered traversal
// of the facility tree that examines about 12 k facilities
// (prune/region_radii.h).
struct TwelveR
{
    using Query = TwelveRQuery;
    using Index = TwelveRIndex;
    static constexpr const char* name = "12r";

    static Index build( const Dataset& ds, const BuildOptions& options );
    static void  upload( Index& ) {}
    static Query prepare( Index& index, Point2u q_pt, uint32_t k, MemSpace space );
    static void  upload_query( Index&, const Query& ) {}
};

}  // namespace rknn
