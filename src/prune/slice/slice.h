// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>

#include "core/dataset.h"
#include "prune/pruner.h"
#include "prune/slice/slice_device.h"
#include "prune/slice/slice_filter.h"

namespace rknn {

// SLICE's pruning phase (slice_filter.h, shared with cpu-slice) reduced to
// two inline radii per slice (slice_device.h): upload* are no-ops.
struct SliceIndex
{
    const Dataset*                        ds = nullptr;
    SliceFilter<false> filter;  // k-heap of lower arcs, no sigList; scratch reserved in build()
};

struct Slice
{
    using Query = SliceQuery;
    using Index = SliceIndex;
    static constexpr const char* name = "slice";

    static Index build( const Dataset& ds, const BuildOptions& options );
    static void  upload( Index& ) {}
    static Query prepare( Index& index, Point2u q_pt, uint32_t k, MemSpace space );
    static void  upload_query( Index&, const Query& ) {}
};

}  // namespace rknn
