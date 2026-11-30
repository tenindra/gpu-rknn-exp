// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include "prune/none/none_device.h"
#include "prune/pruner.h"

namespace rknn {

struct NoPrune
{
    using Query = NoPruneQuery;
    struct Index
    {
    };
    static constexpr const char* name = "none";

    static Index build( const Dataset&, const BuildOptions& ) { return {}; }
    static void  upload( Index& ) {}
    static Query prepare( Index&, Point2u, uint32_t, MemSpace ) { return {}; }
    static void  upload_query( Index&, const Query& ) {}
};

}  // namespace rknn
