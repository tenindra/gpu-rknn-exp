// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "core/dataset.h"
#include "cuda/device_buffer.h"
#include "prune/pruner.h"
#include "prune/tplpp/tplpp_device.h"
#include "prune/tplpp/tplpp_filter.h"

namespace rknn {

// Per dataset: TPL++'s filter (cpu-tplpp's, tplpp_filter.h, without its
// list of skipped nodes) and room for one query's S_fil in TplppQuery's
// form, sized once for every facility (S_fil holds no more).
// MemSpace::Host fills the vector. MemSpace::Device fills a pinned staging
// buffer, which upload_query() uploads with one asynchronous copy (a copy
// from pageable memory would first wait for the stream's earlier work), as
// cuda-infzone uploads its polygon. upload() allocates the pinned and
// device buffers, so the host path needs no device.
struct TplppIndex
{
    struct PinnedFree
    {
        void operator()( TplppBisector* p ) const { cudaFreeHost( p ); }
    };

    const Dataset*                             ds = nullptr;
    TplppFilter<false>                         filter;
    std::vector<TplppBisector>                 sfil;  // MemSpace::Host prepare()
    std::unique_ptr<TplppBisector, PinnedFree> h_sfil;
    DeviceBuffer<TplppBisector>                d_sfil;
};

struct Tplpp
{
    using Query = TplppQuery;
    using Index = TplppIndex;
    static constexpr const char* name = "tplpp";

    static Index build( const Dataset& ds, const BuildOptions& options );
    static void  upload( Index& index );
    // Filter on the host, pack S_fil (into pinned staging for Device), and
    // set accept2 from its k-th member (tplpp.cpp).
    static Query prepare( Index& index, Point2u q_pt, uint32_t k, MemSpace space );
    static void  upload_query( Index& index, const Query& query );
};

}  // namespace rknn
