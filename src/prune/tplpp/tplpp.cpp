// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "prune/tplpp/tplpp.h"

#include "cuda/check.h"

namespace rknn {

namespace {

// S_fil in TplppQuery's form: a and b are coordinate differences, so they
// fit int32.
void pack( const TplppFilter<false>& f, TplppBisector* sfil )
{
    for( size_t i = 0; i < f.sfil.size(); ++i )
        sfil[i] = { int32_t( f.sfil[i].a ), int32_t( f.sfil[i].b ), f.sfil[i].c };
}

}  // namespace

Tplpp::Index Tplpp::build( const Dataset& ds, const BuildOptions& )
{
    TplppIndex index;
    index.ds = &ds;
    index.filter.reserve( ds.facility_tree );
    index.sfil.resize( ds.facilities.size() );
    return index;
}

void Tplpp::upload( Index& index )
{
    const size_t   n = index.ds->facilities.size();
    TplppBisector* h = nullptr;
    cuda_check( cudaHostAlloc( reinterpret_cast<void**>( &h ), n * sizeof( TplppBisector ), cudaHostAllocDefault ),
                "cudaHostAlloc TPL++ staging" );
    index.h_sfil.reset( h );
    index.d_sfil = DeviceBuffer<TplppBisector>( n );
}

// The accept radius needs d_k^2, q's k-th nearest facility, and S_fil's
// k-th member is that facility: Algorithm 1 counts each member of S_fil at
// most once, so the filter skips no node before S_fil holds k, and until
// then it is a plain best-first walk, which reaches facilities in order of
// distance (those at q's location excluded, as they are from d_k). With
// fewer than k in S_fil the filter skipped nothing, so fewer than k
// facilities can beat q for anyone.
Tplpp::Query Tplpp::prepare( Index& index, Point2u q_pt, uint32_t k, MemSpace space )
{
    TplppFilter<false>& f = index.filter;
    f.run( index.ds->facility_tree, q_pt, k );

    TplppQuery query;
    query.n_sfil  = uint32_t( f.sfil.size() );
    query.k       = k;
    query.accept2 = f.sfil.size() >= k ? f.sfil[k - 1].c / 4 : INT64_MAX;  // c = d_k^2
    if( space == MemSpace::Device )
    {
        // The staging is free to overwrite: the previous query's copy
        // finished before its result was read back.
        pack( f, index.h_sfil.get() );
        query.sfil = index.d_sfil.data();
    }
    else
    {
        pack( f, index.sfil.data() );
        query.sfil = index.sfil.data();
    }
    return query;
}

void Tplpp::upload_query( Index& index, const Query& query )
{
    // Enqueued ahead of the engine's launch on the same stream; nothing
    // here waits for the device.
    cuda_check( cudaMemcpyAsync( index.d_sfil.data(), index.h_sfil.get(), query.n_sfil * sizeof( TplppBisector ),
                                 cudaMemcpyHostToDevice, nullptr ),
                "cudaMemcpyAsync TPL++ query" );
}

}  // namespace rknn
