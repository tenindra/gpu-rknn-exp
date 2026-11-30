// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// Every pruner's rejects/accepts, run on the host, against the CPU scan:
//   rejects => not in RkNN(q, k),  accepts => in RkNN(q, k).
// Usage: test_pruner_soundness <dir of small .rtree files>  (see test::rtree_pairs)
// Exits 77 (CTest: skipped) when no test data is found.
#include <cstdio>
#include <filesystem>
#include <string>

#include "cpu_scan.h"
#include "index/rtree_file.h"
#include "prune/12r/12r.h"
#include "prune/sixr/sixr.h"
#include "prune/slice/slice.h"
#include "prune/tplpp/tplpp.h"

using namespace rknn;

namespace {

template <class P>
int check_pruner( const Dataset& ds, uint32_t last_k )
{
    int               failures = 0;
    typename P::Index index    = P::build( ds, BuildOptions{} );
    for( uint32_t q = 0; q < ds.facilities.size(); ++q )
    {
        for( const uint32_t k : test::test_ks( last_k, ds.facilities.size(), q ) )
        {
            const auto query = P::prepare( index, ds.facilities[q], k, MemSpace::Host );
            const auto truth = test::cpu_scan_bits( ds, q, k );
            for( uint32_t i = 0; i < ds.users.size(); ++i )
            {
                const UserRef u{ ds.users.data(), i, ds.facilities[q] };
                const bool    in  = test::test_bit( truth, i );
                const bool    rej = rejects( query, u ) && in;
                const bool    acc = accepts( query, u ) && !in;
                if( ( rej || acc ) && failures++ < 10 )
                    std::printf( "  %-12s UNSOUND %s q=%u k=%u user=%u\n", P::name,
                                 rej ? "reject" : "accept", q, k, i );
            }
        }
    }
    std::printf( "  %-12s %s\n", P::name, failures ? "FAILED" : "ok" );
    return failures;
}

}  // namespace

int main( int argc, char** argv )
{
    if( argc < 2 || !std::filesystem::is_directory( argv[1] ) )
        return 77;
    const uint32_t last_k = 8;

    int n_datasets = 0, failures = 0;
    for( const auto& [fac, usr] : test::rtree_pairs( argv[1] ) )
    {
        const Dataset ds = make_dataset( read_rtree_file( fac ), read_rtree_file( usr ) );
        std::printf( "%s + %s\n", ds.facilities_name.c_str(), ds.users_name.c_str() );
        ++n_datasets;
        failures += check_pruner<Sixr>( ds, last_k );
        failures += check_pruner<Slice>( ds, last_k );
        failures += check_pruner<TwelveR>( ds, last_k );
        failures += check_pruner<Tplpp>( ds, last_k );
    }
    if( n_datasets == 0 )
        return 77;
    return failures ? 1 : 0;
}
