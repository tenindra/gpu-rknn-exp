// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// The referee checked against the CPU scan, on every q at test::test_ks's k.
// Usage: test_scan_cuda <dir of small .rtree files>  (see test::rtree_pairs)
// Exits 77 (CTest: skipped) when no test data is found.
#include <cstdio>
#include <filesystem>
#include <string>

#include "cpu_scan.h"
#include "index/rtree_file.h"
#include "engine/scan/scan_methods.h"

using namespace rknn;

int main( int argc, char** argv )
{
    if( argc < 2 || !std::filesystem::is_directory( argv[1] ) )
        return 77;
    const uint32_t last_k = 8;

    int n_datasets = 0, failures = 0;
    for( const auto& [fac, usr] : test::rtree_pairs( argv[1] ) )
    {
        const Dataset ds = make_dataset( read_rtree_file( fac ), read_rtree_file( usr ) );
        ++n_datasets;
        auto referee = make_cuda_scan();
        referee->build( ds, BuildOptions{} );
        for( uint32_t q = 0; q < ds.facilities.size(); ++q )
        {
            for( const uint32_t k : test::test_ks( last_k, ds.facilities.size(), q ) )
            {
                PhaseTimes       t;
                const ResultView got   = referee->query( q, k, t );
                const auto       truth = test::cpu_scan_bits( ds, q, k );
                const ResultView want{ truth.data(), uint32_t( ds.users.size() ) };
                const ResultDiff diff  = result_diff( got, want, 5 );
                if( !diff.identical() && failures++ < 10 )
                    std::printf( "%s + %s q=%u k=%u: %llu missed, %llu extra\n", ds.facilities_name.c_str(),
                                 ds.users_name.c_str(), q, k,
                                 (unsigned long long)diff.missed, (unsigned long long)diff.extra );
            }
        }
    }
    if( n_datasets == 0 )
        return 77;
    return failures ? 1 : 0;
}
