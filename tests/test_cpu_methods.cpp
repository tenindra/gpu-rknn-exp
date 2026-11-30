// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// Every CPU method's answers against the CPU scan on the small test
// datasets (grids among them, where bisectors are concurrent and users sit
// on zone edges): every q, at test::test_ks's k.
// Usage: test_cpu_methods <dir of small .rtree files>  (see test::rtree_pairs)
// Exits 77 (CTest: skipped) when no test data is found.
#include <cstdio>
#include <filesystem>
#include <string>

#include "cpu_scan.h"
#include "index/rtree_file.h"
#include "methods/cpu_methods.h"

using namespace rknn;

namespace {

int check_method( const MethodInfo& m, const Dataset& ds, uint32_t last_k )
{
    std::unique_ptr<Method> method = m.make();
    BuildOptions            options;
    method->build( ds, options );
    int failures = 0;
    for( uint32_t q = 0; q < ds.facilities.size(); ++q )
        for( const uint32_t k : test::test_ks( last_k, ds.facilities.size(), q ) )
        {
            PhaseTimes       phases;
            const ResultView got   = method->query( q, k, phases );
            const auto       truth = test::cpu_scan_bits( ds, q, k );
            const ResultView want{ truth.data(), uint32_t( ds.users.size() ) };
            const ResultDiff diff = result_diff( got, want, 5 );
            if( !diff.identical() && failures++ < 10 )
                std::printf( "  %-12s WRONG q=%u k=%u: %llu missed, %llu extra\n", m.name, q, k,
                             (unsigned long long)diff.missed, (unsigned long long)diff.extra );
        }
    std::printf( "  %-12s %s\n", m.name, failures ? "FAILED" : "ok" );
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
        for( const MethodInfo& m : cpu_methods() )
            failures += check_method( m, ds, last_k );
    }
    if( n_datasets == 0 )
        return 77;
    return failures ? 1 : 0;
}
