// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// CPU scan, for tests on small datasets only (O(|U| |F|) per query).
// The oracle for the cuda-scan referee and for every pruner's soundness.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "core/dataset.h"
#include "core/exact.h"
#include "core/result.h"

namespace rknn::test {

inline std::vector<uint32_t> cpu_scan_bits( const Dataset& ds, uint32_t q, uint32_t k )
{
    const uint32_t        n_users = uint32_t( ds.users.size() );
    const Point2u         q_pt    = ds.facilities[q];
    std::vector<uint32_t> bits( result_words( n_users ), 0 );
    for( uint32_t i = 0; i < n_users; ++i )
    {
        const Point2u u     = ds.users[i];
        const int64_t r2    = dist2( u, q_pt );
        uint32_t      count = 0;
        for( const Point2u& f : ds.facilities )
            if( displaces( u, f, r2 ) && ++count >= k )
                break;
        if( count < k )
            bits[i / 32] |= 1u << ( i % 32 );
    }
    return bits;
}

// The k a test runs for query q of a set of nf facilities: 1 .. last_k,
// and for the first kEdgeQueries queries also the edge where every user
// becomes an answer, nf - 1, nf and nf + 1, which every method reaches
// through its own sentinels, and one k above 2^31, past any signed 32-bit
// count. Only the first few: at k >= nf an influence zone keeps every
// facility's line, O(nf^2) vertices a query.
constexpr uint32_t kEdgeQueries = 8;

inline std::vector<uint32_t> test_ks( uint32_t last_k, size_t nf, uint32_t q )
{
    std::vector<uint32_t> ks;
    for( uint32_t k = 1; k <= last_k; ++k )
        ks.push_back( k );
    if( q < kEdgeQueries )
        for( const size_t k : { nf - 1, nf, nf + 1, ( size_t( 1 ) << 31 ) + 1 } )
            if( k > last_k )
                ks.push_back( uint32_t( k ) );
    std::sort( ks.begin(), ks.end() );
    ks.erase( std::unique( ks.begin(), ks.end() ), ks.end() );
    return ks;
}

// Every (facility .rtree, user .rtree) pair in dir from the same source, by
// the tools/datasets.py naming: <source>_fac_*.rtree with <source>_usr_*.rtree.
inline std::vector<std::pair<std::string, std::string>> rtree_pairs( const std::string& dir )
{
    std::vector<std::pair<std::string, std::string>> pairs;
    for( const auto& f : std::filesystem::directory_iterator( dir ) )
    {
        const std::string fs  = f.path().filename().string();
        const auto        fat = fs.find( "_fac_" );
        if( f.path().extension() != ".rtree" || fat == std::string::npos )
            continue;
        for( const auto& u : std::filesystem::directory_iterator( dir ) )
        {
            const std::string us  = u.path().filename().string();
            const auto        uat = us.find( "_usr_" );
            if( u.path().extension() == ".rtree" && uat != std::string::npos &&
                us.compare( 0, uat, fs, 0, fat ) == 0 && uat == fat )
                pairs.emplace_back( f.path().string(), u.path().string() );
        }
    }
    return pairs;
}

inline bool test_bit( const std::vector<uint32_t>& bits, uint32_t i )
{
    return ( bits[i / 32] >> ( i % 32 ) ) & 1u;
}

}  // namespace rknn::test
