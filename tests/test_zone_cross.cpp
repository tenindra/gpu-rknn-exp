// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// The emulated 128-bit arithmetic of shared/zone_device_rt.h against the
// __int128 form shared/zone_device.h uses, which nvcc --optix-ir rejects:
//   (1) zone_cross_sign on random values of the real magnitudes;
//   (2) zone_in_sector(i) == (zone_sector(...) == i) over every sector of
//       real influence-zone polygons and many directions.
// Usage: test_zone_cross <dir of small .rtree files>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "cpu_scan.h"
#include "index/rtree_file.h"
#include "shared/influence_zone.h"
#include "shared/zone_device_rt.h"

using namespace rknn;

namespace {

int check_cross_sign()
{
    std::mt19937_64 rng( 12345 );
    int             bad = 0;
    for( int trial = 0; trial < 2000000; ++trial )
    {
        // A, B below 2^27 as doubled user offsets are; the vertex
        // direction up to 2^80, and small values too (the interesting
        // cases are near-parallel, so also draw tiny ones).
        const int64_t A = int64_t( rng() % ( 1ull << 28 ) ) - ( 1ll << 27 );
        const int64_t B = int64_t( rng() % ( 1ull << 28 ) ) - ( 1ll << 27 );
        const int     bits = 1 + int( rng() % 80 );
        auto          draw = [&]() {
            __int128 v = __int128( rng() ) << 16 | ( rng() & 0xffff );
            v >>= ( 80 - bits );
            return ( rng() & 1 ) ? -v : v;
        };
        const __int128 Xv = draw(), Yv = draw();
        const __int128 exact = __int128( A ) * Yv - __int128( B ) * Xv;
        const int      want  = exact > 0 ? 1 : ( exact < 0 ? -1 : 0 );
        const int      got   = zone_cross_sign( A, B, int64_t( Xv >> 64 ), uint64_t( Xv ), int64_t( Yv >> 64 ),
                                                uint64_t( Yv ) );
        if( want != got && bad++ < 5 )
            std::printf( "  cross_sign MISMATCH A=%lld B=%lld bits=%d: want %d got %d\n", (long long)A, (long long)B,
                         bits, want, got );
    }
    std::printf( "  zone_cross_sign  %s (2,000,000 random)\n", bad ? "FAILED" : "ok" );
    return bad;
}

// Vertex e's direction (Xv, Yv) at its smallest integer length, if that
// fits a doubled user offset (below 2^27): a user on that ray is on the
// sector boundary.
bool vertex_direction( const ZoneEdge& e, int64_t& X, int64_t& Y )
{
    const __int128    xv = zone_join( e.xhi, e.xlo ), yv = zone_join( e.yhi, e.ylo );
    unsigned __int128 g = xv < 0 ? -xv : xv, r = yv < 0 ? -yv : yv;
    while( r != 0 )
        g = std::exchange( r, g % r );
    if( g == 0 )
        return false;
    const __int128 x = xv / __int128( g ), y = yv / __int128( g ), limit = __int128( 1 ) << 27;
    if( x <= -limit || x >= limit || y <= -limit || y >= limit )
        return false;
    X = int64_t( x );
    Y = int64_t( y );
    return true;
}

int check_sectors( const Dataset& ds, uint32_t last_k )
{
    InfluenceZone zone;
    zone.reserve( ds.facility_tree );
    std::mt19937_64 rng( 999 );
    int             bad = 0;
    long            checked = 0;
    for( uint32_t q = 0; q < ds.facilities.size(); ++q )
        for( const uint32_t k : test::test_ks( last_k, ds.facilities.size(), q ) )
        {
            zone.build( ds.frame, ds.facility_tree, ds.facilities[q], k );
            const ZoneView z = zone.view();
            if( z.n < 3 )
                continue;
            // every user, plus random directions, plus each vertex's own
            // direction and those beside it (the half-open boundary is where
            // it can go wrong)
            std::vector<std::pair<int64_t, int64_t>> dirs;
            for( const Point2u& u : ds.users )
                dirs.push_back( { 2 * coord_diff( u.x, z.q.x ), 2 * coord_diff( u.y, z.q.y ) } );
            for( int r = 0; r < 100; ++r )
                dirs.push_back( { int64_t( rng() % ( 1ull << 28 ) ) - ( 1ll << 27 ),
                                  int64_t( rng() % ( 1ull << 28 ) ) - ( 1ll << 27 ) } );
            for( uint32_t i = 0; i < z.n; ++i )
            {
                int64_t X, Y;
                if( vertex_direction( z.edges[i], X, Y ) )
                    for( int64_t dx = -1; dx <= 1; ++dx )
                        for( int64_t dy = -1; dy <= 1; ++dy )
                            dirs.push_back( { X + dx, Y + dy } );
            }
            for( const auto& [X, Y] : dirs )
            {
                if( X == 0 && Y == 0 )
                    continue;
                const uint32_t want = zone_sector( z.edges, z.n, X, Y );
                for( uint32_t i = 0; i < z.n; ++i )
                {
                    const bool got = zone_in_sector( z.edges, z.n, i, X, Y );
                    ++checked;
                    if( got != ( i == want ) && bad++ < 5 )
                        std::printf( "  in_sector MISMATCH q=%u k=%u X=%lld Y=%lld i=%u want=%u got=%d\n", q, k,
                                     (long long)X, (long long)Y, i, want, int( got ) );
                }
            }
        }
    std::printf( "  zone_in_sector   %s (%ld sector tests)\n", bad ? "FAILED" : "ok", checked );
    return bad;
}

}  // namespace

int main( int argc, char** argv )
{
    if( argc < 2 )
    {
        std::printf( "usage: test_zone_cross <dir>\n" );
        return 2;
    }
    const uint32_t last_k = 5;
    if( !std::filesystem::is_directory( argv[1] ) )
        return 77;
    int fail = check_cross_sign();
    int sets = 0;
    for( const auto& [fac, usr] : test::rtree_pairs( argv[1] ) )
    {
        const Dataset ds = make_dataset( read_rtree_file( fac ), read_rtree_file( usr ) );
        std::printf( "%s + %s\n", ds.facilities_name.c_str(), ds.users_name.c_str() );
        fail += check_sectors( ds, last_k );
        ++sets;
    }
    if( sets == 0 )
    {
        std::printf( "no .rtree pairs in %s\n", argv[1] );
        return 77;
    }
    return fail ? 1 : 0;
}
