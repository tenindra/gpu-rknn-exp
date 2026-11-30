// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Exact sector test for rt-infzone's any-hit program (64-bit emulation).
//
// Why this exists beside shared/zone_device.h: that header's sector search
// multiplies a user's doubled offset (below 2^27) by a polygon vertex's
// exact direction (below 2^80) in `__int128`. nvcc accepts `__int128` in
// CUDA device code but `nvcc --optix-ir` rejects it outright ("a 128-bit
// integer, which is not supported in device code", checked with
// CUDA 13.0), so an OptiX module cannot use it. The products still have to
// be exact -- a sector boundary decided wrongly decides containment wrongly
// at a reflex vertex -- so the 128-bit arithmetic is emulated here in
// 64-bit pieces. tests/test_zone_cross.cpp checks this against the
// `__int128` form.
//
// Only the SIGN of a cross product is ever needed, so everything is done
// in sign and magnitude: no two's-complement 128-bit add is required.
#include <cstdint>

#include "core/types.h"
#include "shared/zone_types.h"

namespace rknn {

struct ZoneU128
{
    uint64_t hi, lo;
};

RKNN_HOSTDEV uint64_t zone_mulhi( uint64_t a, uint64_t b )
{
#if defined( __CUDA_ARCH__ )
    return __umul64hi( a, b );
#else
    return uint64_t( ( __uint128_t( a ) * b ) >> 64 );
#endif
}

// |v| of the signed 128-bit value (hi, lo); *neg is its sign.
RKNN_HOSTDEV ZoneU128 zone_abs128( int64_t hi, uint64_t lo, uint32_t* neg )
{
    if( hi < 0 )
    {
        *neg              = 1;
        const uint64_t nl = ~lo + 1;
        return { ~uint64_t( hi ) + ( nl == 0 ? 1u : 0u ), nl };
    }
    *neg = 0;
    return { uint64_t( hi ), lo };
}

// a * v, with a below 2^27 and |v| below 2^80: the product is below 2^107
// and cannot carry out of 128 bits.
RKNN_HOSTDEV ZoneU128 zone_mul_small( uint64_t a, ZoneU128 v )
{
    return { zone_mulhi( a, v.lo ) + a * v.hi, a * v.lo };
}

RKNN_HOSTDEV int zone_cmp128( ZoneU128 x, ZoneU128 y )
{
    if( x.hi != y.hi )
        return x.hi < y.hi ? -1 : 1;
    if( x.lo != y.lo )
        return x.lo < y.lo ? -1 : 1;
    return 0;
}

// sign of A * Yv - B * Xv, exactly. A, B are a user's doubled offsets
// (below 2^27); (Xv, Yv) is a polygon vertex's exact direction (below
// 2^80), each given as a signed 128-bit hi/lo pair.
RKNN_HOSTDEV int zone_cross_sign( int64_t A, int64_t B, int64_t xhi, uint64_t xlo, int64_t yhi, uint64_t ylo )
{
    uint32_t       nx, ny;
    const ZoneU128 mx = zone_abs128( xhi, xlo, &nx );
    const ZoneU128 my = zone_abs128( yhi, ylo, &ny );
    const uint64_t a = A < 0 ? uint64_t( -A ) : uint64_t( A ), b = B < 0 ? uint64_t( -B ) : uint64_t( B );
    const ZoneU128 m1 = zone_mul_small( a, my );  // |A * Yv|
    const ZoneU128 m2 = zone_mul_small( b, mx );  // |B * Xv|
    const uint32_t z1 = ( m1.hi | m1.lo ) == 0, z2 = ( m2.hi | m2.lo ) == 0;
    const int      s1 = z1 ? 0 : ( ( ( A < 0 ) ^ ( ny != 0 ) ) ? -1 : 1 );
    const int      s2 = z2 ? 0 : ( ( ( B < 0 ) ^ ( nx != 0 ) ) ? -1 : 1 );
    if( s1 != s2 )
        return s1 > s2 ? 1 : -1;
    if( s1 == 0 )
        return 0;
    const int c = zone_cmp128( m1, m2 );
    return s1 > 0 ? c : -c;
}

// "The direction comes before vertex v", the predicate zone_sector's
// binary search uses: the upper half (Y > 0, or Y == 0 and X > 0) before
// the lower, and within a half by the cross product.
RKNN_HOSTDEV bool zone_before( const ZoneEdge& e, uint32_t lower, int64_t X, int64_t Y )
{
    return lower != e.lower ? lower < e.lower : zone_cross_sign( X, Y, e.xhi, e.xlo, e.yhi, e.ylo ) > 0;
}

// Is the direction (X, Y) in sector i, the angular range from polygon
// vertex i to vertex i + 1? Exactly zone_sector(...) == i, without the
// search: sector i is the directions at or after vertex i and before
// vertex i + 1, and the last sector also takes everything before vertex 0
// (zone_sector returns n - 1 when every vertex is after the direction).
RKNN_HOSTDEV bool zone_in_sector( const ZoneEdge* RKNN_RESTRICT edges, uint32_t n, uint32_t i, int64_t X, int64_t Y )
{
    const uint32_t lower = Y < 0 || ( Y == 0 && X < 0 );
    if( i + 1 == n )
        return !zone_before( edges[n - 1], lower, X, Y ) || zone_before( edges[0], lower, X, Y );
    return !zone_before( edges[i], lower, X, Y ) && zone_before( edges[i + 1], lower, X, Y );
}

}  // namespace rknn
