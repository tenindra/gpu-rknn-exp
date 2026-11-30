// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "engine/rt/cone_scene.h"

#include "core/tolerance.h"

#include <algorithm>
#include <cmath>

namespace rknn {

namespace {

// Compile-time tessellation knobs (CMakeLists.txt; defaults 16 and 1.25).
// Ring polygon sides: fewer fit loosely (more false ray hits); more add
// triangles.
constexpr uint32_t kSegments      = RKNN_CONE_SEGMENTS;
static_assert( kSegments >= 3, "the circumscribed ring needs at least three sides" );
// Ratio of each band's top to the previous (at default 1.25, from band 3
// on each is 1.25x taller, while band 1 [0, band_base] is 4x taller than
// band 2). A triangle spans its band's z-interval, so a ray's interval
// overlaps the boxes of every facility whose band reaches it: with
// doubling, every facility from about r/2 to 2r from the user. Finer bands
// cut that traversal, measured faster for every cone method at large k,
// at 2.7-2.9x doubling's triangles.
constexpr double   kBandGrowth    = RKNN_CONE_GROWTH;
static_assert( kBandGrowth > 1.0, "the bands must grow to reach the frame diagonal" );
// Lower clamp on band_base in coordinate units (1e-5 deg for DIMACS).
// Band count ~ 1 + log_g(H / band_base) grows unbounded as band_base
// shrinks; binds only on tiny/dense sets (USA |F|=10^6 is ~2,100) and the
// smallest test set (uniform_12x12).
constexpr double   kMinBandBase   = 64;
// Cones reach 1.05 times the frame diagonal: a ray reaches at most the
// diagonal plus tmax_pad, a few float32 spacings, so the 5% is a margin
// over the pad.
constexpr double   kDiagonalScale = 1.05;

}  // namespace

ConeScene build_cone_scene( const Frame& frame, const std::vector<Point2u>& facilities )
{
    ConeScene scene;
    const double ex = double( frame.extent_x() ), ey = double( frame.extent_y() );
    const double H  = kDiagonalScale * std::sqrt( ex * ex + ey * ey );

    // First band top from facility density: the radius of a disc with one
    // facility's share of the frame's area, within which a random user
    // expects one facility. A heuristic, not a fit: it spreads the
    // facilities uniformly over the whole frame, empty area included, which
    // road and POI data are not.
    const double n_fac = double( std::max<size_t>( facilities.size(), 1 ) );
    double band_base   = std::sqrt( std::max( 1.0, ex * ey ) / ( M_PI * n_fac ) );
    band_base          = std::min( std::max( band_base, kMinBandBase ), H );

    // Band ladder: [0, bb], [bb, g bb], [g bb, g^2 bb], ... up to H, with
    // g = kBandGrowth. Bounds are shared between adjacent bands as the same
    // double, so shared ring vertices round to the same float (watertight).
    std::vector<double> band_lo, band_hi;
    for( double lo = 0.0, hi = band_base; lo < H; lo = hi, hi *= kBandGrowth )
    {
        band_lo.push_back( lo );
        band_hi.push_back( std::min( hi, H ) );
    }
    const size_t n_bands = band_lo.size();

    // Circumscribed polygon: vertices pushed out by 1/cos(pi/n).
    const double         vscale = 1.0 / std::cos( M_PI / kSegments );
    std::vector<double>  dir_x( kSegments + 1 ), dir_y( kSegments + 1 );
    for( uint32_t j = 0; j < kSegments; ++j )
    {
        const double a = 2.0 * M_PI * j / kSegments;
        dir_x[j]       = std::cos( a );
        dir_y[j]       = std::sin( a );
    }
    dir_x[kSegments] = dir_x[0];
    dir_y[kSegments] = dir_y[0];

    const size_t n_tris = facilities.size() * n_bands * kSegments * 2;
    scene.vertices.reserve( n_tris * 9 );
    scene.triangle_facility.reserve( n_tris );
    double max_vertex = 0;
    auto   emit       = [&]( double x, double y, double z ) {
        scene.vertices.push_back( float( x ) );
        scene.vertices.push_back( float( y ) );
        scene.vertices.push_back( float( z ) );
        max_vertex = std::max( { max_vertex, std::fabs( x ), std::fabs( y ), z } );
    };

    for( uint32_t f = 0; f < facilities.size(); ++f )
    {
        const double fx = facilities[f].x, fy = facilities[f].y;
        for( size_t b = 0; b < n_bands; ++b )
        {
            const double lo = band_lo[b], hi = band_hi[b];
            const double Rl = lo * vscale, Rh = hi * vscale;
            for( uint32_t j = 0; j < kSegments; ++j )
            {
                // Each vertex: one exact double expression, rounded once.
                const double x00 = fx + Rl * dir_x[j], y00 = fy + Rl * dir_y[j];
                const double x01 = fx + Rl * dir_x[j + 1], y01 = fy + Rl * dir_y[j + 1];
                const double x10 = fx + Rh * dir_x[j], y10 = fy + Rh * dir_y[j];
                const double x11 = fx + Rh * dir_x[j + 1], y11 = fy + Rh * dir_y[j + 1];
                emit( x00, y00, lo ); emit( x01, y01, lo ); emit( x11, y11, hi );
                scene.triangle_facility.push_back( f );
                emit( x00, y00, lo ); emit( x11, y11, hi ); emit( x10, y10, hi );
                scene.triangle_facility.push_back( f );
            }
        }
    }

    scene.tmax_pad = float( f32_pad( double( frame.max_extent() ), 1.21, max_vertex ) );  // 1.21: cone_scene.h
    return scene;
}

}  // namespace rknn
