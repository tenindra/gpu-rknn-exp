// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// RT-RkNN (PVLDB 2026) on the shared infrastructure (overview in rt_rknn.h;
// occluder geometry in build_occluders(); payloads/weights in
// rt_rknn_params.h). Nothing is cached across queries beyond the reusable
// buffers (users uploaded in build(); staging and GAS sized once).
//
// Counting relies on two OptiX behaviours (optix/optix_program.cpp,
// optix/optix_mesh_scene.h): the REQUIRE_SINGLE_ANYHIT_CALL flag reports
// each triangle at most once per ray, and the built-in intersector's
// shared-edge tie-break, which no flag controls (tested on OptiX 9.0),
// gives a ray on a split occluder's shared diagonal exactly one of its two
// triangles; so each facility is counted at most once. A ray on the pushed
// bisector lies strictly on q's side of the true bisector, so a miss and
// an any-hit reject both add 0.
// Each occluder triangle carries its merged-location weight in hits[]; the
// four frame lines get no occluder.
//
// Phases (--phases, methods/method.h): filter = zone_.prune() on the host;
// verify = occluder construction, uploads, BVH build, launch and blocking
// readback.
#include "methods/rt_rknn/rt_rknn.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "core/tolerance.h"

namespace rknn {

namespace {

struct Corner
{
    float x, y;
};

// How far beyond the far edges, in padded extents, Definition 3.1's
// crossings may lie before an occluder is the trapezoid (build_occluders).
// The pad is derived for the corners this allows, and growing it admits
// only hits the any-hit's exact test rejects, while a smaller reach makes
// more occluders two triangles. At 16, only a bisector less steep than
// H' / (16 W') against the frame's x axis, or W' / (16 H') against its y
// axis, can be a trapezoid.
constexpr double kFarExtents = 16;

}  // namespace

RtRknn::~RtRknn()
{
    if( h_hits_ )
        cudaFreeHost( h_hits_ );
}

void RtRknn::build( const Dataset& ds, const BuildOptions& options )
{
    ds_ = &ds;
    zone_.reserve( ds.facility_tree );
    ctx_      = std::make_unique<OptixContext>();
    users_    = DeviceBuffer<Point2u>( ds.users );
    readback_ = std::make_unique<ResultReadback>( uint32_t( ds.users.size() ) );

    // F32 pad (core/tolerance.h, f32_pad): an occluder edge runs through two
    // rounded endpoints, shifting it by at most u(M_v)/sqrt(2) anywhere
    // between them. A ray meets an edge either on the pushed bisector, which
    // the pad keeps clear of every user strictly closer to f, or on a side of
    // the padded frame, pad beyond every user. M_o = frame.max_extent(), and
    // M_v = max((N + 1) M_o + (2 N + 1) pad, |F| + 2) for N = kFarExtents
    // (build_occluders). pad_ is the fixed point, reached in a step or two:
    // f32_pad changes only where a float32 spacing doubles.
    const double max_origin = double( ds.frame.max_extent() );
    const double max_height = double( ds.facilities.size() ) + 2;
    const double N          = kFarExtents;
    auto         max_vertex = [&]( double pad ) {
        return std::max( ( N + 1 ) * max_origin + ( 2 * N + 1 ) * pad, max_height );
    };
    pad_ = 0;
    for( double p = f32_pad( max_origin, 1 / std::sqrt( 2.0 ), max_vertex( 0 ) ); p > pad_;
         p        = f32_pad( max_origin, 1 / std::sqrt( 2.0 ), max_vertex( p ) ) )
        pad_ = p;

    // One occluder per distinct facility location at most, two triangles
    // each at most.
    const uint32_t max_triangles = 2 * std::max( uint32_t( ds.facilities.size() ), 1u );
    gas_    = std::make_unique<OptixMeshGas>( *ctx_, max_triangles );
    d_hits_ = DeviceBuffer<RtRknnHit>( max_triangles );
    cuda_check( cudaHostAlloc( reinterpret_cast<void**>( &h_hits_ ), max_triangles * sizeof( RtRknnHit ),
                               cudaHostAllocDefault ),
                "cudaHostAlloc rt-rknn hits" );
    program_ = std::make_unique<OptixProgram>( *ctx_, embedded_ir( "rt_rknn" ), sizeof( RtRknnParams ),
                                               kRtRknnPayloadValues );
    clock_   = PhaseClock( options.phases );
}

// Build occluder triangles into GAS staging and matching RtRknnHit entries.
//
// Each occluder covers every p in R' = [-pad, W + pad] x [-pad, H + pad]
// satisfying g(p) >= -2 pad |f - q|, where
//     g(p) = dist2(p, q) - dist2(p, f) = 2 (f - q) . p + |q|^2 - |f|^2
// is positive iff p is strictly closer to f. With w = (f - q) / |f - q|,
// this is the half-plane w . p >= kappa (bisector pushed towards q by pad).
//
// In reflected local coordinates (u, v) on [0, W'] x [0, H'] (W' = W +
// 2 pad, H' = H + 2 pad) so w points to +u, +v, the region is a u + b v >=
// c (a, b >= 0): (0, 0) is least and (W', H') most on f's side (Definition
// 3.1's corner). The boundary meets v = H' at u1 = (c - b H') / a and
// u = W' at v2 = (c - a W') / b, neither past (W', H'), since the boundary
// passes inside R' (below). With N = kFarExtents:
//   * Definition 3.1 triangle (W', H'), (u1, H'), (W', v2) = {a u + b v >=
//     c, u <= W', v <= H'}, which holds the region, when u1 >= -N W' and
//     v2 >= -N H'.
//   * Nearly horizontal, u1 < -N W' (c + N a W' < b H'): meets u = 0 at
//     v0 = c / b in (0, H') and u = W' at v2 in (-H'/N, H'); emitted as
//     two triangles over (0, H'), (0, v0), (W', v2), (W', H'), which is
//     {a u + b v >= c, 0 <= u <= W', v <= H'} and holds the region (any
//     portion below v = 0 lies outside R', where no ray is). Symmetric for
//     nearly vertical, v2 < -N H' (c + N b H' < a W'); includes a = 0 /
//     b = 0 rectangles.
//   * c <= 0 (all corners of R' on f's side): two triangles covering R'
//     (rounding-only; the boundary passes within pad of (f + q)/2 inside R').
// For c > 0 and N >= 1 the two trapezoids are exclusive (N a W' < b H' vs.
// N b H' < a W'), keeping every coordinate in [-N W', W'] x [-N H', H'],
// so every corner lies within (N + 1) max(W, H) + (2 N + 1) pad of the
// origin (matching build()'s pad budget). Split occluders share their
// diagonal's float32 vertices.
RtRknn::Counts RtRknn::build_occluders( Point2u q )
{
    float*       vertices = gas_->vertices();
    const double W = double( ds_->frame.extent_x() ), H = double( ds_->frame.extent_y() );
    const double Wp = W + 2 * pad_, Hp = H + 2 * pad_;
    const double qx = q.x, qy = q.y;
    const uint32_t heights = uint32_t( zone_.lines.size() ) - 4;  // one per occluder
    Counts         n{ 0, 0 };

    for( uint32_t li = 4; li < zone_.lines.size(); ++li )  // 0..3: the frame
    {
        const InfluenceZone::Line& l = zone_.lines[li];
        const Point2u              f = ds_->facilities[l.facility];
        // (a, b) = f - q and c = |f - q|^2 (shared/influence_zone.h). Every
        // term of g is an integer below 2^54, exact to within an ulp in
        // double, far inside the pad.
        const double len   = std::sqrt( double( l.c ) );
        const double wx    = double( l.a ) / len, wy = double( l.b ) / len;
        const double gc    = double( int64_t( qx * qx + qy * qy ) - int64_t( double( f.x ) * f.x + double( f.y ) * f.y ) );
        const double kappa = -gc / ( 2 * len ) - pad_;  // g(p) = -2 pad |f - q|  <=>  w . p = kappa
        // The local frame: x = x0 + sx u, y = y0 + sy v.
        const double sx = wx >= 0 ? 1 : -1, sy = wy >= 0 ? 1 : -1;
        const double x0 = wx >= 0 ? -pad_ : W + pad_, y0 = wy >= 0 ? -pad_ : H + pad_;
        const double a = std::fabs( wx ), b = std::fabs( wy ), c = kappa - wx * x0 - wy * y0;
        // Definition 3.1 distinct heights: zone_.lines are nearest-first, so
        // reversing to n..1 puts the nearest facilities' occluders highest,
        // for downward rays to hit first under front-to-back BVH traversal.
        // Heights 1..n and origin n + 1 are exact distinct
        // float32 integers for n < 2^24 (~16.7M occluders).
        const float z      = float( heights - n.occluders );
        auto        corner = [&]( double u, double v ) { return Corner{ float( x0 + sx * u ), float( y0 + sy * v ) }; };
        auto        emit   = [&]( Corner p0, Corner p1, Corner p2 ) {
            float* t = vertices + 9 * n.triangles;
            t[0] = p0.x, t[1] = p0.y, t[2] = z;
            t[3] = p1.x, t[4] = p1.y, t[5] = z;
            t[6] = p2.x, t[7] = p2.y, t[8] = z;
            h_hits_[n.triangles++] = { f, l.weight };
        };
        if( c <= 0 )
        {
            const Corner c00 = corner( 0, 0 ), c10 = corner( Wp, 0 ), c11 = corner( Wp, Hp ), c01 = corner( 0, Hp );
            emit( c00, c10, c11 );
            emit( c00, c11, c01 );
        }
        else if( c + kFarExtents * a * Wp < b * Hp )  // nearly horizontal: u1 < -N W'
        {
            const Corner top0 = corner( 0, Hp ), low0 = corner( 0, c / b ), low1 = corner( Wp, ( c - a * Wp ) / b ),
                         top1 = corner( Wp, Hp );
            emit( top0, low0, low1 );
            emit( top0, low1, top1 );
        }
        else if( c + kFarExtents * b * Hp < a * Wp )  // nearly vertical: v2 < -N H'
        {
            const Corner rgt0 = corner( Wp, 0 ), rgt1 = corner( Wp, Hp ), up = corner( ( c - b * Hp ) / a, Hp ),
                         down = corner( c / a, 0 );
            emit( rgt0, rgt1, up );
            emit( rgt0, up, down );
        }
        else if( a > 0 && b > 0 )
            emit( corner( Wp, Hp ), corner( ( c - b * Hp ) / a, Hp ), corner( Wp, ( c - a * Wp ) / b ) );
        else  // a = 0 here would put the boundary at or above v = H', outside R'
            throw std::logic_error( "rt-rknn: an occluder's bisector misses the padded frame" );
        ++n.occluders;
    }
    gas_->build( n.triangles );
    return n;
}

ResultView RtRknn::query( uint32_t q, uint32_t k, PhaseTimes& t )
{
    const Point2u q_pt = ds_->facilities[q];
    clock_.start();
    zone_.prune( ds_->frame, ds_->facility_tree, q_pt, k );
    clock_.lap( t.filter );

    // The staging is free to overwrite: the previous query's copy finished
    // before its result was read back.
    const Counts n = build_occluders( q_pt );
    cuda_check( cudaMemcpyAsync( d_hits_.data(), h_hits_, n.triangles * sizeof( RtRknnHit ), cudaMemcpyHostToDevice,
                                 nullptr ),
                "cudaMemcpyAsync rt-rknn hits" );
    RtRknnParams p{};
    p.users       = users_.data();
    p.result_bits = readback_->device_bits();
    p.hits        = d_hits_.data();
    p.traversable = gas_->traversable();
    p.q           = q_pt;
    p.k           = k;
    p.z_origin    = float( n.occluders + 1 );  // above the highest occluder
    p.tmax        = float( n.occluders + 2 );  // below the lowest (1)
    program_->set_launch_params( &p, sizeof p );
    readback_->clear_device();
    program_->launch( uint32_t( ds_->users.size() ) );
    const ResultView result = readback_->fetch();
    clock_.lap( t.verify );
    return result;
}

std::unique_ptr<Method> make_rt_rknn()
{
    return std::make_unique<RtRknn>();
}

}  // namespace rknn
