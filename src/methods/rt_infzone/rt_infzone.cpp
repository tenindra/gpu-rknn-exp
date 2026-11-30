// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// InfZone's containment phase traced over the zone's sector fan (overview
// in rt_infzone.h; fan geometry in build_fan(); device programs in
// device/rt_infzone.cu). The padded sectors overlap, so the any-hit ignores
// hits outside the sector that holds the user exactly, and any triangle of
// that sector (a cut sector has several) decides.
//
// Phases (--phases, methods/method.h): filter = zone_.build() on the host;
// verify = fan construction, BVH build, polygon upload, launch and
// blocking readback.
#include "methods/rt_infzone/rt_infzone.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "core/tolerance.h"

namespace rknn {

namespace {

// A sector's piece is a box cut by three half-planes, and a cut of a convex
// polygon adds at most one corner: at most 7 corners, so 5 triangles.
constexpr uint32_t kMaxPieceCorners = 7;
constexpr uint32_t kMaxFanPieces    = kMaxPieceCorners - 2;

// The extra triangles' sectors follow the polygon's edges in one buffer.
static_assert( sizeof( ZoneEdge ) % alignof( uint32_t ) == 0, "rt-infzone staging alignment" );

// A convex polygon in offsets from q, counter-clockwise, cut by one
// half-plane w . p <= c at a time (Sutherland-Hodgman). Every corner it
// computes lies inside the box it started as, so no intersection is taken
// from a far point.
struct Piece
{
    double   x[kMaxPieceCorners], y[kMaxPieceCorners];
    uint32_t n = 0;

    void cut( double wx, double wy, double c )
    {
        double   cx[kMaxPieceCorners], cy[kMaxPieceCorners];
        uint32_t m   = 0;
        auto     put = [&]( double px, double py ) {
            if( m == kMaxPieceCorners )  // a cut that is not convex in floating point
                throw std::runtime_error( "rt-infzone: a sector's piece has more than 7 corners" );
            cx[m]   = px;
            cy[m++] = py;
        };
        for( uint32_t i = 0; i < n; ++i )
        {
            const uint32_t j  = i + 1 == n ? 0 : i + 1;
            const double   di = wx * x[i] + wy * y[i] - c, dj = wx * x[j] + wy * y[j] - c;
            if( di <= 0 )
                put( x[i], y[i] );
            if( ( di < 0 && dj > 0 ) || ( di > 0 && dj < 0 ) )
            {
                const double s = di / ( di - dj );
                put( x[i] + s * ( x[j] - x[i] ), y[i] + s * ( y[j] - y[i] ) );
            }
        }
        std::copy( cx, cx + m, x );
        std::copy( cy, cy + m, y );
        n = m;
    }
};

}  // namespace

RtInfzone::~RtInfzone()
{
    if( h_polygon_ )
        cudaFreeHost( h_polygon_ );
}

void RtInfzone::build( const Dataset& ds, const BuildOptions& options )
{
    ds_ = &ds;
    zone_.reserve( ds.facility_tree );
    ctx_      = std::make_unique<OptixContext>();
    users_    = DeviceBuffer<Point2u>( ds.users );
    readback_ = std::make_unique<ResultReadback>( uint32_t( ds.users.size() ) );

    // F32 pad (core/tolerance.h, f32_pad), same 1/sqrt(2) edge-endpoint
    // term as rt_rknn.cpp. build_fan() cuts every piece to the frame padded
    // by 1 + pad_, so M_o = frame.max_extent() and M_v = M_o + 1 + pad_;
    // pad_ is the fixed point, reached in a step or two.
    const double max_origin = double( ds.frame.max_extent() );
    const double reach      = max_origin + 1;
    pad_                    = 0;
    for( double p = f32_pad( max_origin, 1 / std::sqrt( 2.0 ), reach ); p > pad_;
         p        = f32_pad( max_origin, 1 / std::sqrt( 2.0 ), reach + p ) )
        pad_ = p;

    program_ = std::make_unique<OptixProgram>( *ctx_, embedded_ir( "rt_infzone" ), sizeof( RtInfzoneParams ),
                                               kRtInfzonePayloadValues );
    clock_   = PhaseClock( options.phases );
}

// Before this query's first device call, so the frees' implicit wait finds
// the device idle (the previous query ended in a readback).
void RtInfzone::grow( uint32_t n )
{
    if( n <= capacity_ )
        return;
    capacity_ = uint32_t( zone_.polygon.capacity() );
    // Up to kMaxFanPieces triangles per polygon vertex.
    gas_ = std::make_unique<OptixMeshGas>( *ctx_, kMaxFanPieces * capacity_ );
    ox_.resize( capacity_ );
    oy_.resize( capacity_ );
    lens_.resize( capacity_ );
    // The polygon, then room for the extra triangles' sectors, in ZoneEdges.
    const size_t edges =
        capacity_ + ( ( kMaxFanPieces - 1 ) * capacity_ * sizeof( uint32_t ) + sizeof( ZoneEdge ) - 1 ) / sizeof( ZoneEdge );
    d_polygon_ = DeviceBuffer<ZoneEdge>( edges );
    if( h_polygon_ )
        cudaFreeHost( h_polygon_ );
    h_polygon_ = nullptr;
    cuda_check( cudaHostAlloc( reinterpret_cast<void**>( &h_polygon_ ), edges * sizeof( ZoneEdge ), cudaHostAllocDefault ),
                "cudaHostAlloc rt-infzone polygon" );
}

uint32_t RtInfzone::build_fan( Point2u q )
{
    const uint32_t n = uint32_t( zone_.polygon.size() );
    if( n < 3 )
        throw std::runtime_error( "rt-infzone: polygon of " + std::to_string( n ) + " vertices" );
    float*       vertices = gas_->vertices();
    const double qx = q.x, qy = q.y;

    // Each polygon vertex's offset from q (in double) and its length.
    for( uint32_t i = 0; i < n; ++i )
    {
        const InfluenceZone::PolyVertex& v = zone_.polygon[i];
        const double d = double( v.D );  // (X/D, Y/D) is doubled and relative to q, D > 0
        ox_[i] = 0.5 * double( v.X ) / d;
        oy_[i] = 0.5 * double( v.Y ) / d;
        const double len = std::sqrt( ox_[i] * ox_[i] + oy_[i] * oy_[i] );
        lens_[i] = len > 0 ? len : 1.0;
    }

    // Sector i's piece is (q, v_i, v_{i+1}) with all three edge lines pushed
    // outward by pad_ (edge along its normal, spokes parallel to themselves
    // so neighbours overlap), clipped to the frame padded by 1 + pad_.
    // Without clipping, sliver or grazing-edge corners sit pad_ / sin(alpha/2)
    // away, far outside the frame where float32 is coarser than pad_ budgets.
    // Because every user lies in the frame and every sector in frame + 1,
    // clipping loses no clearance and keeps all corners inside build()'s box.
    // Almost all closed-form triangles already lie in the box; otherwise
    // Sutherland-Hodgman clips the box by the three half-planes (avoiding far
    // intersections). An m-corner piece fans from corner 0 into triangle i
    // plus m - 3 overflow triangles at n+ (shared edges are internal to one
    // sector, so hitting either triangle suffices).
    // Two simpler constructions lose users on sliver sectors. Pushing each
    // vertex out radially and swinging it sideways tilts the outer chord
    // until the tilt eats the radial pad (E q=9 k=5: inside the zone by
    // 0.27 units, outside the triangle by 0.055). Swinging the sides about
    // q by pad_ at the far vertex clears the spoke by only pad_ r / |v_i| at
    // radius r, below float32's error on a sliver near q (USA hospital
    // q=461 k=15: outside the triangle by 0.066).
    const double bx0 = -1 - pad_ - qx, bx1 = double( ds_->frame.extent_x() ) + 1 + pad_ - qx;
    const double by0 = -1 - pad_ - qy, by1 = double( ds_->frame.extent_y() ) + 1 + pad_ - qy;
    auto         emit = [&]( uint32_t tri, const Piece& p, uint32_t a, uint32_t b, uint32_t c ) {
        float*         t      = vertices + 9 * tri;
        const uint32_t abc[3] = { a, b, c };
        for( uint32_t v = 0; v < 3; ++v )
        {
            t[3 * v]     = float( qx + p.x[abc[v]] );
            t[3 * v + 1] = float( qy + p.y[abc[v]] );
            t[3 * v + 2] = 1.0f;
        }
    };
    uint32_t* const extra_sector = reinterpret_cast<uint32_t*>( h_polygon_ + n );  // after the n edges
    uint32_t        extra        = 0;
    for( uint32_t i = 0; i < n; ++i )
    {
        const uint32_t             j = ( i + 1 ) % n;
        const InfluenceZone::Line& l = zone_.lines[zone_.polygon[i].edge];
        // The edge in offsets from q: (a, b) . p = c / 2, pruned side
        // greater, so (a, b) points out of the zone. c > 0: q is at least
        // half a unit inside every line (a bisector or the padded frame).
        const double nl = std::sqrt( double( l.a ) * double( l.a ) + double( l.b ) * double( l.b ) );
        const double nx = double( l.a ) / nl, ny = double( l.b ) / nl;
        const double dist = 0.5 * double( l.c ) / nl + pad_;  // the pushed edge: n . p = dist
        // The spokes' unit directions, and the normals that point out of
        // the sector across them (spoke i moved out: n_i . p = pad_).
        const double aix = ox_[i] / lens_[i], aiy = oy_[i] / lens_[i];
        const double ajx = ox_[j] / lens_[j], ajy = oy_[j] / lens_[j];
        const double nix = aiy, niy = -aix, njx = -ajy, njy = ajx;
        // The triangle's corners. An outer one is where a moved spoke meets
        // the pushed edge, pad_ n_i + t a_i: n . a_i > 0, since v_i lies on
        // the edge line, half a unit or more from q. The apex is where the
        // moved spokes meet, pad_ rot(a_i - a_j, -90 degrees) / (1 - cos
        // theta), pad_ / sin(theta / 2) behind q, with 1 - cos theta taken
        // as |a_i - a_j|^2 / 2, which stays exact on a sliver.
        const double ti  = ( dist - pad_ * ( nx * nix + ny * niy ) ) / ( nx * aix + ny * aiy );
        const double tj  = ( dist - pad_ * ( nx * njx + ny * njy ) ) / ( nx * ajx + ny * ajy );
        const double dax = aix - ajx, day = aiy - ajy, omc = 0.5 * ( dax * dax + day * day );
        Piece        p;
        p.n    = 3;
        p.x[0] = pad_ * day / omc, p.y[0] = -pad_ * dax / omc;
        p.x[1] = pad_ * nix + ti * aix, p.y[1] = pad_ * niy + ti * aiy;
        p.x[2] = pad_ * njx + tj * ajx, p.y[2] = pad_ * njy + tj * ajy;
        bool in_box = true;  // false too for a corner that is not a number
        for( uint32_t v = 0; v < 3; ++v )
            in_box = in_box && p.x[v] >= bx0 && p.x[v] <= bx1 && p.y[v] >= by0 && p.y[v] <= by1;
        if( !in_box )
        {
            p.n    = 4;
            p.x[0] = bx0, p.y[0] = by0, p.x[1] = bx1, p.y[1] = by0;
            p.x[2] = bx1, p.y[2] = by1, p.x[3] = bx0, p.y[3] = by1;
            p.cut( nx, ny, dist );
            p.cut( nix, niy, pad_ );
            p.cut( njx, njy, pad_ );
            if( p.n < 3 )  // it holds the sector padded by pad_
                throw std::runtime_error( "rt-infzone: an empty sector piece" );
        }
        emit( i, p, 0, 1, 2 );
        for( uint32_t v = 2; v + 1 < p.n; ++v )
        {
            emit( n + extra, p, 0, v, v + 1 );
            extra_sector[extra++] = i;
        }
    }
    gas_->build( n + extra );
    return extra;
}

ResultView RtInfzone::query( uint32_t q, uint32_t k, PhaseTimes& t )
{
    const Point2u q_pt = ds_->facilities[q];
    clock_.start();
    zone_.build( ds_->frame, ds_->facility_tree, q_pt, k );
    clock_.lap( t.filter );

    grow( uint32_t( zone_.polygon.size() ) );
    const uint32_t n     = uint32_t( zone_.polygon.size() );
    const uint32_t extra = build_fan( q_pt );
    std::copy( zone_.edges.data(), zone_.edges.data() + n, h_polygon_ );
    cuda_check( cudaMemcpyAsync( d_polygon_.data(), h_polygon_, n * sizeof( ZoneEdge ) + extra * sizeof( uint32_t ),
                                 cudaMemcpyHostToDevice, nullptr ),
                "cudaMemcpyAsync rt-infzone polygon" );
    RtInfzoneParams p{};
    p.users        = users_.data();
    p.result_bits  = readback_->device_bits();
    p.polygon      = d_polygon_.data();
    p.extra_sector = reinterpret_cast<const uint32_t*>( d_polygon_.data() + n );
    p.traversable  = gas_->traversable();
    p.n           = n;
    p.q           = q_pt;
    p.rmax2_up    = zone_.rmax2_up;
    p.rmin2       = zone_.rmin2;
    p.tmax        = 2.0f;  // the fan is the plane z = 1, rays start at z = 0
    program_->set_launch_params( &p, sizeof p );
    readback_->clear_device();
    program_->launch( uint32_t( ds_->users.size() ) );
    const ResultView result = readback_->fetch();
    clock_.lap( t.verify );
    return result;
}

std::unique_ptr<Method> make_rt_infzone()
{
    return std::make_unique<RtInfzone>();
}

}  // namespace rknn
