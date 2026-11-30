// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// SLICE pruning phase (Yang, Cheema, Lin, Zhang, ICDE 2014, Algorithms 1
// and 2), shared by cpu-slice, cuda-slice (with Algorithm 3 verification),
// and Slice (slice.h, reducing to two radii per slice).
//
// The plane around q is cut into t = 12 equal slices. Facility f at squared
// distance d2 from q gives slice P an upper arc r_U^2 = d2 / (4 cos^2
// maxAngle(f, P)) (Lemma 1: points beyond are closer to f; none if maxAngle
// >= 90 deg) and a lower arc r_L^2 = d2 / (4 cos^2 minAngle(f, P)) (Lemma 2:
// points within are not closer to f; irrelevant if minAngle >= 90 deg,
// Lemma 3). Slice P's bounding arc r_B is min(k-th smallest r_U, frame cap):
// no user beyond r_B can be an answer. Facilities with r_L <= r_B, which
// can prune some point of P inside r_B, are significant (Fig. 10) and form
// P's sigList. The facility tree is walked best-first by distance
// (facilities in heap), skipping nodes that cannot hold a significant
// facility for any slice (Lemmas 4-5: within 2 r_B inside P, or within r_B
// of M or N where r_B meets P's boundaries).
//
// Beyond the paper: frame caps (below) and mindist > 2 max r_B / <= 2 min
// r_B node shortcuts. Numerics (core/tolerance.h): exact int64 slices and
// distances; F64 arcs rounded towards undecided (upper/caps up, lower down);
// conservative node tests. Facilities at q's location (d2 == 0) are excluded.
//
// Bounds: SliceBounds, the paper's (the facility's actual angles).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/exact.h"
#include "core/points.h"
#include "core/tolerance.h"
#include "index/tree.h"
#include "prune/slice/slice_device.h"
#include "shared/slice_verify.h"

namespace rknn {

namespace slice_geom {

// A unit direction from q. Slice boundaries are multiples of 30 degrees,
// from a table exact at 0, +-1/2 and +-1 so axis-parallel boundaries are
// axis-parallel; a facility's is its offset over its distance (one square
// root).
struct Dir
{
    double c, s;
};

inline Dir boundary_dir( uint32_t b )  // b * 30 degrees
{
    static const double h             = 0.5, r = std::sqrt( 3.0 ) / 2;
    static const Dir    dirs[kSlices] = { { 1, 0 },  { r, h },   { h, r },   { 0, 1 },  { -h, r }, { -r, h },
                                          { -1, 0 }, { -r, -h }, { -h, -r }, { 0, -1 }, { h, -r }, { r, -h } };
    return dirs[b % kSlices];
}

inline Dir unit_dir( int64_t dx, int64_t dy, int64_t d2 )  // d2 = dx^2 + dy^2 > 0
{
    const double d = std::sqrt( double( d2 ) );
    return { double( dx ) / d, double( dy ) / d };
}

// Cosine of the angle D between facility direction f and boundary b,
// padded by kF64AngleRad without trig (derivation in core/tolerance.h,
// F64): `up` moves D towards 90 degrees (upper arc), `down` away from it
// (lower arc). At or below 0 the padded angle reaches 90 degrees (no arc).
struct PaddedCos
{
    double up, down;
};

inline PaddedCos padded_cos( Dir f, Dir b )
{
    const double c = f.c * b.c + f.s * b.s, s = std::fabs( f.c * b.s - f.s * b.c );
    return { c - s * kF64AngleRad, c + s * kF64AngleRad };
}

inline double bound( int64_t d2, double c )  // d2 / (4 cos^2), c > 0
{
    return 0.25 * double( d2 ) / ( c * c );
}

inline int64_t times4( int64_t v )
{
    return v > INT64_MAX / 4 ? INT64_MAX : 4 * v;
}

inline uint32_t offset( uint32_t a, uint32_t b )
{
    const uint32_t d = a > b ? a - b : b - a;
    return d > kSlices - d ? kSlices - d : d;
}

inline double clampd( double v, double lo, double hi )
{
    return v < lo ? lo : v > hi ? hi : v;
}

// Squared distance from the ray q + t (c, s), t >= 0, to where it enters
// the box; infinity if it misses. q is outside the box.
inline double ray_entry2( Point2u q, Dir d, const Box& b )
{
    double t0 = 0, t1 = INFINITY;
    auto   slab = [&]( double qv, double dv, double lo, double hi ) {
        if( dv == 0 )
            return qv >= lo && qv <= hi;
        double a = ( lo - qv ) / dv, c = ( hi - qv ) / dv;
        if( a > c )
            std::swap( a, c );
        t0 = std::max( t0, a );
        t1 = std::min( t1, c );
        return true;
    };
    if( !slab( q.x, d.c, b.lo.x, b.hi.x ) || !slab( q.y, d.s, b.lo.y, b.hi.y ) || t0 > t1 )
        return INFINITY;
    return t0 * t0;
}

// Squared distance from q to the nearest point of the box inside slice s:
// the box's nearest point if it lies in the slice, else the nearer entry
// of the two boundary rays; infinity if the box misses the slice. q is
// outside the box.
inline double wedge_mindist2( Point2u q, const Box& b, uint32_t s )
{
    const Point2u cp{ q.x < b.lo.x ? b.lo.x : q.x > b.hi.x ? b.hi.x : q.x,
                      q.y < b.lo.y ? b.lo.y : q.y > b.hi.y ? b.hi.y : q.y };
    const int64_t dx = coord_diff( cp.x, q.x ), dy = coord_diff( cp.y, q.y ), dx2 = dx * dx, dy2 = dy * dy;
    if( slice_of( dx, dy, dx2, dy2 ) == s )
        return double( dx2 + dy2 );
    return std::min( ray_entry2( q, boundary_dir( s ), b ), ray_entry2( q, boundary_dir( s + 1 ), b ) );
}

// Squared distance from the point q + (x, y) to the box. The box is taken
// relative to q, where its sides are exact integers, so the rounding is
// relative to the distances, not to q's coordinates: for (x, y) within r
// of q and a box within r of it, below 2^-49 r^2, which the F64 value pad
// in `within` covers.
inline double point_box_dist2( Point2u q, double x, double y, const Box& b )
{
    const double dx = x - clampd( x, double( coord_diff( b.lo.x, q.x ) ), double( coord_diff( b.hi.x, q.x ) ) );
    const double dy = y - clampd( y, double( coord_diff( b.lo.y, q.y ) ), double( coord_diff( b.hi.y, q.y ) ) );
    return dx * dx + dy * dy;
}

// A double distance against an int64 squared radius, keeping the entry
// when in doubt (F64 value pad).
inline bool within( double d2, int64_t r2 )
{
    return d2 <= double( r2 ) * ( 1 + kF64Relative );
}

// Bounded max-heap of the k smallest values seen: front() is the k-th
// smallest once full.
inline void keep_smallest( std::vector<int64_t>& h, uint32_t k, int64_t v )
{
    if( h.size() < k )
    {
        h.push_back( v );
        std::push_heap( h.begin(), h.end() );
    }
    else if( v < h.front() )
    {
        std::pop_heap( h.begin(), h.end() );
        h.back() = v;
        std::push_heap( h.begin(), h.end() );
    }
}

inline void min_max( const int64_t bound2[kSlices], int64_t& lo, int64_t& hi )
{
    lo = INT64_MAX;
    hi = 0;
    for( uint32_t s = 0; s < kSlices; ++s )
    {
        lo = std::min( lo, bound2[s] );
        hi = std::max( hi, bound2[s] );
    }
}

}  // namespace slice_geom

// A facility's arcs for one slice. relevant = minAngle < 90 degrees.
struct SliceArcs
{
    int64_t upper2   = INT64_MAX;
    int64_t lower2   = INT64_MAX;
    bool    relevant = false;
};

// The paper: the facility's actual smallest and largest angle to the
// slice, as padded cosines (slice_geom::padded_cos).
struct SliceBounds
{
    using Facility = slice_geom::Dir;  // the facility's unit direction from q
    static Facility facility( int64_t dx, int64_t dy, int64_t d2 ) { return slice_geom::unit_dir( dx, dy, d2 ); }
    // Also used for the frame caps (a mirror's direction).
    static SliceArcs arcs( Facility f, int64_t d2, uint32_t s_f, uint32_t s )
    {
        using namespace slice_geom;
        const PaddedCos lo = padded_cos( f, slice_geom::boundary_dir( s ) );
        const PaddedCos hi = padded_cos( f, slice_geom::boundary_dir( s + 1 ) );
        // Lower arc: the smaller angle (0 inside the slice), padded down,
        // rounded down; upper arc: the larger, padded up, rounded up.
        const double cn = s_f == s ? 1.0 : std::max( lo.down, hi.down );
        SliceArcs    r;
        if( cn <= 0 )
            return r;  // minAngle >= 90 degrees
        r.relevant      = true;
        r.lower2        = f64_round_down( bound( d2, cn ) );
        const double cm = std::min( lo.up, hi.up );
        if( cm > 0 )
            r.upper2 = f64_round_up( bound( d2, cm ) );
        return r;
    }
};

// A significant facility of a slice with its lower arc, squared.
struct SliceSig
{
    int64_t lower2;
    Point2u p;  // the facility
};

// Pack one slice's sigList for verification (shared/slice_verify.h): drop
// entries with lower2 >= bound2 (every scanned user is within r_B, so scans
// stop there), sort ascending by lower2, write sig.size() SliceSigEntries
// via `out` (cuda-slice pinned staging or cpu-slice back_inserter), and
// return the k-th smallest lower2 (INT64_MAX if < k). Host only.
template <class Out>
int64_t pack_slice_sig( std::vector<SliceSig>& sig, int64_t bound2, Point2u q, uint32_t k, Out out )
{
    sig.erase( std::remove_if( sig.begin(), sig.end(), [bound2]( const SliceSig& f ) { return f.lower2 >= bound2; } ),
               sig.end() );
    std::sort( sig.begin(), sig.end(), []( const SliceSig& a, const SliceSig& b ) { return a.lower2 < b.lower2; } );
    for( const SliceSig& f : sig )
    {
        const int64_t a = coord_diff( f.p.x, q.x ), b = coord_diff( f.p.y, q.y );
        *out++          = SliceSigEntry{ f.lower2, a, b, a * a + b * b };
    }
    return sig.size() < k ? INT64_MAX : sig[k - 1].lower2;
}

// Frame caps: users lie inside the frame, so each frame edge acts as the
// bisector of q and its mirror across that edge: the mirror's upper arc
// bounds every user in the slice, and so does the distance to a frame
// corner in the slice that shares neither coordinate with q (below). Caps
// seed upper2 heaps and set r_B where fewer than k upper arcs fall below
// them, letting outward slices prune.
inline void slice_frame_caps( const Frame& fr, Point2u q, int64_t cap2[kSlices] )
{
    std::fill_n( cap2, kSlices, INT64_MAX );
    const int64_t ex = fr.extent_x(), ey = fr.extent_y(), qx = q.x, qy = q.y;
    // A corner is the farthest point of the frame within its slice when q
    // shares neither coordinate with it (the slice's boundary rays then
    // meet the two edges at the corner on the near side of q); on the
    // corner's edge line the other edge reaches farther, so no cap then.
    const int64_t corners[4][2] = { { 0, 0 }, { ex, 0 }, { 0, ey }, { ex, ey } };
    for( const auto& c : corners )
    {
        const int64_t dx = c[0] - qx, dy = c[1] - qy, dx2 = dx * dx, dy2 = dy * dy;
        if( dx == 0 || dy == 0 )
            continue;
        const uint32_t s = slice_of( dx, dy, dx2, dy2 );
        cap2[s]          = std::min( cap2[s], dx2 + dy2 );
    }
    // Each mirror by the boundary index of its direction (the edge's outward
    // normal: left 180, right 0, bottom 270, top 90 degrees) and q's
    // distance to the edge; a query on an edge has a mirror at distance 0
    // whose caps are 0 in the slices that point out of the frame.
    const int64_t mirrors[4][2] = { { 6, qx }, { 0, ex - qx }, { 9, qy }, { 3, ey - qy } };
    for( const auto& m : mirrors )
    {
        const uint32_t b  = uint32_t( m[0] );
        const int64_t  d2 = 4 * m[1] * m[1];
        for( uint32_t s = 0; s < kSlices; ++s )
            cap2[s] = std::min( cap2[s], SliceBounds::arcs( slice_geom::boundary_dir( b ), d2, b, s ).upper2 );
    }
}

// kSigList: keep each slice's significant facilities as a list (cpu-slice
// and cuda-slice verify against it) or only the k smallest of their lower
// arcs in a bounded heap (rt-cone-slice* and cuda-scan-slice need just the
// k-th; building the list would be work a timed query pays for nothing).
template <bool kSigList = true>
struct SliceFilter
{
    using Bounds = SliceBounds;

    // Best-first entry over the facility tree: a node keyed by mindist2,
    // or a facility keyed by its dist2 (index/tree.h), so facilities pop in
    // distance order.
    struct Entry
    {
        int64_t d2;
        TreeRef id;
    };

    // Per query, one per slice: the frame cap, the k smallest of the cap and
    // the upper arcs below it, the bounding arc r_B, and the significant
    // facilities: the list `sig` (unsorted) if kSigList, else the k smallest
    // of their lower arcs in `lower2`.
    int64_t               cap2[kSlices];
    std::vector<int64_t>  upper2[kSlices];
    int64_t               bound2[kSlices];
    std::vector<SliceSig> sig[kSlices];
    std::vector<int64_t>  lower2[kSlices];
    std::vector<Entry>    heap;

    // Scratch reused across queries (pruner.h). The heap and the sigLists
    // are reserved for their bounds, every node and facility of the tree;
    // the k-heaps of arcs, sized by k, grow in the query that first needs
    // more.
    void reserve( const Tree& t )
    {
        heap.reserve( node_count( t ) + point_count( t ) );
        if( kSigList )
            for( uint32_t s = 0; s < kSlices; ++s )
                sig[s].reserve( point_count( t ) );
    }

    // Algorithm 1 line 5: may the node's box contain a significant facility
    // for some slice? Lemma 4: a point of the box inside slice s within
    // 2 r_B; Lemma 5: a point of the box within r_B of M or N.
    bool may_hold_significant( Point2u q, const Box& b ) const
    {
        using namespace slice_geom;
        if( box_contains( b, q ) )
            return true;
        const int64_t m2 = mindist2( q, b );
        int64_t       lo, hi;
        min_max( bound2, lo, hi );
        if( m2 > times4( hi ) )
            return false;
        if( m2 <= times4( lo ) )
            return true;
        for( uint32_t s = 0; s < kSlices; ++s )
        {
            if( bound2[s] == INT64_MAX || within( wedge_mindist2( q, b, s ), times4( bound2[s] ) ) )
                return true;
            const double rb = std::sqrt( double( bound2[s] ) );
            const Dir    m = boundary_dir( s ), nn = boundary_dir( s + 1 );
            if( within( point_box_dist2( q, rb * m.c, rb * m.s, b ), bound2[s] ) ||
                within( point_box_dist2( q, rb * nn.c, rb * nn.s, b ), bound2[s] ) )
                return true;
        }
        return false;
    }

    // Algorithm 2, pruneSpace(f), for the facility at p.
    void prune_space( Point2u p, int64_t d2, Point2u q, uint32_t k )
    {
        const int64_t  dx  = coord_diff( p.x, q.x ), dy = coord_diff( p.y, q.y );
        const uint32_t s_f = slice_of( dx, dy, dx * dx, dy * dy );
        const auto     f   = Bounds::facility( dx, dy, d2 );
        for( uint32_t s = 0; s < kSlices; ++s )
        {
            if( slice_geom::offset( s, s_f ) > 3 )  // minAngle >= (offset - 1) 30 >= 90 degrees
                continue;
            const SliceArcs r = Bounds::arcs( f, d2, s_f, s );
            if( !r.relevant )
                continue;
            // Only an upper arc below r_B can lower it:
            // r_B is then the cap until k arcs fall below it, and never more.
            if( r.upper2 < bound2[s] )
            {
                slice_geom::keep_smallest( upper2[s], k, r.upper2 );
                bound2[s] = upper2[s].size() < k ? cap2[s] : upper2[s].front();
            }
            if( r.lower2 <= bound2[s] )
            {
                if constexpr( kSigList )
                    sig[s].push_back( { r.lower2, p } );
                else
                    slice_geom::keep_smallest( lower2[s], k, r.lower2 );
            }
        }
    }

    // Algorithm 1: fills bound2 and sig lists (or lower2 heaps) for (q, k).
    void run( const Frame& fr, const Tree& t, Point2u q, uint32_t k )
    {
        std::visit( [&]( const auto& x ) { walk( fr, x, q, k ); }, t );
    }

    template <class T>
    void walk( const Frame& fr, const T& t, Point2u q, uint32_t k )
    {
        slice_frame_caps( fr, q, cap2 );
        for( uint32_t s = 0; s < kSlices; ++s )
        {
            upper2[s].clear();
            if( cap2[s] != INT64_MAX )
                upper2[s].push_back( cap2[s] );
            bound2[s] = cap2[s];
            sig[s].clear();
            lower2[s].clear();
        }
        auto later = []( const Entry& a, const Entry& b ) { return a.d2 > b.d2; };
        heap.clear();
        if( !t.empty() )
            heap.push_back( { 0, t.ref( t.root() ) } );
        while( !heap.empty() )
        {
            std::pop_heap( heap.begin(), heap.end(), later );
            const Entry e = heap.back();
            heap.pop_back();
            if( t.is_node( e.id ) )
            {
                const auto nd = t.node( e.id );
                if( !may_hold_significant( q, t.box( nd ) ) )
                    continue;
                const uint32_t m = t.count( nd );
                if( t.is_leaf( nd ) )
                {
                    const auto pts = t.points( nd );
                    for( uint32_t i = 0; i < m; ++i )
                    {
                        const int64_t d2 = dist2( t.point( pts, i ), q );
                        if( d2 != 0 )
                        {
                            heap.push_back( { d2, t.ref( pts, i ) } );
                            std::push_heap( heap.begin(), heap.end(), later );
                        }
                    }
                }
                else
                {
                    const auto ch = t.children( nd );
                    for( uint32_t i = 0; i < m; ++i )
                    {
                        const auto c = t.child( ch, i );
                        heap.push_back( { mindist2( q, t.box( c ) ), t.ref( c ) } );
                        std::push_heap( heap.begin(), heap.end(), later );
                    }
                }
                continue;
            }
            // Beyond 2 r_B of every slice a facility is significant for none
            // (Lemmas 4 and 5), and so is everything still in the heap.
            int64_t lo, hi;
            slice_geom::min_max( bound2, lo, hi );
            if( e.d2 > slice_geom::times4( hi ) )
                break;
            prune_space( t.point( e.id ), e.d2, q, k );
        }
    }

    // k-th smallest lower arc of a slice's significant facilities (INT64_MAX
    // if fewer than k: fewer than k facilities can prune anyone inside r_B).
    // Per-slice heaps only: the list form takes it from pack_slice_sig
    // (methods/cpu_slice, methods/cuda_slice).
    int64_t kth_lower2( uint32_t s, uint32_t k )
    {
        static_assert( !kSigList, "the list form takes its k-th lower arc from pack_slice_sig" );
        return lower2[s].size() < k ? INT64_MAX : lower2[s].front();
    }
};

}  // namespace rknn
