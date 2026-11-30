// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The influence zone of q (Cheema, Lin, Zhang, Zhang, ICDE 2011): the region
// where fewer than k facilities are strictly closer than q, built as
// Algorithm 1 builds it, and its containment test by the angle-sorted star
// polygon (Sections III-C and IV-A, Lemma 11).
// Shared by cpu-infzone, whose pruning phase it is, cuda-infzone, which runs
// the containment test on the device, rt-infzone, which traces a fan over the
// polygon, and rt-rknn, whose occluders are its kept lines (prune() only).
// The containment test itself is shared/zone_device.h, one implementation
// for host and device; this header builds the zone and packs its polygon
// for it. Header-only so the per-node and per-user tests inline into the
// callers' loops.
//
// Exact doubled-frame rational arithmetic (bit-width derivation in
// core/tolerance.h, VTX policy): P = 2 (p - q), bisector a X + b Y = c
// with (a, b) = f - q and c = a^2 + b^2 (pruned side > c). Frame edges are
// mirror bisectors of q across the frame padded by one unit on each side,
// so q and every user lie strictly inside and no vertex coincides with q.
// Vertex intersections (X/D, Y/D) keep D > 0; both side tests
// (a X + b Y - c D) and ray angle tests (X Yu - Y Xu) stay exact in
// __int128 (< 2^108). A vertex's double coordinates serve two things:
// conservatively padded distance bounds, and a fast filter ahead of the
// exact side test (see side()).
//
// Two vertices' angles from q cannot be compared in __int128 (about
// 2^161), so the polygon is sorted by double angle and the result checked:
// consecutive boundary vertices must share a line (their edge), which a
// misordering breaks unless the vertices are collinear on that line, where
// the order does not matter. A break throws, since an answer could
// otherwise be wrong; it needs two distinct boundary vertices within about
// 2^-52 rad of each other as seen from q.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/exact.h"
#include "core/points.h"
#include "core/tolerance.h"
#include "index/tree.h"
#include "shared/zone_device.h"

namespace rknn {

struct InfluenceZone
{
    // a X + b Y = c; the pruned side is a X + b Y > c. The first four lines
    // are the padded frame's edges (facility = kFrame). Facilities at one
    // location have one bisector: the line is kept once with their number
    // as its weight, and a point strictly on its pruned side counts it that
    // many times.
    struct Line
    {
        int64_t  a, b, c;
        uint32_t facility;  // position in Dataset::facilities (the first one), or kFrame
        uint32_t weight;
    };
    static constexpr uint32_t kFrame = UINT32_MAX;

    // A vertex with counter < k: (X/D, Y/D) in the doubled frame relative to
    // q; counter = weight of the lines strictly pruning it; lines = number
    // of lines through it (2 unless bisectors are concurrent there: q and
    // three or more facilities on one circle), wsum = their weight, wmin
    // the lighter of the two when lines == 2; l1, l2 = two of them, the
    // ones that created it. vx, vy, dd: its doubled coordinates and squared
    // doubled distance from q, in double, for the bounds and the side
    // filter.
    struct Vertex
    {
        __int128 X, Y, D;
        double   vx, vy, dd;
        uint32_t counter, lines, wsum, wmin, l1, l2;
    };

    // The zone's boundary in increasing angle from q; edge i runs from
    // vertex i to vertex i + 1 (cyclic) along lines[edge].
    struct PolyVertex
    {
        __int128 X, Y, D;
        uint32_t edge;
    };

    std::vector<Line>       lines;
    std::vector<Vertex>     vertices;
    std::vector<PolyVertex> polygon;
    std::vector<ZoneEdge>   edges;  // the polygon packed for zone_device.h, same order
    int64_t                 rmax2_up = 0;  // >= r_max^2 (Lemma 10), undoubled
    // r_min (Lemma 9), the distance from q to the zone's boundary, taken
    // over the polygon's bisector edges only: a user with d2 < rmin2
    // (undoubled) is in the zone. INT64_MAX when no edge is a bisector (the
    // zone is the whole frame). Set by make_polygon().
    int64_t                 rmin2 = 0;
    Point2u                 q{ 0, 0 };

    // Scratch reused across queries (method.h). What the tree bounds is
    // reserved for it: a line per facility plus the frame's four, a crossing
    // per earlier line, every node and facility in the heap. The vertices,
    // the polygon and their scratch have no bound known in advance (k and
    // the facilities' layout set them), so they grow with the input and
    // keep their capacity for the next query.
    void reserve( const Tree& t )
    {
        lines.reserve( point_count( t ) + 4 );
        cross_.reserve( point_count( t ) + 4 );
        heap_.reserve( node_count( t ) + point_count( t ) );
    }

    // Algorithm 1 over the facility tree, then the polygon.
    void build( const Frame& fr, const Tree& t, Point2u query, uint32_t k )
    {
        prune( fr, t, query, k );
        make_polygon( k );
    }

    // The pruning phase alone (Algorithm 1): `lines` holds the four frame
    // lines and then every kept facility's bisector, `vertices` the kept
    // vertices, rmax2_up their bound; the polygon and rmin2 (and so
    // contains(), box_in_zone() and view()) are NOT built. For rt-rknn,
    // whose Algorithm 1 line 2 is InfZone's pruning and nothing more: the
    // competitor runs only what its algorithm needs.
    void prune( const Frame& fr, const Tree& t, Point2u query, uint32_t k )
    {
        std::visit( [&]( const auto& x ) { prune_walk( fr, x, query, k ); }, t );
    }

    // The zone as zone_device.h reads it (host pointers), valid until the
    // next build().
    ZoneView view() const { return { edges.data(), uint32_t( edges.size() ), q, rmax2_up, rmin2 }; }

    // Containment (Section III-C), zone_device.h's test on the host.
    bool contains( Point2u u ) const { return zone_contains( view(), u ); }

    // A user box against the zone. Outside: beyond r_max, or reaching
    // within r_min of q nowhere and overlapping the polygon nowhere (the
    // published node test). Inside: its farthest point strictly within
    // r_min, so every user in it is in the zone (contains()). Otherwise
    // partial. One mindist per box; its maxdist only when it reaches within
    // r_min, the only boxes that can be inside.
    enum class BoxIn { outside, partial, inside };
    BoxIn box_in_zone( const Box& b ) const
    {
        const int64_t m2 = mindist2( q, b );
        if( m2 > rmax2_up )
            return BoxIn::outside;
        if( m2 < rmin2 )
            return maxdist2( q, b ) < rmin2 ? BoxIn::inside : BoxIn::partial;
        return box_overlaps_polygon( b ) ? BoxIn::partial : BoxIn::outside;
    }

private:
    struct Entry
    {
        int64_t d2;
        TreeRef id;  // a node or a facility (index/tree.h)
    };
    struct Order
    {
        double   angle;
        uint32_t v;
    };
    struct Cross  // a crossing of the line being added, at t = n / dn along it
    {
        int64_t  n, dn;  // dn > 0
        uint32_t j;      // the earlier line
        bool     after;  // its pruned side is at larger t
    };

    std::vector<Order>    order_;
    std::vector<uint32_t> candidates_;  // Lemma 8 vertices, indices into vertices
    std::vector<uint32_t> marked_;      // vertices the line being added passes through
    std::vector<int64_t>  normals_;     // scratch for concurrent vertices: a, b, weight
    std::vector<Cross>    cross_;
    std::vector<Entry>    heap_;
    int64_t               xlo_ = 0, xhi_ = 0, ylo_ = 0, yhi_ = 0;  // padded frame, doubled relative to q

    static int sign( __int128 s ) { return ( s > 0 ) - ( s < 0 ); }

    static int side( const Line& l, __int128 X, __int128 Y, __int128 D )
    {
        return sign( __int128( l.a ) * X + __int128( l.b ) * Y - __int128( l.c ) * D );
    }
    // Filtered: the double value decides unless it is within its error
    // bound, then the exact one does. |a|, |b| < 2^26 and |vx|, |vy| < 2^29;
    // vx is within 2^-22 of X/D (three roundings), so a vx is within
    // 2^26 2^-22 + 2^55 2^-53 = 20 of its value, likewise b vy, c is exact,
    // and the two sums add 8: under 64 in all.
    static int side( const Line& l, const Vertex& v )
    {
        const double s = double( l.a ) * v.vx + double( l.b ) * v.vy - double( l.c );
        if( s > 64 )
            return 1;
        if( s < -64 )
            return -1;
        return side( l, v.X, v.Y, v.D );
    }
    static int side( const Line& l, int64_t X, int64_t Y ) { return sign( l.a * X + l.b * Y - l.c ); }


    // Lemma 8 test of an entry against the convex-vertex candidates: valid
    // iff some candidate v has mindist(v, e) < dist(v, q). In double on the
    // doubled coordinates, padded towards valid: a vertex coordinate is
    // within 2^-22 of its value (|vx| < 2^29, three roundings), so a
    // squared distance m^2 is within 2 m 2^-22 + 2^-44; below m = 2^19 that
    // is under 4, above it under kF64Relative m^2.
    bool valid( double x0, double y0, double x1, double y1 ) const
    {
        for( const uint32_t c : candidates_ )
        {
            const Vertex& v  = vertices[c];
            const double  ex = v.vx < x0 ? x0 - v.vx : v.vx > x1 ? v.vx - x1 : 0;
            const double  ey = v.vy < y0 ? y0 - v.vy : v.vy > y1 ? v.vy - y1 : 0;
            if( ex * ex + ey * ey < v.dd * ( 1 + kF64Relative ) + 4.0 )
                return true;
        }
        return false;
    }

    template <class T>
    void prune_walk( const Frame& fr, const T& t, Point2u query, uint32_t k );
    bool candidate( const Vertex& v, uint32_t k ) const;
    void add_line( Line l, uint32_t k );
    void make_polygon( uint32_t k );
    bool box_overlaps_polygon( const Box& b ) const;
    bool through( const Line& l, const Vertex& v ) const { return side( l, v ) == 0; }
    uint32_t max_half_plane( const Vertex& v );
};

inline bool InfluenceZone::candidate( const Vertex& v, uint32_t k ) const
{
    // Lemma 8 candidates: every frame vertex (all of them: a superset,
    // which keeps more entries and needs no ordering along the edge), the
    // convex vertices where two lines meet (only the sector pruned by
    // neither is in the zone: counter + the lighter line's weight >= k;
    // counter == k - 1 for unit weights), and concurrent vertices that may
    // be on the boundary (counter + wsum >= k).
    return v.l1 < 4 || v.l2 < 4 || ( v.lines == 2 ? v.counter + v.wmin >= k : v.counter + v.wsum >= k );
}

inline void InfluenceZone::add_line( Line l, uint32_t k )
{
    uint32_t id = uint32_t( lines.size() );
    l.weight    = 1;
    for( uint32_t i = 4; i < id; ++i )
        if( lines[i].a == l.a && lines[i].b == l.b && lines[i].c == l.c )
        {
            id = i;  // a facility at a kept facility's location: one more weight
            ++lines[i].weight;
            break;
        }
    const bool same = id < lines.size();

    // Existing vertices: a strictly pruned one counts the line and goes at
    // k; one on the line gains it (bisectors concurrent there, or the same
    // bisector again). On the way, r_max over the kept vertices (all inside
    // the zone, so the polygon's farthest vertex is among them) and the
    // Lemma 8 candidates.
    double rmax = 0;
    candidates_.clear();
    marked_.clear();
    for( uint32_t i = 0; i < vertices.size(); )
    {
        Vertex&   v = vertices[i];
        const int s = side( l, v );
        if( s > 0 && ++v.counter >= k )
        {
            v = vertices.back();  // unprocessed, so marked_ (all < i) stays valid
            vertices.pop_back();
            continue;
        }
        if( s == 0 )
        {
            ++v.wsum;
            if( !same )
            {
                ++v.lines;
                marked_.push_back( i );
            }
            else if( v.lines == 2 )
                v.wmin = std::min( lines[v.l1].weight, lines[v.l2].weight );
        }
        rmax = std::max( rmax, v.dd );
        if( candidate( v, k ) )
            candidates_.push_back( i );
        ++i;
    }

    if( !same )
    {
        // New vertices: sweep crossings of l with earlier lines by t = N/Dn
        // along (-b, a) from integer point p0 on l. The running counter `S`
        // is the weight (Line::weight) of the before-lines still ahead plus
        // the after-lines passed (`after`: its pruned side lies at larger
        // t); lines through the crossing count 0, a parallel line counts
        // everywhere iff p0 is on its pruned side, and equal-t crossings
        // merge as concurrent. Skip a crossing if already in marked_, pruned
        // by weight k, outside the padded frame, or beyond r_max. Because
        // these gates only tighten, each point becomes a vertex at most once
        // and its Vertex::lines counts every line through it.
        lines.push_back( l );  // index id; the sweep below runs over the earlier ones
        const int64_t px = l.facility == kFrame ? l.a * l.c : l.a;
        const int64_t py = l.facility == kFrame ? l.b * l.c : l.b;
        uint32_t      S  = 0;
        cross_.clear();
        for( uint32_t j = 0; j < id; ++j )
        {
            const Line& m  = lines[j];
            int64_t     dn = l.a * m.b - m.a * l.b;
            if( dn == 0 )
            {
                if( side( m, px, py ) > 0 )
                    S += m.weight;
                continue;
            }
            int64_t    n     = m.c - m.a * px - m.b * py;
            const bool after = dn > 0;
            if( !after )
            {
                dn = -dn;
                n  = -n;
                S += m.weight;
            }
            cross_.push_back( { n, dn, j, after } );
        }
        std::sort( cross_.begin(), cross_.end(), []( const Cross& a, const Cross& b ) {
            return __int128( a.n ) * b.dn < __int128( b.n ) * a.dn;
        } );
        for( size_t g = 0; g < cross_.size(); )
        {
            size_t   h = g + 1;
            uint32_t wa = cross_[g].after ? lines[cross_[g].j].weight : 0, wb = cross_[g].after ? 0 : lines[cross_[g].j].weight;
            while( h < cross_.size() && __int128( cross_[g].n ) * cross_[h].dn == __int128( cross_[h].n ) * cross_[g].dn )
            {
                ( cross_[h].after ? wa : wb ) += lines[cross_[h].j].weight;
                ++h;
            }
            const uint32_t n = S - wb;
            S                = S - wb + wa;
            const uint32_t j = cross_[g].j;
            const Line&    m = lines[j];
            bool           merged = n >= k;
            for( size_t i = 0; i < marked_.size() && !merged; ++i )
                merged = through( m, vertices[marked_[i]] );
            if( !merged )
            {
                __int128 D = __int128( l.a ) * m.b - __int128( m.a ) * l.b;
                __int128 X = __int128( l.c ) * m.b - __int128( m.c ) * l.b;
                __int128 Y = __int128( l.a ) * m.c - __int128( m.a ) * l.c;
                if( D < 0 )
                {
                    D = -D;
                    X = -X;
                    Y = -Y;
                }
                if( X >= xlo_ * D && X <= xhi_ * D && Y >= ylo_ * D && Y <= yhi_ * D )
                {
                    const double vx = double( X ) / double( D ), vy = double( Y ) / double( D );
                    const double dd = vx * vx + vy * vy;
                    if( f64_round_down( dd * 0.25 ) <= rmax2_up )
                    {
                        vertices.push_back( { X, Y, D, vx, vy, dd, n, uint32_t( 1 + h - g ), 1 + wa + wb, 1, id, j } );
                        rmax = std::max( rmax, dd );
                        if( candidate( vertices.back(), k ) )
                            candidates_.push_back( uint32_t( vertices.size() - 1 ) );
                    }
                }
            }
            g = h;
        }
    }
    // No bound until the frame is closed: its later corners may be farther
    // than its earlier ones.
    rmax2_up = lines.size() < 4 ? INT64_MAX / 4 : std::min( f64_round_up( rmax * 0.25 ), INT64_MAX / 4 );
}

template <class T>
void InfluenceZone::prune_walk( const Frame& fr, const T& t, Point2u query, uint32_t k )
{
    q = query;
    lines.clear();
    vertices.clear();
    candidates_.clear();
    const int64_t qx = q.x, qy = q.y;
    xlo_             = -2 * ( qx + 1 );
    xhi_             = 2 * ( fr.extent_x() + 1 - qx );
    ylo_             = -2 * ( qy + 1 );
    yhi_             = 2 * ( fr.extent_y() + 1 - qy );
    add_line( { -1, 0, -xlo_, kFrame, 1 }, k );  // x = -1
    add_line( { 1, 0, xhi_, kFrame, 1 }, k );    // x = extent + 1
    add_line( { 0, -1, -ylo_, kFrame, 1 }, k );  // y = -1
    add_line( { 0, 1, yhi_, kFrame, 1 }, k );    // y = extent + 1

    // Best-first over the facility tree; stops at > 2 r_max (Lemma 10).
    // Lemma 9 (valid within 2 r_min) is omitted and would decide no entry
    // differently: by its proof, an entry within 2 r_min of q has a point
    // inside C_p for a point p of the zone, so inside C_v for a convex
    // vertex v (Lemma 6), which valid() finds. It would only spare valid()'s
    // loop for entries near q, where that loop ends early, at the price of
    // computing r_min after every update; the polygon is built once at the
    // end.
    auto later = []( const Entry& a, const Entry& b ) { return a.d2 > b.d2; };
    heap_.clear();
    if( !t.empty() )
        heap_.push_back( { 0, t.ref( t.root() ) } );
    while( !heap_.empty() )
    {
        std::pop_heap( heap_.begin(), heap_.end(), later );
        const Entry e = heap_.back();
        heap_.pop_back();
        if( e.d2 > 4 * rmax2_up )
            break;
        if( t.is_node( e.id ) )
        {
            const auto nd = t.node( e.id );
            const Box& b  = t.box( nd );
            if( !valid( 2.0 * coord_diff( b.lo.x, q.x ), 2.0 * coord_diff( b.lo.y, q.y ),
                        2.0 * coord_diff( b.hi.x, q.x ), 2.0 * coord_diff( b.hi.y, q.y ) ) )
                continue;
            const uint32_t m = t.count( nd );
            if( t.is_leaf( nd ) )
            {
                const auto pts = t.points( nd );
                for( uint32_t i = 0; i < m; ++i )
                {
                    heap_.push_back( { dist2( t.point( pts, i ), q ), t.ref( pts, i ) } );
                    std::push_heap( heap_.begin(), heap_.end(), later );
                }
            }
            else
            {
                const auto ch = t.children( nd );
                for( uint32_t i = 0; i < m; ++i )
                {
                    const auto c = t.child( ch, i );
                    heap_.push_back( { mindist2( q, t.box( c ) ), t.ref( c ) } );
                    std::push_heap( heap_.begin(), heap_.end(), later );
                }
            }
            continue;
        }
        if( e.d2 == 0 )
            continue;  // q, or a facility at its location: never displaces q
        const Point2u f = t.point( e.id );
        const int64_t a = coord_diff( f.x, q.x ), b = coord_diff( f.y, q.y );
        if( !valid( 2.0 * a, 2.0 * b, 2.0 * a, 2.0 * b ) )
            continue;
        add_line( { a, b, a * a + b * b, t.position( e.id ), 1 }, k );
    }
}

// Largest weight of the lines through v whose pruned sides share a
// direction: the sector of largest counter around v has counter + this.
// The lines' normals (a, b) point to their pruned sides and are pairwise
// non-parallel (distinct lines through one point), so an open half-plane
// holding the most weight starts at one of them.
inline uint32_t InfluenceZone::max_half_plane( const Vertex& v )
{
    normals_.clear();
    for( const Line& l : lines )
        if( through( l, v ) )
        {
            normals_.push_back( l.a );
            normals_.push_back( l.b );
            normals_.push_back( l.weight );
        }
    const size_t m    = normals_.size() / 3;
    uint32_t     best = 0;
    for( size_t i = 0; i < m; ++i )
    {
        uint32_t n = uint32_t( normals_[3 * i + 2] );
        for( size_t j = 0; j < m; ++j )
            if( j != i && normals_[3 * i] * normals_[3 * j + 1] - normals_[3 * i + 1] * normals_[3 * j] > 0 )
                n += uint32_t( normals_[3 * j + 2] );
        best = std::max( best, n );
    }
    return best;
}

// The boundary vertices in angular order, each edge with its line. A kept
// vertex is on the boundary if it lies on the frame, or if some sector
// around it is pruned by weight k: counter + wsum >= k where two lines
// meet (their pruned sides overlap in a wedge), counter + max_half_plane
// >= k where more do.
inline void InfluenceZone::make_polygon( uint32_t k )
{
    order_.clear();
    for( uint32_t i = 0; i < vertices.size(); ++i )
    {
        const Vertex& v        = vertices[i];
        const bool    boundary = v.l1 < 4 || v.l2 < 4 ||
                              ( v.lines == 2 ? v.counter + v.wsum >= k : v.counter + max_half_plane( v ) >= k );
        if( !boundary )
            continue;
        double angle = std::atan2( double( v.Y ), double( v.X ) );
        if( angle < 0 )
            angle += 2 * M_PI;
        order_.push_back( { angle, i } );
    }
    std::sort( order_.begin(), order_.end(), []( const Order& a, const Order& b ) { return a.angle < b.angle; } );

    polygon.clear();
    edges.clear();
    rmin2          = INT64_MAX;
    const size_t n = order_.size();
    for( size_t i = 0; i < n; ++i )
    {
        const Vertex& u    = vertices[order_[i].v];
        const Vertex& v    = vertices[order_[( i + 1 ) % n].v];
        uint32_t      edge = UINT32_MAX;
        for( const uint32_t c : { u.l1, u.l2, v.l1, v.l2 } )
            if( through( lines[c], u ) && through( lines[c], v ) )
            {
                edge = c;
                break;
            }
        if( edge == UINT32_MAX )  // both concurrent vertices, or a misordering
            for( uint32_t c = 0; c < lines.size(); ++c )
                if( through( lines[c], u ) && through( lines[c], v ) )
                {
                    edge = c;
                    break;
                }
        if( edge == UINT32_MAX )
            throw std::runtime_error( "InfluenceZone: consecutive polygon vertices share no line (angle order)" );
        polygon.push_back( { u.X, u.Y, u.D, edge } );
        const Line& l = lines[edge];
        // r_min over the bisector edges. The foot of q on the edge's line is
        // (a, b) doubled, at squared distance c / 4 undoubled. When it lies
        // on the edge (its direction within the sector, which spans less
        // than a half turn: q is strictly inside the line), that is the
        // edge's squared distance; otherwise the nearer end's, dd / 4, which
        // is within 2^-50 of it relatively (vx is one rounding of X and one
        // of the division, D < 2^53 being exact; then two squares and a
        // sum), so dd / 4 less kF64Relative is below it. For an integer d2,
        // d2 < x iff d2 < ceil(x), so the ceiling of either is the bound.
        if( l.facility != kFrame )
        {
            const bool foot = __int128( l.b ) * u.X - __int128( l.a ) * u.Y >= 0 &&
                              __int128( l.a ) * v.Y - __int128( l.b ) * v.X >= 0;
            rmin2 = std::min( rmin2, foot ? ( l.c + 3 ) / 4
                                          : int64_t( std::ceil( std::min( u.dd, v.dd ) * 0.25 * ( 1 - kF64Relative ) ) ) );
        }
        edges.push_back( { uint64_t( u.X ), int64_t( u.X >> 64 ), uint64_t( u.Y ), int64_t( u.Y >> 64 ), l.a, l.b, l.c,
                           uint32_t( u.Y < 0 || ( u.Y == 0 && u.X < 0 ) ), 0 } );
    }
}

// The closed box and the closed zone intersect iff a box corner is in the
// zone, a polygon vertex is in the box, or a box edge and a polygon edge
// cross (each pair's endpoints on opposite sides, or on, the other's line;
// a shared line counts as crossing, which keeps more). Only the polygon
// edges within the box's angular range from q can do either; a box that
// contains q holds a point of the zone.
inline bool InfluenceZone::box_overlaps_polygon( const Box& b ) const
{
    const int64_t x0 = 2 * coord_diff( b.lo.x, q.x ), x1 = 2 * coord_diff( b.hi.x, q.x );
    const int64_t y0 = 2 * coord_diff( b.lo.y, q.y ), y1 = 2 * coord_diff( b.hi.y, q.y );
    if( x0 <= 0 && 0 <= x1 && y0 <= 0 && 0 <= y1 )
        return true;
    const int64_t  cx[4] = { x0, x1, x1, x0 }, cy[4] = { y0, y0, y1, y1 };
    const uint32_t n     = uint32_t( polygon.size() );
    uint32_t       sec[4];
    for( int i = 0; i < 4; ++i )
    {
        sec[i]        = zone_sector( edges.data(), n, cx[i], cy[i] );
        const Line& l = lines[polygon[sec[i]].edge];
        if( side( l, cx[i], cy[i] ) <= 0 )
            return true;
    }
    // Angular range: q is outside the box, so its corners span less than a
    // half turn; the first corner has every other counter-clockwise of it.
    int first = 0, last = 0;
    for( int i = 0; i < 4; ++i )
    {
        bool f = true, l = true;
        for( int j = 0; j < 4; ++j )
        {
            const int64_t c = cx[i] * cy[j] - cy[i] * cx[j];
            f &= c >= 0;
            l &= c <= 0;
        }
        if( f )
            first = i;
        if( l )
            last = i;
    }
    for( uint32_t i = sec[first];; i = ( i + 1 ) % n )
    {
        const PolyVertex& u = polygon[i];
        const PolyVertex& v = polygon[( i + 1 ) % n];
        if( u.X >= x0 * u.D && u.X <= x1 * u.D && u.Y >= y0 * u.D && u.Y <= y1 * u.D )
            return true;
        if( v.X >= x0 * v.D && v.X <= x1 * v.D && v.Y >= y0 * v.D && v.Y <= y1 * v.D )
            return true;
        const Line& l   = lines[u.edge];
        const int   s00 = side( l, x0, y0 ), s10 = side( l, x1, y0 ), s11 = side( l, x1, y1 ), s01 = side( l, x0, y1 );
        const int   ux0 = sign( u.X - x0 * u.D ), vx0 = sign( v.X - x0 * v.D );
        const int   ux1 = sign( u.X - x1 * u.D ), vx1 = sign( v.X - x1 * v.D );
        const int   uy0 = sign( u.Y - y0 * u.D ), vy0 = sign( v.Y - y0 * v.D );
        const int   uy1 = sign( u.Y - y1 * u.D ), vy1 = sign( v.Y - y1 * v.D );
        if( ( ux0 * vx0 <= 0 && s00 * s01 <= 0 ) || ( ux1 * vx1 <= 0 && s10 * s11 <= 0 ) ||
            ( uy0 * vy0 <= 0 && s00 * s10 <= 0 ) || ( uy1 * vy1 <= 0 && s01 * s11 <= 0 ) )
            return true;
        if( i == sec[last] )
            break;
    }
    return false;
}

}  // namespace rknn
