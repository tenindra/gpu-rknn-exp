// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Shared best-first facility walk (region_walk) for Six-regions (6) and
// 12-Region (12), plus integer region-offset radii (quant_region_radii).
//
// region_walk pops nodes by mindist2 and facilities by d2 (distance order),
// freezing each region at its k-th facility and skipping entries whose
// regions are all frozen. Since no region freezes before k pops, the first
// k popped facilities are the k nearest overall.
//
// quant_region_radii (prune/12r/12r_device.h): facility f at d2 from q
// beats q for u in region s only if d(u,q) > d(q,f) / (2 cos D), D the
// angle at q between f and u. Over all users of s, D lies between f's
// smallest and largest angle to the region, so f gives s
//   reject bound: d2 / (4 cos^2 maxAngle)  (every user of s beyond it is
//                                           beaten by f; none if maxAngle
//                                           >= 90 deg)
//   accept bound: d2 / (4 cos^2 minAngle)  (no user of s within it is
//                                           beaten by f; none if minAngle
//                                           >= 90 deg)
// Each region's radii are the k-th smallest reject and accept bounds over
// all facilities (d2 == 0 excluded). From region offset o alone (region
// width w), maxAngle <= (o + 1) w and minAngle >= (o - 1) w, so 4 cos^2
// takes small integers (4, 3, 2, 1 for 0, 30, 45, 60 deg): integer only.
// Recording each region's k nearest distances and merging across offsets is
// exact: for region s and offset o, every bound a facility of s + o gives s
// is the same non-decreasing function of its d2, so the k nearest
// facilities of s + o give the k smallest bounds any of them can give s.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/exact.h"
#include "index/tree.h"

namespace rknn {

constexpr uint32_t kMaxRegions = 12;

// Per-query scratch, owned by the Index and reused across queries
// (pruner.h). The heap is reserved in build() for its bound, every node and
// every facility of the tree, each pushed at most once; `popped` is sized
// by min(k, |F|) and grows in the query that first needs more.
struct RegionScratch
{
    struct Entry
    {
        int64_t  d2;  // mindist2 of a node or d2 of a facility, as `id` says (index/tree.h)
        TreeRef  id;
        uint8_t  region;
    };
    std::vector<Entry>   heap;    // min-heap on d2
    std::vector<int64_t> popped;  // quant_region_radii: per region its k nearest d2, ascending, n x min(k, |F|)

    void reserve( const Tree& tree ) { heap.reserve( node_count( tree ) + point_count( tree ) ); }
};

namespace region_detail {

using Entry = RegionScratch::Entry;

inline bool later( const Entry& a, const Entry& b )
{
    return a.d2 > b.d2;
}

inline void heap_push( std::vector<Entry>& h, Entry e )
{
    h.push_back( e );
    std::push_heap( h.begin(), h.end(), later );
}

inline Entry heap_pop( std::vector<Entry>& h )
{
    std::pop_heap( h.begin(), h.end(), later );
    const Entry e = h.back();
    h.pop_back();
    return e;
}

// Bitmask of the regions a box overlaps as seen from q. q inside or on the
// box: all n. Otherwise the box (convex, q outside) subtends less than 180
// degrees, so the extreme corner directions bound its angular range (cross
// products in int64: coordinates < 2^26) and the covered regions are the
// counter-clockwise walk from region(lo) to region(hi).
template <class Region>
uint32_t cover_mask( Point2u q, const Box& b, const Region& region, uint32_t n )
{
    if( box_contains( b, q ) )
        return ( 1u << n ) - 1;
    const int64_t cx[4] = { coord_diff( b.lo.x, q.x ), coord_diff( b.hi.x, q.x ), coord_diff( b.hi.x, q.x ),
                            coord_diff( b.lo.x, q.x ) };
    const int64_t cy[4] = { coord_diff( b.lo.y, q.y ), coord_diff( b.lo.y, q.y ), coord_diff( b.hi.y, q.y ),
                            coord_diff( b.hi.y, q.y ) };
    int64_t lx = cx[0], ly = cy[0], hx = cx[0], hy = cy[0];
    for( int i = 1; i < 4; ++i )
    {
        if( lx * cy[i] - ly * cx[i] < 0 )  // clockwise of lo
        {
            lx = cx[i];
            ly = cy[i];
        }
        if( hx * cy[i] - hy * cx[i] > 0 )  // counter-clockwise of hi
        {
            hx = cx[i];
            hy = cy[i];
        }
    }
    uint32_t       mask = 0;
    uint32_t       s    = region( lx, ly, lx * lx, ly * ly );
    const uint32_t se   = region( hx, hy, hx * hx, hy * hy );
    mask |= 1u << s;
    while( s != se )
    {
        s = ( s + 1 ) % n;
        mask |= 1u << s;
    }
    return mask;
}

// 4 cos^2 of `steps` region widths, for region counts whose multiples of
// the width are 0, 30, 45, 60 or 90 degrees: 4, 3, 2, 1, and 0 for 90
// degrees and beyond (no bound). The radii divide d2 by it.
inline int64_t quant_den( uint32_t steps, uint32_t n )
{
    const uint32_t deg = steps * 360 / n;
    return deg >= 90 ? 0 : deg == 0 ? 4 : deg == 30 ? 3 : deg == 45 ? 2 : 1;
}

// Largest region offset at which a facility can still give a finite
// reject bound ((o + 1) w < 90 degrees: 0 for 6 regions, 1 for 12), and
// accept bound ((o - 1) w < 90: 2 and 3).
inline uint32_t reject_reach( uint32_t n )
{
    return ( n + 3 ) / 4 - 2;
}
inline uint32_t accept_reach( uint32_t n )
{
    return reject_reach( n ) + 2;
}

// k-th smallest of value(d2, o) over the recorded runs popped[t * stride,
// t * stride + count[t]) of the regions t within `reach` of s (o the offset
// of t from s), each run ascending: a (2 reach + 1)-way merge, O(min(k,
// |F|)). INT64_MAX when fewer than k facilities bound s at all.
template <class Value>
int64_t merge_kth( const int64_t* popped, size_t stride, const uint32_t* count, uint32_t k, uint32_t n, uint32_t s,
                   uint32_t reach, const Value& value )
{
    uint32_t pos[2 * kMaxRegions + 1] = { 0 };
    int64_t  v                        = INT64_MAX;
    for( uint32_t taken = 0; taken < k; ++taken )
    {
        int best = -1;
        v        = INT64_MAX;
        for( uint32_t i = 0; i <= 2 * reach; ++i )  // runs s, s+1, s-1, s+2, s-2, ... (reach < n/2)
        {
            const uint32_t o = ( i + 1 ) / 2;
            const uint32_t t = i % 2 ? ( s + o ) % n : ( s + n - o ) % n;
            if( pos[i] == count[t] )
                continue;
            const int64_t c = value( popped[t * stride + pos[i]], o );
            if( c < v )
            {
                v    = c;
                best = int( i );
            }
        }
        if( best < 0 )
            return INT64_MAX;
        ++pos[best];
    }
    return v;
}

template <class T, class Region, class Visit>
void walk( const T& t, RegionScratch& sc, Point2u q, uint32_t k, uint32_t n, const Region& region, const Visit& visit )
{
    const uint32_t all      = ( 1u << n ) - 1;
    uint32_t       count[kMaxRegions] = { 0 };
    uint32_t       frozen   = 0;
    sc.heap.clear();
    if( !t.empty() )
        heap_push( sc.heap, { 0, t.ref( t.root() ), 0 } );
    while( !sc.heap.empty() && frozen != all )
    {
        const Entry e = heap_pop( sc.heap );
        if( t.is_node( e.id ) )
        {
            const auto nd = t.node( e.id );
            if( !( cover_mask( q, t.box( nd ), region, n ) & ~frozen ) )
                continue;
            const uint32_t m = t.count( nd );
            if( t.is_leaf( nd ) )
            {
                const auto pts = t.points( nd );
                for( uint32_t i = 0; i < m; ++i )
                {
                    const Point2u p  = t.point( pts, i );
                    const int64_t dx = coord_diff( p.x, q.x ), dy = coord_diff( p.y, q.y );
                    const int64_t dx2 = dx * dx, dy2 = dy * dy, d2 = dx2 + dy2;
                    if( d2 == 0 )
                        continue;
                    const uint8_t s = uint8_t( region( dx, dy, dx2, dy2 ) );
                    if( count[s] < k )
                        heap_push( sc.heap, { d2, t.ref( pts, i ), s } );
                }
            }
            else
            {
                const auto ch = t.children( nd );
                for( uint32_t i = 0; i < m; ++i )
                {
                    const auto c = t.child( ch, i );
                    heap_push( sc.heap, { mindist2( q, t.box( c ) ), t.ref( c ), 0 } );
                }
            }
        }
        else if( count[e.region] < k )  // facilities queued before their region froze still pop
        {
            visit( uint32_t( e.region ), count[e.region], e.d2 );
            if( ++count[e.region] == k )
                frozen |= 1u << e.region;
        }
    }
}

}  // namespace region_detail

// The traversal: visit( region, c, d2 ) for each facility taken, nearest
// first, c being how many its region took before it (c < k).
// `region( dx, dy, dx2, dy2 )` maps a direction from q to its region.
template <class Region, class Visit>
void region_walk( const Tree& t, RegionScratch& sc, Point2u q, uint32_t k, uint32_t n, const Region& region,
                  const Visit& visit )
{
    std::visit( [&]( const auto& x ) { region_detail::walk( x, sc, q, k, n, region, visit ); }, t );
}

// Per-region radii from region offsets alone (integer arithmetic).
template <class Region>
void quant_region_radii( const Tree& t, RegionScratch& sc, Point2u q, uint32_t k, uint32_t n, const Region& region,
                         int64_t* reject2, int64_t* accept2 )
{
    using namespace region_detail;
    uint32_t     count[kMaxRegions] = { 0 };
    // A region records at most min(k, |F|) facilities, so that is the
    // stride: a k above |F| costs no more memory than |F| does.
    const size_t stride             = std::min<size_t>( k, point_count( t ) );
    if( sc.popped.size() < n * stride )  // a k larger than any before
        sc.popped.resize( n * stride );
    region_walk( t, sc, q, k, n, region, [&]( uint32_t s, uint32_t before, int64_t d2 ) {
        sc.popped[s * stride + before] = d2;
        count[s]                       = before + 1;
    } );
    for( uint32_t s = 0; s < n; ++s )
    {
        reject2[s] = merge_kth( sc.popped.data(), stride, count, k, n, s, reject_reach( n ), [n]( int64_t d2, uint32_t o ) {
            const int64_t den = quant_den( o + 1, n );  // maxAngle <= (o + 1) w
            return den ? ( d2 + den - 1 ) / den : INT64_MAX;
        } );
        accept2[s] = merge_kth( sc.popped.data(), stride, count, k, n, s, accept_reach( n ), [n]( int64_t d2, uint32_t o ) {
            const int64_t den = quant_den( o ? o - 1 : 0, n );  // minAngle >= (o - 1) w
            return den ? d2 / den : INT64_MAX;
        } );
    }
}

}  // namespace rknn
