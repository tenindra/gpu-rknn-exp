// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// TPL++ filtering (Yang, Cheema, Lin, Wang, VLDB 2015, Section 3.3):
// Algorithm 1 (isFiltered) + Optimization 2 (every reached facility joins
// S_fil), shared by cpu-tplpp and Tplpp (tplpp.h).
//
// Best-first walk over the facility tree (d2 == 0 excluded). A node is
// skipped when Algorithm 1 covers it with S_fil: facilities whose pruned
// half-plane holds the whole box count one; the rest trim the box in S_fil
// order (TPL's kTrim: the bounding box of what a half-plane leaves),
// counting one and restarting from the whole box whenever the trimmed box
// is wholly pruned (covered at k). cpu-tplpp retains skipped nodes so every
// facility is in S_fil, in a skipped node, or at q. Exact int64
// (core/tolerance.h, shared/bisector_box.h) with trimmed bounds rounded
// outward so the box stays a superset.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/exact.h"
#include "index/tree.h"
#include "shared/bisector_box.h"

namespace rknn {

// kSkipped: keep the facility nodes Algorithm 1 skipped (cpu-tplpp's rounds
// open them) or only skip them (the TPL++ pruner uses S_fil alone; the list
// would be work a timed query pays for nothing).
template <bool kSkipped = true>
struct TplppFilter
{
    // A facility's bisector with q in the doubled frame relative to q
    // (shared/influence_zone.h has the same form): a X + b Y > c is the side
    // where the facility is strictly closer than q.
    struct Bisector
    {
        int64_t a, b, c;
    };
    // A box in the doubled frame relative to q.
    struct DBox
    {
        int64_t x0, x1, y0, y1;
    };

    // Output of run(): S_fil as bisectors, nearest first, and, if kSkipped,
    // the facility nodes Algorithm 1 skipped (index/tree.h's TreeRef).
    std::vector<Bisector> sfil;
    std::vector<TreeRef>  skipped;

    // Scratch reused across queries (method.h), each reserved for its bound
    // in the tree: S_fil and the straddlers are facilities, the skipped
    // entries nodes, the heap both.
    void reserve( const Tree& t )
    {
        sfil.reserve( point_count( t ) );
        if( kSkipped )
            skipped.reserve( node_count( t ) );
        heap_.reserve( node_count( t ) + point_count( t ) );
        straddle_.reserve( point_count( t ) );
    }

    static DBox dbox( const Box& b, Point2u q )
    {
        return { 2 * coord_diff( b.lo.x, q.x ), 2 * coord_diff( b.hi.x, q.x ), 2 * coord_diff( b.lo.y, q.y ),
                 2 * coord_diff( b.hi.y, q.y ) };
    }

    static int classify( const Bisector& l, const DBox& b )
    {
        return classify_box( l.a, l.b, l.c, b.x0, b.x1, b.y0, b.y1 );  // shared/bisector_box.h
    }

    // The bounding box of the part of b that the facility does not prune,
    // a X + b Y <= c: along X the bound is (c - b Y*) / a with Y* where b Y is
    // smallest, an upper bound when a > 0 and a lower one when a < 0, rounded
    // outward; likewise along Y. Both from the box as it was, as kTrim does.
    static void trim( const Bisector& l, DBox& b )
    {
        const int64_t ys = l.b > 0 ? b.y0 : b.y1, xs = l.a > 0 ? b.x0 : b.x1;
        DBox          t  = b;
        if( l.a > 0 )
            t.x1 = std::min( b.x1, ceil_div( l.c - l.b * ys, l.a ) );
        else if( l.a < 0 )
            t.x0 = std::max( b.x0, floor_div( l.c - l.b * ys, l.a ) );
        if( l.b > 0 )
            t.y1 = std::min( b.y1, ceil_div( l.c - l.a * xs, l.b ) );
        else if( l.b < 0 )
            t.y0 = std::max( b.y0, floor_div( l.c - l.a * xs, l.b ) );
        b = t;
    }

    // Algorithm 1: count_in facilities already hold the whole box; the n
    // facilities in fac (S_fil indices, in S_fil order) trim it in turn, each
    // that holds the whole trimmed box counting one and restarting the box.
    // Stops at k.
    uint32_t covered( const DBox& box, uint32_t count_in, const uint32_t* fac, size_t n, uint32_t k ) const
    {
        uint32_t count = count_in;
        DBox     t     = box;
        for( size_t i = 0; i < n && count < k; ++i )
        {
            const Bisector& l = sfil[fac[i]];
            const int       c = classify( l, t );
            if( c == kIn )
            {
                ++count;
                t = box;
            }
            else if( c == kStraddle )
                trim( l, t );
        }
        return count;
    }

    // The filtering for (q, k): fills sfil and, if kSkipped, skipped.
    void run( const Tree& t, Point2u q, uint32_t k )
    {
        std::visit( [&]( const auto& x ) { walk( x, q, k ); }, t );
    }

    template <class T>
    void walk( const T& t, Point2u q, uint32_t k )
    {
        auto later = []( const Entry& a, const Entry& b ) { return a.d2 > b.d2; };
        sfil.clear();
        skipped.clear();
        heap_.clear();
        if( !t.empty() )
            heap_.push_back( { 0, t.ref( t.root() ) } );
        while( !heap_.empty() )
        {
            std::pop_heap( heap_.begin(), heap_.end(), later );
            const Entry e = heap_.back();
            heap_.pop_back();
            if( !t.is_node( e.id ) )
            {
                const Point2u f = t.point( e.id );
                const int64_t a = coord_diff( f.x, q.x ), b = coord_diff( f.y, q.y );
                sfil.push_back( { a, b, a * a + b * b } );
                continue;
            }
            const auto     nd    = t.node( e.id );
            const DBox     box   = dbox( t.box( nd ), q );
            uint32_t       count = 0;
            straddle_.clear();
            for( uint32_t i = 0; i < sfil.size() && count < k; ++i )
            {
                const int c = classify( sfil[i], box );
                if( c == kIn )
                    ++count;
                else if( c == kStraddle )
                    straddle_.push_back( i );
            }
            if( count < k )
                count = covered( box, count, straddle_.data(), straddle_.size(), k );
            if( count >= k )
            {
                if constexpr( kSkipped )
                    skipped.push_back( e.id );
                continue;
            }
            const uint32_t m = t.count( nd );
            if( t.is_leaf( nd ) )
            {
                const auto pts = t.points( nd );
                for( uint32_t i = 0; i < m; ++i )
                {
                    const int64_t d2 = dist2( t.point( pts, i ), q );
                    if( d2 != 0 )
                    {
                        heap_.push_back( { d2, t.ref( pts, i ) } );
                        std::push_heap( heap_.begin(), heap_.end(), later );
                    }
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
        }
    }

private:
    static int64_t floor_div( int64_t n, int64_t d )
    {
        const int64_t q = n / d, r = n % d;
        return r != 0 && ( ( r < 0 ) != ( d < 0 ) ) ? q - 1 : q;
    }

    static int64_t ceil_div( int64_t n, int64_t d )
    {
        const int64_t q = n / d, r = n % d;
        return r != 0 && ( ( r < 0 ) == ( d < 0 ) ) ? q + 1 : q;
    }

    // The best-first heap (facility nodes and facilities, index/tree.h) and
    // the S_fil indices straddling the popped node.
    struct Entry
    {
        int64_t d2;
        TreeRef id;
    };
    std::vector<Entry>    heap_;
    std::vector<uint32_t> straddle_;
};

}  // namespace rknn
