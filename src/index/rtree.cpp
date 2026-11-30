// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "index/rtree.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace rknn {

namespace {

void validate( const RTree& t, const char* what )
{
    if( t.nodes.empty() )
    {
        if( !t.leaves.empty() )
            throw std::runtime_error( std::string( what ) + ": leaf entries without nodes" );
        return;
    }
    size_t leaf_entries = 0;
    for( size_t i = 0; i < t.nodes.size(); ++i )
    {
        const RTree::Node& n = t.nodes[i];
        if( n.count == 0 || n.count > t.params.fanout || n.is_leaf > 1 )
            throw std::runtime_error( std::string( what ) + ": bad node " + std::to_string( i ) );
        if( n.is_leaf )
        {
            if( size_t( n.first ) + n.count > t.leaves.size() )
                throw std::runtime_error( std::string( what ) + ": leaf " + std::to_string( i ) + " out of range" );
            leaf_entries += n.count;
        }
        else if( size_t( n.first ) + n.count > i )  // children precede their parent
            throw std::runtime_error( std::string( what ) + ": node " + std::to_string( i ) + " children out of range" );
    }
    if( leaf_entries != t.leaves.size() )
        throw std::runtime_error( std::string( what ) + ": leaves cover " + std::to_string( leaf_entries ) +
                                  " entries, not " + std::to_string( t.leaves.size() ) );
}

// =====================================================================
// The bulk load below (Packer: median_count, per_level and packets, and
// the subtree counts in RTree::build) is adapted from Boost.Geometry,
// boost/geometry/index/detail/rtree/pack_create.hpp (Boost 1.83)
// Copyright (c) 2011-2023 Adam Wulkiewicz, Lodz, Poland.
// Copyright (c) 2020 Caian Benedicto, Campinas, Brazil.
// Licensed under the Boost Software License, Version 1.0 (BSL-1.0),
// http://www.boost.org/LICENSE_1_0.txt
// (Modified from the original for integration into this MIT project)
// =====================================================================
// Specialised to points, and chosen over STR tiling by measurement
// (RTree::build in rtree.h has the numbers). Each child subtree of a node at
// depth d holds at most maxc = M^(L-d) entries and at least
// minc = min * M^(L-d-1), min = 3M/10 (Boost's default minimum), L the leaf
// depth. The entries of a node are found top-down: a range that fits one
// subtree is that subtree; a larger range is split at an object median
// (nth_element on one coordinate) that is a multiple of maxc, along the
// longest edge of a hint box that is then halved at its centre for the two
// sides (the hint is not recomputed from the elements: Boost's own caveat
// for skewed data). Every subtree is full except the last ones of a node,
// which hold between minc and maxc.
struct Packer
{
    struct Counts
    {
        size_t maxc, minc;
    };
    struct Ibox
    {
        int64_t lo[2], hi[2];
    };

    const std::vector<Point2u>&           points;
    uint32_t                              M;
    std::vector<uint32_t>&                order;   // permuted in place
    std::vector<std::vector<RTree::Node>> levels;  // [0] root ... [L] leaves; internal `first` is level-local

    // Boost's calculate_median_count: where to split `count` entries so
    // that both sides hold whole subtrees, the right one possibly partial.
    static size_t median_count( size_t count, Counts c )
    {
        size_t n = count / c.maxc, r = count % c.maxc;
        size_t median = ( n / 2 ) * c.maxc;
        if( r != 0 )
        {
            if( c.minc <= r )
                median = ( ( n + 1 ) / 2 ) * c.maxc;
            else
            {
                const size_t rest = count - c.minc;
                n                 = rest / c.maxc;
                r                 = rest % c.maxc;
                if( r == 0 )
                    median = ( ( n + 1 ) / 2 ) * c.maxc;
                else
                    median = n == 0 ? r : ( ( n + 2 ) / 2 ) * c.maxc;
            }
        }
        return median;
    }

    Ibox box_of_range( size_t first, size_t last ) const
    {
        Ibox b{ { INT64_MAX, INT64_MAX }, { INT64_MIN, INT64_MIN } };
        for( size_t i = first; i < last; ++i )
        {
            const Point2u p = points[order[i]];
            b.lo[0]         = std::min<int64_t>( b.lo[0], p.x );
            b.lo[1]         = std::min<int64_t>( b.lo[1], p.y );
            b.hi[0]         = std::max<int64_t>( b.hi[0], p.x );
            b.hi[1]         = std::max<int64_t>( b.hi[1], p.y );
        }
        return b;
    }

    // Boost's per_level: the node for [first, last) at `depth`.
    void per_level( size_t first, size_t last, const Ibox& hint, Counts c, size_t depth )
    {
        if( c.maxc <= 1 )  // a leaf
        {
            const Ibox b = box_of_range( first, last );
            levels[depth].push_back( { { { uint32_t( b.lo[0] ), uint32_t( b.lo[1] ) }, { uint32_t( b.hi[0] ), uint32_t( b.hi[1] ) } },
                                       uint32_t( first ), uint16_t( last - first ), 1 } );
            return;
        }
        const Counts next{ c.maxc / M, c.minc / M };
        const size_t child_start = levels[depth + 1].size();
        packets( first, last, hint, c, next, depth );
        const size_t nchildren = levels[depth + 1].size() - child_start;
        RTree::Box   box       = levels[depth + 1][child_start].box;
        for( size_t i = 1; i < nchildren; ++i )
            box = box_union( box, levels[depth + 1][child_start + i].box );
        levels[depth].push_back( { box, uint32_t( child_start ), uint16_t( nchildren ), 0 } );
    }

    // Boost's per_level_packets: split [first, last) into subtrees of at
    // most c.maxc entries, each a child of the node at `depth`.
    void packets( size_t first, size_t last, const Ibox& hint, Counts c, Counts next, size_t depth )
    {
        const size_t count = last - first;
        if( count <= c.maxc )
        {
            per_level( first, last, hint, next, depth + 1 );
            return;
        }
        const size_t median = first + median_count( count, c );
        const int    dim    = hint.hi[1] - hint.lo[1] > hint.hi[0] - hint.lo[0] ? 1 : 0;
        std::nth_element( order.begin() + first, order.begin() + median, order.begin() + last,
                          [&]( uint32_t a, uint32_t b ) {
                              return dim ? points[a].y < points[b].y : points[a].x < points[b].x;
                          } );
        const int64_t centre = hint.lo[dim] + ( hint.hi[dim] - hint.lo[dim] ) / 2;
        Ibox          left = hint, right = hint;
        left.hi[dim]  = centre;
        right.lo[dim] = centre;
        packets( first, median, left, c, next, depth );
        packets( median, last, right, c, next, depth );
    }
};

}  // namespace

RTree RTree::build( const std::vector<Point2u>& points, const Params& params )
{
    if( params.fanout < 2 )
        throw std::invalid_argument( "R-tree fanout must be at least 2 (got " +
                                     std::to_string( params.fanout ) + ")" );
    RTree tree;
    tree.params = params;
    const uint32_t M = params.fanout;
    const size_t   n = points.size();
    if( n == 0 )
        return tree;
    std::vector<uint32_t> order( n );
    for( uint32_t i = 0; i < n; ++i )
        order[i] = i;

    // Boost's calculate_subtree_elements_counts.
    size_t          L = 0;
    Packer::Counts  c{ 1, 1 };
    for( size_t smax = M; smax < n; smax *= M, ++L )
        c.maxc = smax;
    const size_t min_fill = std::max<size_t>( 1, ( size_t( M ) * 3 ) / 10 );
    c.minc                = min_fill * ( c.maxc / M );

    Packer p{ points, M, order, std::vector<std::vector<RTree::Node>>( L + 1 ) };
    p.per_level( 0, n, p.box_of_range( 0, n ), c, 0 );

    tree.leaves.reserve( n );
    for( uint32_t i : order )
        tree.leaves.push_back( { points[i], i } );
    // Layout: leaves first, root last; an internal node's `first` becomes
    // the global index of its first child.
    uint32_t below_start = 0;
    for( size_t depth = L + 1; depth-- > 0; )
    {
        const uint32_t start = uint32_t( tree.nodes.size() );
        for( RTree::Node nd : p.levels[depth] )
        {
            if( !nd.is_leaf )
                nd.first += below_start;
            tree.nodes.push_back( nd );
        }
        below_start = start;
    }
    // Not validated: read() checks a tree from a file, and the tests check
    // built trees through write() and read().
    return tree;
}

uint32_t RTree::height() const
{
    // Every child precedes its parent in `nodes` (the bulk load appends a
    // node after its subtrees), so one pass from the root assigns depths.
    std::vector<uint32_t> depth( nodes.size(), 0 );
    uint32_t              height = 0;
    for( uint32_t i = uint32_t( nodes.size() ); i-- > 0; )
    {
        const Node& nd = nodes[i];
        height         = std::max( height, depth[i] );
        if( !nd.is_leaf )
            for( uint32_t c = nd.first; c < nd.first + nd.count; ++c )
                depth[c] = depth[i] + 1;
    }
    return height;
}

void RTree::write( std::FILE* f ) const
{
    // A Node has a padding byte after is_leaf. Each node goes out field by
    // field into zeroed bytes, so that byte is 0 and the same tree always
    // makes the same file; the layout read() takes is unchanged.
    std::vector<unsigned char> node_bytes( nodes.size() * sizeof( Node ), 0 );
    for( size_t i = 0; i < nodes.size(); ++i )
    {
        unsigned char* const out = node_bytes.data() + i * sizeof( Node );
        std::memcpy( out + offsetof( Node, box ), &nodes[i].box, sizeof( Node::box ) );
        std::memcpy( out + offsetof( Node, first ), &nodes[i].first, sizeof( Node::first ) );
        std::memcpy( out + offsetof( Node, count ), &nodes[i].count, sizeof( Node::count ) );
        std::memcpy( out + offsetof( Node, is_leaf ), &nodes[i].is_leaf, sizeof( Node::is_leaf ) );
    }
    const uint64_t counts[2] = { nodes.size(), leaves.size() };
    if( std::fwrite( &params, sizeof params, 1, f ) != 1 || std::fwrite( counts, sizeof counts, 1, f ) != 1 ||
        ( !nodes.empty() && std::fwrite( node_bytes.data(), 1, node_bytes.size(), f ) != node_bytes.size() ) ||
        ( !leaves.empty() && std::fwrite( leaves.data(), sizeof( LeafEntry ), leaves.size(), f ) != leaves.size() ) )
        throw std::runtime_error( "RTree::write: write failed" );
}

RTree RTree::read( std::FILE* f )
{
    RTree    t;
    uint64_t counts[2];
    if( std::fread( &t.params, sizeof t.params, 1, f ) != 1 || std::fread( counts, sizeof counts, 1, f ) != 1 )
        throw std::runtime_error( "RTree::read: truncated tree" );
    t.nodes.resize( size_t( counts[0] ) );
    t.leaves.resize( size_t( counts[1] ) );
    if( ( !t.nodes.empty() && std::fread( t.nodes.data(), sizeof( Node ), t.nodes.size(), f ) != t.nodes.size() ) ||
        ( !t.leaves.empty() && std::fread( t.leaves.data(), sizeof( LeafEntry ), t.leaves.size(), f ) != t.leaves.size() ) )
        throw std::runtime_error( "RTree::read: truncated tree" );
    validate( t, "RTree::read" );
    return t;
}

void RTree::remap_positions( const std::vector<uint32_t>& new_position )
{
    if( new_position.size() != leaves.size() )
        throw std::invalid_argument( "RTree::remap_positions: permutation size does not match the tree" );
    for( LeafEntry& e : leaves )
        e.position = new_position[e.position];
}

}  // namespace rknn
