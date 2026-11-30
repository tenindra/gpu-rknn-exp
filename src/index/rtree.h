// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Static bulk-loaded R-tree (Boost.Geometry packing; see build()), built
// offline by rknn-build-rtree (index/rtree_file.h) so query runs never
// build a tree. Pointer-tree comparisons use index/pointer_rtree.h.
//
// Plain data structure with inline template accessors (index/tree.h,
// shared with PointerRTree): each method interleaves custom pruning with
// traversal, so a generic traversal API would neither fit nor inline across
// translation units. Only untimed operations live in rtree.cpp.
//
// Contiguous, pointer-free layout (exact shifted coordinates, index/box.h):
//   * nodes:  leaves first, root LAST (nodes.size() - 1); children/leaves
//             are consecutive via (first, count). count is a run-time value
//             <= params.fanout, so traversals never assume a fanout.
//   * leaves: point coordinates copied inline (avoiding indirect point
//             lookups during leaf scans) plus point-set position, which is
//             what result bits and query ids refer to.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/exact.h"
#include "core/types.h"
#include "index/box.h"

namespace rknn {

// A node or a point of a tree in one integer, for the best-first heaps that
// hold both (index/tree.h).
using TreeRef = uint64_t;

struct RTree
{
    // Build parameters, chosen per tree (rknn-build-rtree --fanout, required)
    // and stored in the .rtree file. Nothing may assume a value: the fanout
    // is a parameter so that it can be studied.
    struct Params
    {
        uint32_t fanout = 0;  // children per node and points per leaf; >= 2
    };

    using Box = rknn::Box;

    struct Node
    {
        Box      box;
        uint32_t first;    // leaf: index into leaves; internal: index into nodes
        uint16_t count;    // entries (<= params.fanout)
        uint8_t  is_leaf;
    };

    struct LeafEntry
    {
        Point2u  p;         // copy of the point's coordinates
        uint32_t position;  // index into the point set (result bit, query id)
    };

    Params                 params;
    std::vector<Node>      nodes;
    std::vector<LeafEntry> leaves;

    bool        empty() const { return nodes.empty(); }
    uint32_t    height() const;  // the leaf depth: 0 when the root is a leaf (rtree.cpp)

    // The walks' interface (index/tree.h). A node is a pointer to its Node
    // (the root is the last), a node's children a pointer to the first and
    // a leaf's points a pointer to its first entry, so that a walk's loop
    // over a node's entries is the loop over an array it would write by
    // hand. A TreeRef is a node's address, or a leaf entry's address with
    // the low bit set (both are 4-byte aligned).
    using NodeRef = const Node*;
    struct Children
    {
        const Node* first;
    };
    struct Points
    {
        const LeafEntry* first;
    };
    NodeRef    root() const { return &nodes.back(); }
    size_t     node_count() const { return nodes.size(); }
    size_t     size() const { return leaves.size(); }
    bool       is_leaf( NodeRef n ) const { return n->is_leaf; }
    uint32_t   count( NodeRef n ) const { return n->count; }
    const Box& box( NodeRef n ) const { return n->box; }
    uint32_t   id( NodeRef n ) const { return uint32_t( n - nodes.data() ); }
    NodeRef    node_at( uint32_t id ) const { return &nodes[id]; }
    Children   children( NodeRef n ) const { return { nodes.data() + n->first }; }
    NodeRef    child( Children c, uint32_t i ) const { return c.first + i; }
    Points     points( NodeRef n ) const { return { leaves.data() + n->first }; }
    Point2u    point( Points p, uint32_t i ) const { return p.first[i].p; }
    uint32_t   position( Points p, uint32_t i ) const { return p.first[i].position; }
    TreeRef    ref( NodeRef n ) const { return reinterpret_cast<uintptr_t>( n ); }
    TreeRef    ref( Points p, uint32_t i ) const { return reinterpret_cast<uintptr_t>( p.first + i ) | 1u; }
    bool       is_node( TreeRef r ) const { return !( r & 1u ); }
    NodeRef    node( TreeRef r ) const { return reinterpret_cast<NodeRef>( uintptr_t( r ) ); }
    Point2u    point( TreeRef r ) const { return leaf( r )->p; }
    uint32_t   position( TreeRef r ) const { return leaf( r )->position; }

    // Bulk load (rtree.cpp): Boost.Geometry's packing, top-down object
    // median splits along the longest edge of a hint box. Chosen over
    // Sort-Tile-Recursive: same node count and fill, but sibling boxes
    // overlap far less (about 5-10% of pairs at the internal levels instead
    // of about 50%), so every traversal visits 15-30% fewer nodes.
    // Leaves refer to positions 0 .. points.size()-1 of `points`.
    // Throws std::invalid_argument if params.fanout < 2.
    static RTree build( const std::vector<Point2u>& points, const Params& params );

    // Binary (de)serialisation at the current position of an open .rtree
    // file; index/rtree_file.cpp decides where in the file a tree goes.
    void         write( std::FILE* f ) const;
    static RTree read( std::FILE* f );

    // The indexed points were permuted (--order): position i is now
    // new_position[i]. Rewrites the positions stored in the leaves; the
    // coordinates and the tree shape are unchanged.
    void remap_positions( const std::vector<uint32_t>& new_position );

private:
    static const LeafEntry* leaf( TreeRef r ) { return reinterpret_cast<const LeafEntry*>( uintptr_t( r & ~TreeRef( 1 ) ) ); }
};

}  // namespace rknn
