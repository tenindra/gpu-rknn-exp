// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Pointer-based R*-tree (Beckmann, Kriegel, Schneider, Seeger, SIGMOD 1990)
// for bulk-vs.-pointer comparisons (index/rtree.h elsewhere). Built offline
// via `rknn-build-rtree --pointer` by one-at-a-time insertion in position
// order (departures from the paper in pointer_rtree.cpp): a non-root node
// holds m - 1 to M entries, m = floor(0.4 (M + 1)) (2 to 8 at fanout 8),
// and the tree depends on insertion order.
//
// Pointer-linked heap layout (each object its own `new`, allocated in
// load()'s order): Node -> separate Box and Entry** pointer array -> child
// Nodes or leaf Entry objects (each with its own degenerate Box). Every
// child box and leaf point thus traverses three pointers (where RTree keeps
// them inline). Walked via index/tree.h templates, through the child
// pointers; `nodes_` holds the nodes breadth-first, for cpu-tplpp's
// node_at(), write(), remap_positions(), bytes() and freeing, and no walk
// descends through it.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/types.h"
#include "index/box.h"
#include "index/rtree.h"

namespace rknn {

class PointerRTree
{
public:
    using Params = RTree::Params;

    // A point of a leaf, and the base of Node.
    struct Entry
    {
        int64_t id;     // a point: its position in the point set; a node: its number (nodes_)
        Box*    mbr;    // allocated apart; a point's is the point twice
        int64_t count;  // points below: 1 for a point
    };

    // A node, with its entries: a leaf's points or its child nodes.
    struct Node : Entry
    {
        int64_t level;    // 0: a leaf
        int64_t size;     // entries
        Entry** entries;  // allocated apart: a leaf's points, or the child nodes (each a Node)
    };

    Params params;

    PointerRTree() = default;
    PointerRTree( PointerRTree&& other ) noexcept;
    PointerRTree& operator=( PointerRTree&& other ) noexcept;
    PointerRTree( const PointerRTree& )            = delete;
    PointerRTree& operator=( const PointerRTree& ) = delete;
    ~PointerRTree();

    // R*-tree insertion of points 0 .. points.size()-1 in that order, then
    // the objects made as read() makes them. Throws std::invalid_argument
    // if params.fanout < 2.
    static PointerRTree build( const std::vector<Point2u>& points, const Params& params );

    // Binary (de)serialisation at the current position of an open .rtree
    // file (index/rtree_file.cpp): the nodes breadth-first. read() takes
    // the file's points, which the entries' boxes are made from, checks the
    // tree (every count, level, box and point) and throws if it is
    // malformed.
    void                write( std::FILE* f ) const;
    static PointerRTree read( std::FILE* f, const std::vector<Point2u>& points );

    // As RTree::remap_positions: the points' positions in the entries.
    void remap_positions( const std::vector<uint32_t>& new_position );

    // The bytes its objects occupy (rknn-index-stats): nodes, boxes,
    // entries and the arrays of pointers, and `nodes_`; not the
    // allocator's own headers.
    uint64_t bytes() const;

    bool     empty() const { return root_ == nullptr; }
    uint32_t height() const { return root_ ? uint32_t( root_->level ) : 0; }  // as RTree::height

    // The walks' interface (index/tree.h). A node is a pointer to it, and a
    // node's children and a leaf's points its array of pointers; a TreeRef
    // is a node's address, or a point's Entry's address with the low bit
    // set (every object is at least 8-byte aligned).
    using NodeRef = const Node*;
    struct Children
    {
        Entry* const* first;
    };
    struct Points
    {
        Entry* const* first;
    };
    NodeRef    root() const { return root_; }
    size_t     node_count() const { return nodes_.size(); }
    size_t     size() const { return points_; }
    bool       is_leaf( NodeRef n ) const { return n->level == 0; }
    uint32_t   count( NodeRef n ) const { return uint32_t( n->size ); }
    const Box& box( NodeRef n ) const { return *n->mbr; }
    uint32_t   id( NodeRef n ) const { return uint32_t( n->id ); }
    NodeRef    node_at( uint32_t id ) const { return nodes_[id]; }
    Children   children( NodeRef n ) const { return { n->entries }; }
    NodeRef    child( Children c, uint32_t i ) const { return static_cast<const Node*>( c.first[i] ); }
    Points     points( NodeRef n ) const { return { n->entries }; }
    Point2u    point( Points p, uint32_t i ) const { return p.first[i]->mbr->lo; }
    uint32_t   position( Points p, uint32_t i ) const { return uint32_t( p.first[i]->id ); }
    TreeRef    ref( NodeRef n ) const { return reinterpret_cast<uintptr_t>( n ); }
    TreeRef    ref( Points p, uint32_t i ) const { return reinterpret_cast<uintptr_t>( p.first[i] ) | 1u; }
    bool       is_node( TreeRef r ) const { return !( r & 1u ); }
    NodeRef    node( TreeRef r ) const { return reinterpret_cast<NodeRef>( uintptr_t( r ) ); }
    Point2u    point( TreeRef r ) const { return entry( r )->mbr->lo; }
    uint32_t   position( TreeRef r ) const { return uint32_t( entry( r )->id ); }

    // A node as the file holds it: breadth-first from the root, an internal
    // node's children consecutive from `first`, a leaf's points the
    // positions from `first` of the file's position array.
    struct Record
    {
        Box      box;
        uint32_t first, size, level;
    };

private:
    static_assert( sizeof( uintptr_t ) <= sizeof( TreeRef ), "a TreeRef holds an address" );
    static const Entry* entry( TreeRef r ) { return reinterpret_cast<const Entry*>( uintptr_t( r & ~TreeRef( 1 ) ) ); }

    // The objects from well-formed records: read()'s once checked, or
    // build()'s own (pointer_rtree.cpp).
    static PointerRTree load( const std::vector<Record>& records, const std::vector<uint32_t>& positions,
                              const std::vector<Point2u>& points, const Params& params );
    void                free_all();

    Node*              root_   = nullptr;
    std::vector<Node*> nodes_;       // every node by number, breadth-first from the root
    size_t             points_ = 0;
};

}  // namespace rknn
