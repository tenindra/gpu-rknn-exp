// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The tree a point set's .rtree file holds: the bulk-loaded RTree, which
// every experiment uses, or the PointerRTree, for the experiments that
// compare the two (index/rtree_file.h).
//
// Every walk over a tree is a template over it, and both trees give it the
// same inline interface:
//   NodeRef                  a node (a pointer to its RTree::Node or
//                            PointerRTree::Node)
//   empty(), root(), height(), node_count(), size()   (size: the points)
//   is_leaf(n), count(n)     count: children, or a leaf's points
//   box(n)
//   children(n), child(c, i)  an internal node's children, taken once per
//                            node, and its i-th, i < count(n)
//   points(n), point(p, i), position(p, i)   a leaf's points likewise
//   id(n), node_at(id)       a node's number in [0, node_count()), for
//                            per-node arrays
//   ref(n), ref(p, i)        a node, or a leaf's i-th point, as one TreeRef
//   is_node(r), node(r), point(r), position(r)   back from a TreeRef
// A method chooses the instantiation once per query (or per build) with
// std::visit on the Tree; nothing virtual runs inside a walk.
#include <cstdint>
#include <variant>

#include "index/pointer_rtree.h"
#include "index/rtree.h"

namespace rknn {

using Tree = std::variant<RTree, PointerRTree>;

inline uint32_t fanout( const Tree& t )
{
    return std::visit( []( const auto& x ) { return x.params.fanout; }, t );
}

inline size_t node_count( const Tree& t )
{
    return std::visit( []( const auto& x ) { return x.node_count(); }, t );
}

inline size_t point_count( const Tree& t )
{
    return std::visit( []( const auto& x ) { return x.size(); }, t );
}

inline uint32_t height( const Tree& t )
{
    return std::visit( []( const auto& x ) { return x.height(); }, t );
}

}  // namespace rknn
