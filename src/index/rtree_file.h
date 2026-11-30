// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The .rtree file: one point set and its R-tree. Written once per point file
// by rknn-build-rtree; a method run reads two of them, one for facilities
// (-f) and one for users (-u), so facility and user counts can be mixed and
// matched without rebuilding anything.
//
// The format is the same for facilities and users (a point set is a point
// set). Layout, version 1 (native byte order and struct layout: the file is
// written and read by the same build):
//   header   magic "RKNNRTRE" (the bulk-loaded RTree) or "RKNNPTRE" (the
//            PointerRTree), uint32 version, uint32 fanout, uint64 n,
//            int64 frame (min_x, min_y, max_x, max_y)
//   ids      n x int64                      point-file order
//   points   n x Point2u (uint32 x, y)      point-file order, shifted
//   tree     RTree::write (params, node and leaf-entry arrays; index/rtree.h)
//            or PointerRTree::write (params, node records and positions;
//            index/pointer_rtree.h)
// read_rtree_file checks that every leaf entry matches its point.
// Provenance is the file name (tools/datasets.py) plus the scripts that
// produced it; nothing else is recorded.
//
// Reading: load everything a method will touch into memory BEFORE build(),
// e.g. read() into vectors. Do not memory-map lazily: the first queries
// would then take page faults inside their timed region (the single warm-up
// query touches only part of a tree). If mapping, use MAP_POPULATE or touch
// every page before returning. Skipping the tree entirely for a method that
// never uses it (the CUDA scan) is fine.
#include <string>

#include "core/point_set.h"

namespace rknn {

void write_rtree_file( const std::string& path, const PointSet& set );

// PointSet::name is the file stem. Throws on a bad magic or version.
PointSet read_rtree_file( const std::string& path );

}  // namespace rknn
