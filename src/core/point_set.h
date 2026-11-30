// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/points.h"
#include "core/types.h"
#include "index/tree.h"

namespace rknn {

// One point set and its R-tree (index/rtree_file.h; RTree or PointerRTree,
// index/tree.h). Points stay in point-file order, shifted to the input
// frame's minimum corner:
//     source coordinate = stored coordinate + (frame.min_x, frame.min_y)
// so every stored coordinate lies in [0, frame extent]. Pairing two point
// sets requires identical frames (core/points.h, make_dataset).
struct PointSet
{
    std::string          name;  // .rtree file stem, e.g. "USA_usr_n1000000_s1_fanout32"
    Frame                frame;
    std::vector<Point2u> points;
    std::vector<int64_t> ids;   // ids as in the point file
    Tree                 tree;
};

// Every stored coordinate is < kMaxCoordinate = 2^26:
//   * any coordinate difference fits in int32 (core/exact.h);
//   * every squared distance is < 2 * 2^52 = 2^53 (exact in int64 & double);
//   * difference products (cross products, doubled bisectors) fit in int64.
// At 1e-5 degree (tools/gen_dataset.py), USA spans ~5.8M x 2.4M (< 2^23)
// and the whole globe (3.6e7) fits under 2^26; wider inputs are rejected.
constexpr int64_t kMaxCoordinate = int64_t( 1 ) << 26;

// Every point set has < kMaxPoints = 2^31 points: the CUDA pre-pass passes
// the count to CUB as `int` (engine/rt/rt_prepass.cu), while leaf indices,
// DeviceDataset and bitmask words use uint32_t (USA users: ~24M).
constexpr uint64_t kMaxPoints = uint64_t( 1 ) << 31;

// Throws unless the frame is non-empty, both extents are below
// kMaxCoordinate and n is below kMaxPoints: the checks make_point_set and
// read_rtree_file share.
void check_frame_and_count( const std::string& name, const Frame& frame, uint64_t n );

// The points shifted into the file's frame, tree left empty
// (rknn-build-rtree builds it next).
//
// Why shift: coordinates become non-negative (unsigned arithmetic and
// Morton indexing without offsets), and every float32 value derived from
// them (ray origins, scene vertices) is at most the frame's extent rather
// than its raw magnitude. RkNN is translation invariant and the shift is
// exact integer arithmetic, so answers are unchanged.
//
// Throws if check_frame_and_count does, if a point lies outside the frame,
// or if an id repeats (result hashes identify users by id).
PointSet make_point_set( std::string name, const RawPoints& raw );

}  // namespace rknn
