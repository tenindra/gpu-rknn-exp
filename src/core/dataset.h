// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/point_set.h"
#include "core/types.h"
#include "index/tree.h"

namespace rknn {

// One RkNN instance as the methods see it: a facility point set and a user
// point set, each with its R-tree, from two .rtree files that
// rknn-build-rtree wrote independently. Any facility file can be paired with
// any user file from the same source; no method builds a tree.
//
// Positions: facilities are in facility-file order (query ids are facility
// positions). Users are in user-file order unless the driver reorders them
// (core/ordering.h); results are indexed by the current user
// position. Tree leaves refer to these positions.
//
// Both sets share one frame, the input's window (see core/point_set.h):
//     source coordinate = stored coordinate + (frame.min_x, frame.min_y)
// so every coordinate lies in [0, frame.extent_x()] x [0, frame.extent_y()],
// the same box for every pair from one input: a natural fixed box for
// Morton quantisation and float32 error bounds.
struct Dataset
{
    std::string          facilities_name;  // facility .rtree stem
    std::string          users_name;       // user .rtree stem
    std::vector<Point2u> facilities;
    std::vector<Point2u> users;
    std::vector<int64_t> facility_ids;
    std::vector<int64_t> user_ids;
    Frame                frame;
    Tree                 facility_tree;
    Tree                 user_tree;
};

// Pairs two point sets (moved in). Throws if their frames differ: the files
// were generated from different inputs and are not in one coordinate system.
Dataset make_dataset( PointSet&& facilities, PointSet&& users );

}  // namespace rknn
