// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Point files (.pts): one point set per file. Facilities and users always
// live in separate files, produced by tools/gen_dataset.py; each becomes its
// own .rtree file (rknn-build-rtree), and a method run pairs any facility
// file with any user file from the same source.
//
//   <n> <min_x> <min_y> <max_x> <max_y>
//   <id> <x> <y>      (n lines)
//
// Integer coordinates exactly as in the source (DIMACS coordinates may be
// negative). The header's frame is the INPUT's window, not the sample's
// bounding box: the bounding box of every vertex in the DIMACS file, or the
// generation window for uniform points. It need not be tight around the
// points in the file, only contain them, and every file generated from one
// input shares it. Ids are unique within a file.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rknn {

// Inclusive integer window [min_x, max_x] x [min_y, max_y] in source
// coordinates.
struct Frame
{
    int64_t min_x = 0, min_y = 0;
    int64_t max_x = 0, max_y = 0;

    int64_t extent_x() const { return max_x - min_x; }
    int64_t extent_y() const { return max_y - min_y; }
    int64_t max_extent() const { return std::max( extent_x(), extent_y() ); }
    bool    contains( int64_t x, int64_t y ) const
    {
        return x >= min_x && x <= max_x && y >= min_y && y <= max_y;
    }
    bool operator==( const Frame& o ) const
    {
        return min_x == o.min_x && min_y == o.min_y && max_x == o.max_x && max_y == o.max_y;
    }
    bool operator!=( const Frame& o ) const { return !( *this == o ); }
};

// One point set before the coordinate shift (core/point_set.h).
struct RawPoints
{
    Frame                frame;
    std::vector<int64_t> ids;
    std::vector<int64_t> xs, ys;

    std::size_t size() const { return ids.size(); }
};

RawPoints read_points( const std::string& path );

}  // namespace rknn
