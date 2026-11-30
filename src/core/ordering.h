// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The user order every method sees (driver flag --order). Applied by the
// driver after reading the .rtree file and before build(), untimed,
// identically for every method, and recorded in the CSV's `order` column.
//
// Only users move: facility positions are query ids (--nq) and stay as in the
// file. user_ids travel with users, so results stay comparable across
// orders through ids (result_hash, result_ids, --verify reports), and the user
// R-tree's leaves are remapped to the new positions.
#include <cstdint>
#include <string_view>
#include <vector>

#include "core/dataset.h"

namespace rknn {

enum class UserOrder
{
    File,    // as in the dataset file
    Morton,  // Morton (Z-order) curve, 16 bits per axis over the frame: coherent rays
};

const char* to_string( UserOrder order );
bool        parse_user_order( std::string_view name, UserOrder& order );

void order_users( Dataset& ds, UserOrder order );

// Positions 0 .. points.size() - 1 in Morton order over the frame, ties by
// position: the permutation order_users applies to the users. On its own
// for rknn-index-stats, which times it without the user tree's remap.
std::vector<uint32_t> morton_order( const std::vector<Point2u>& points, const Frame& frame );

}  // namespace rknn
