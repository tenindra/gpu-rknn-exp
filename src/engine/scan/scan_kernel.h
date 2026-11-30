// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>

#include "core/types.h"

namespace rknn {

// The scan with in-kernel pruning: per user, rejects/accepts(query, u)
// with u = UserRef{ users, i, q }; undecided users scan the facilities with
// displaces(g.u, f, g.r2), g = u.geometry(), stopping at k. With
// NoPruneQuery the tests compile away and this is the plain scan
// (cuda-scan). Blocks of 256. Asynchronous: the result readback that
// follows waits for it. Instantiated in scan_kernel.cu for each Query a
// cuda-scan* method uses.
template <class Query>
void scan_launch( const Query& query, DatasetView d, Point2u q_pt, uint32_t k,
                   uint32_t* d_result_bits );

}  // namespace rknn
