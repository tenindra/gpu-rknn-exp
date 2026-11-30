// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "core/queries.h"

namespace rknn {

std::vector<uint32_t> query_facilities( uint32_t n_facilities, uint32_t n )
{
    std::vector<uint32_t> pos( n_facilities == 0 ? 0 : n );
    for( size_t i = 0; i < pos.size(); ++i )
        pos[i] = uint32_t( i % n_facilities );
    return pos;
}

}  // namespace rknn
