// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

namespace rknn {

// A command-line count (k, --nq, --fanout): decimal digits only,
// no sign or space, at most UINT32_MAX. Narrowing std::stoul to uint32_t
// without checks would turn "-1" into 4294967295 and 4294967297 into 1.
// Throws std::invalid_argument or std::out_of_range otherwise.
inline uint32_t parse_u32( const std::string& s )
{
    if( s.empty() || s.find_first_not_of( "0123456789" ) != std::string::npos )
        throw std::invalid_argument( "'" + s + "' is not a non-negative integer" );
    const unsigned long long v = std::stoull( s );
    if( v > UINT32_MAX )
        throw std::out_of_range( "'" + s + "' is above 4294967295" );
    return uint32_t( v );
}

}  // namespace rknn
