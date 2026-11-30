// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "core/ordering.h"

#include <algorithm>

namespace rknn {

const char* to_string( UserOrder order )
{
    switch( order )
    {
    case UserOrder::File:
        return "file";
    case UserOrder::Morton:
        return "morton";
    }
    return "?";
}

bool parse_user_order( std::string_view name, UserOrder& order )
{
    if( name == "file" )
        order = UserOrder::File;
    else if( name == "morton" )
        order = UserOrder::Morton;
    else
        return false;
    return true;
}

namespace {

// Spreads the 16 low bits of v to the even bit positions.
uint32_t spread16( uint32_t v )
{
    v &= 0xFFFFu;
    v = ( v | ( v << 8 ) ) & 0x00FF00FFu;
    v = ( v | ( v << 4 ) ) & 0x0F0F0F0Fu;
    v = ( v | ( v << 2 ) ) & 0x33333333u;
    v = ( v | ( v << 1 ) ) & 0x55555555u;
    return v;
}

// 16 bits per axis, quantised over the frame (the input's window, so a
// user has the same key in every user file from that input); exact
// integer arithmetic. Extent 0 maps everything to 0.
uint32_t morton_key( Point2u p, const Frame& f )
{
    const uint64_t ex = uint64_t( f.extent_x() ), ey = uint64_t( f.extent_y() );
    const uint32_t qx = ex ? uint32_t( uint64_t( p.x ) * 65535u / ex ) : 0;
    const uint32_t qy = ey ? uint32_t( uint64_t( p.y ) * 65535u / ey ) : 0;
    return spread16( qx ) | ( spread16( qy ) << 1 );
}

}  // namespace

std::vector<uint32_t> morton_order( const std::vector<Point2u>& points, const Frame& frame )
{
    // Sort positions by (Morton key, position): the tie-break makes the
    // order reproducible.
    const uint32_t        n = uint32_t( points.size() );
    std::vector<uint32_t> by_key( n );
    std::vector<uint32_t> key( n );
    for( uint32_t i = 0; i < n; ++i )
    {
        by_key[i] = i;
        key[i]    = morton_key( points[i], frame );
    }
    std::sort( by_key.begin(), by_key.end(),
               [&]( uint32_t a, uint32_t b ) { return key[a] != key[b] ? key[a] < key[b] : a < b; } );
    return by_key;
}

void order_users( Dataset& ds, UserOrder order )
{
    if( order == UserOrder::File )
        return;

    const std::vector<uint32_t> by_key = morton_order( ds.users, ds.frame );
    const uint32_t              n      = uint32_t( ds.users.size() );

    std::vector<Point2u> users( n );
    std::vector<int64_t> ids( n );
    std::vector<uint32_t> new_position( n );  // old position -> new position
    for( uint32_t i = 0; i < n; ++i )
    {
        users[i]                = ds.users[by_key[i]];
        ids[i]                  = ds.user_ids[by_key[i]];
        new_position[by_key[i]] = i;
    }
    ds.users.swap( users );
    ds.user_ids.swap( ids );
    std::visit( [&]( auto& t ) { t.remap_positions( new_position ); }, ds.user_tree );
}

}  // namespace rknn
