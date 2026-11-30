// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "core/point_set.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace rknn {

namespace {

std::string frame_string( const Frame& f )
{
    return "[" + std::to_string( f.min_x ) + ", " + std::to_string( f.max_x ) + "] x [" +
           std::to_string( f.min_y ) + ", " + std::to_string( f.max_y ) + "]";
}

}  // namespace

void check_frame_and_count( const std::string& name, const Frame& f, uint64_t n )
{
    if( f.extent_x() < 0 || f.extent_y() < 0 )
        throw std::runtime_error( name + ": empty frame " + frame_string( f ) );
    if( f.extent_x() >= kMaxCoordinate || f.extent_y() >= kMaxCoordinate )
        throw std::runtime_error( name + ": frame " + frame_string( f ) + " is 2^26 or more wide" );
    if( n >= kMaxPoints )
        throw std::runtime_error( name + ": " + std::to_string( n ) + " points, 2^31 or more" );
}

PointSet make_point_set( std::string name, const RawPoints& raw )
{
    PointSet set;
    set.name  = std::move( name );
    set.frame = raw.frame;

    const Frame& f = set.frame;
    check_frame_and_count( set.name, f, raw.size() );

    std::vector<int64_t> sorted_ids = raw.ids;
    std::sort( sorted_ids.begin(), sorted_ids.end() );
    const auto dup = std::adjacent_find( sorted_ids.begin(), sorted_ids.end() );
    if( dup != sorted_ids.end() )
        throw std::runtime_error( set.name + ": id " + std::to_string( *dup ) + " repeats" );

    set.points.reserve( raw.size() );
    for( std::size_t i = 0; i < raw.size(); ++i )
    {
        if( !f.contains( raw.xs[i], raw.ys[i] ) )
            throw std::runtime_error( set.name + ": point id " + std::to_string( raw.ids[i] ) + " at (" +
                                      std::to_string( raw.xs[i] ) + ", " + std::to_string( raw.ys[i] ) +
                                      ") lies outside the frame " + frame_string( f ) );
        set.points.push_back( { uint32_t( raw.xs[i] - f.min_x ), uint32_t( raw.ys[i] - f.min_y ) } );
    }
    set.ids = raw.ids;
    return set;
}

}  // namespace rknn
