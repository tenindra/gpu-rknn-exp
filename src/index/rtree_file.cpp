// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "index/rtree_file.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <utility>
#include <variant>

namespace rknn {

namespace {

// The magic says which tree follows the points: the bulk-loaded RTree or the
// PointerRTree.
constexpr char     kMagic[8]        = { 'R', 'K', 'N', 'N', 'R', 'T', 'R', 'E' };
constexpr char     kMagicPointer[8] = { 'R', 'K', 'N', 'N', 'P', 'T', 'R', 'E' };
constexpr uint32_t kVersion         = 1;

struct Header
{
    char     magic[8];
    uint32_t version;
    uint32_t fanout;
    uint64_t n;
    int64_t  min_x, min_y, max_x, max_y;
};

struct FileCloser
{
    void operator()( std::FILE* f ) const { std::fclose( f ); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

}  // namespace

void write_rtree_file( const std::string& path, const PointSet& set )
{
    if( const std::filesystem::path dir = std::filesystem::path( path ).parent_path(); !dir.empty() )
        std::filesystem::create_directories( dir );
    File f( std::fopen( path.c_str(), "wb" ) );
    if( !f )
        throw std::runtime_error( "cannot write " + path );
    const bool pointer = std::holds_alternative<PointerRTree>( set.tree );
    Header     h{};
    std::memcpy( h.magic, pointer ? kMagicPointer : kMagic, sizeof kMagic );
    h.version = kVersion;
    h.fanout  = fanout( set.tree );
    h.n       = set.points.size();
    h.min_x   = set.frame.min_x;
    h.min_y   = set.frame.min_y;
    h.max_x   = set.frame.max_x;
    h.max_y   = set.frame.max_y;
    const size_t n = set.points.size();
    if( std::fwrite( &h, sizeof h, 1, f.get() ) != 1 ||
        ( n && std::fwrite( set.ids.data(), sizeof( int64_t ), n, f.get() ) != n ) ||
        ( n && std::fwrite( set.points.data(), sizeof( Point2u ), n, f.get() ) != n ) )
        throw std::runtime_error( "cannot write " + path );
    std::visit( [&]( const auto& t ) { t.write( f.get() ); }, set.tree );
}

PointSet read_rtree_file( const std::string& path )
{
    File f( std::fopen( path.c_str(), "rb" ) );
    if( !f )
        throw std::runtime_error( "cannot open " + path );
    Header h;
    if( std::fread( &h, sizeof h, 1, f.get() ) != 1 ||
        ( std::memcmp( h.magic, kMagic, sizeof kMagic ) != 0 && std::memcmp( h.magic, kMagicPointer, sizeof kMagic ) != 0 ) )
        throw std::runtime_error( path + ": not an .rtree file" );
    const bool pointer = std::memcmp( h.magic, kMagicPointer, sizeof kMagic ) == 0;
    if( h.version != kVersion )
        throw std::runtime_error( path + ": format version " + std::to_string( h.version ) + ", expected " +
                                  std::to_string( kVersion ) );

    PointSet set;
    set.name  = std::filesystem::path( path ).stem().string();
    set.frame = { h.min_x, h.min_y, h.max_x, h.max_y };
    check_frame_and_count( path, set.frame, h.n );  // before n sizes anything
    const size_t n = size_t( h.n );
    set.ids.resize( n );
    set.points.resize( n );
    if( ( n && std::fread( set.ids.data(), sizeof( int64_t ), n, f.get() ) != n ) ||
        ( n && std::fread( set.points.data(), sizeof( Point2u ), n, f.get() ) != n ) )
        throw std::runtime_error( path + ": truncated" );
    for( size_t i = 0; i < n; ++i )
        if( set.points[i].x > set.frame.extent_x() || set.points[i].y > set.frame.extent_y() )
            throw std::runtime_error( path + ": point " + std::to_string( i ) + " lies outside the frame" );
    if( pointer )  // its entries' boxes are made from the points, and read() checks every position
        set.tree = PointerRTree::read( f.get(), set.points );
    else
    {
        RTree t = RTree::read( f.get() );
        if( t.leaves.size() != n )
            throw std::runtime_error( path + ": tree does not match the point set" );
        for( const RTree::LeafEntry& e : t.leaves )
            if( e.position >= n || set.points[e.position].x != e.p.x || set.points[e.position].y != e.p.y )
                throw std::runtime_error( path + ": tree leaf does not match its point" );
        set.tree = std::move( t );
    }
    if( fanout( set.tree ) != h.fanout )
        throw std::runtime_error( path + ": tree does not match the point set" );
    return set;
}

}  // namespace rknn
