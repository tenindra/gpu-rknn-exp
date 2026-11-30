// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rknn-build-rtree: one point file -> one .rtree file (points + R-tree).
//
// Run once per point file, facility or user alike. A method run then pairs
// any facility .rtree with any user .rtree from the same source (-f, -u), so
// changing |F| or |U| never rebuilds the other set's tree, and no method
// ever builds a tree. The tree is bulk-loaded (RTree::build); --pointer
// builds the pointer-based R*-tree instead (PointerRTree::build), for the
// experiments that compare the two. Host-only: built in every
// configuration.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>

#include "core/parse.h"
#include "core/point_set.h"
#include "core/points.h"
#include "core/timer.h"
#include "index/rtree_file.h"

using namespace rknn;

namespace {

const char* kUsage =
    "usage: rknn-build-rtree --points P.pts --fanout N [--pointer] -o OUT.rtree\n"
    "\n"
    "  --points  point file (tools/gen_dataset.py), facilities or users\n"
    "  -o        output .rtree file; its stem names the point set in results\n"
    "  --fanout  R-tree node fanout, >= 2 (required: stored in the file and reported\n"
    "            in every result row; tools/datasets.py puts it in the file name)\n"
    "  --pointer build a pointer-based R*-tree, its points inserted one at a\n"
    "            time in file order, instead of bulk-loading them; only for\n"
    "            the experiments that compare the two (tools/datasets.py tags\n"
    "            the file name _ptr)\n";

[[noreturn]] void usage_error( const std::string& msg )
{
    std::fprintf( stderr, "rknn-build-rtree: %s\n\n%s", msg.c_str(), kUsage );
    std::exit( 64 );
}

}  // namespace

int main( int argc, char** argv )
{
    std::string   points_path, out;
    RTree::Params params;
    bool          pointer = false;
    for( int i = 1; i < argc; ++i )
    {
        const std::string a     = argv[i];
        auto              value = [&]() -> std::string {
            if( i + 1 >= argc )
                usage_error( "missing value for " + a );
            return argv[++i];
        };
        if( a == "--points" )       points_path   = value();
        else if( a == "-o" )        out           = value();
        else if( a == "--pointer" ) pointer       = true;
        else if( a == "--fanout" )
        {
            try
            {
                params.fanout = parse_u32( value() );
            }
            catch( const std::exception& e )
            {
                usage_error( std::string( "--fanout: " ) + e.what() );
            }
        }
        else if( a == "-h" || a == "--help" ) { std::fputs( kUsage, stdout ); return 0; }
        else usage_error( "unknown option " + a );
    }
    if( points_path.empty() || out.empty() || params.fanout == 0 )
        usage_error( "--points, --fanout and -o are required" );
    if( params.fanout < 2 )
        usage_error( "--fanout must be at least 2" );

    try
    {
        const RawPoints raw = read_points( points_path );
        PointSet        set = make_point_set( std::filesystem::path( out ).stem().string(), raw );
        std::fprintf( stderr, "%zu points, frame [%lld, %lld] x [%lld, %lld]\n", set.points.size(),
                      (long long)set.frame.min_x, (long long)set.frame.max_x, (long long)set.frame.min_y,
                      (long long)set.frame.max_y );

        Stopwatch sw;
        if( pointer )
            set.tree = PointerRTree::build( set.points, params );
        else
            set.tree = RTree::build( set.points, params );
        std::fprintf( stderr, "R-tree (fanout %u, %s) built in %.3f s\n", params.fanout,
                      pointer ? "pointer R*-tree" : "bulk load", sw.seconds() );

        write_rtree_file( out, set );
        std::fprintf( stderr, "wrote %s\n", out.c_str() );
        return 0;
    }
    catch( const std::exception& e )
    {
        std::fprintf( stderr, "rknn-build-rtree: %s\n", e.what() );
        return 1;
    }
}
