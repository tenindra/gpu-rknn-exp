// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rknn-index-stats: indexing time and footprint, building no method and
// running no query.
//
//   rknn-index-stats -s STRUCTURE -f FAC.rtree [-o OUT.csv]
//   rknn-index-stats -s STRUCTURE -u USR.rtree [-o OUT.csv]
//
// Writes one row per fresh process, so no build finds the pages, allocator
// and caches another build left (tools/run.py launches one process per
// structure and dataset):
//   structure,facilities,users,n_facilities,n_users,facility_fanout,seconds,bytes,peak_bytes
//
// `seconds` and `bytes` follow the same inclusion rule for one object:
// build-time scratch is freed inside the timed interval, device work is
// waited for before stopping the clock (pageable H2D copies may return
// early), and `bytes` is computed, not sampled: the sizes of the arrays the
// structure keeps, element count times element size (no spare vector
// capacity), or a GAS's as OptiX reports it, where cudaMemGetInfo would
// include context reservations and allocator rounding. Host vs. device
// bytes reflect where each index lives.
//
// Facility side (-f; user columns empty):
//   cone-scene          Full RtEngine::build scene cost: facility upload
//                       (read by any-hit), host tessellation, vertex
//                       upload and OptiX GAS build (inseparable for
//                       RT-Cone; rt-rknn rebuilds its occluder GAS per
//                       query). Ray-length pad depends on frame and scene
//                       vertices, never on U.
//                       bytes: device facilities + triangle_facility + GAS
//                         (optixAccelComputeMemoryUsage; excludes scratch
//                         host ConeScene and device vertices).
//                       peak_bytes (cone-scene only): bytes + device
//                         vertices + GAS build temp, the scene's buffers
//                         at their peak (no context or allocator overhead).
//   facility-rtree      RTree::build at the .rtree file's fanout; host
//                       bytes (nodes + leaves).
//
// User side (-u; facility columns empty):
//   user-rtree          RTree::build at the file's fanout (CPU methods);
//                       host bytes (nodes + leaves).
//   user-rtree-pointer  PointerRTree::build by insertion at the same
//                       fanout; host bytes (PointerRTree::bytes).
//   user-morton-upload  GPU equivalent as one interval: morton_order,
//                       permuting points and ids (as order_users, without
//                       the CPU tree remap), and uploading points (as
//                       DeviceDataset). Device bytes: 8 B/user (permuted
//                       ids replace the file's).
//
// Separate from the driver because Method::build() mixes per-process setup
// (CUDA/OptiX context, uploads, scratch) with GPU indexing, while CPU
// trees are built offline by rknn-build-rtree.
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/csv_out.h"
#include "core/ordering.h"
#include "core/timer.h"
#include "cuda/device_buffer.h"
#include "engine/rt/cone_scene.h"
#include "index/pointer_rtree.h"
#include "index/rtree.h"
#include "index/rtree_file.h"
#include "optix/optix_context.h"
#include "optix/optix_program.h"

using namespace rknn;

namespace {

const char* const kUsage =
    "usage: rknn-index-stats -s STRUCTURE (-f FAC.rtree | -u USR.rtree) [-o OUT.csv]\n"
    "\n"
    "  -s  the structure to build and time, one per process:\n"
    "        cone-scene, facility-rtree                          from -f\n"
    "        user-rtree, user-rtree-pointer, user-morton-upload  from -u\n"
    "  -f  facility .rtree file (rknn-build-rtree)\n"
    "  -u  user .rtree file\n"
    "  -o  append the row to OUT.csv (header written if the file is new);\n"
    "      default stdout\n";

const char* const kHeader = "structure,facilities,users,n_facilities,n_users,facility_fanout,seconds,bytes,peak_bytes\n";

[[noreturn]] void usage_error( const std::string& msg )
{
    std::fprintf( stderr, "rknn-index-stats: %s\n\n%s", msg.c_str(), kUsage );
    std::exit( 2 );
}

template <class T>
uint64_t bytes_of( const std::vector<T>& v )
{
    return uint64_t( v.size() ) * sizeof( T );
}

struct Measured
{
    double      seconds = 0;
    uint64_t    bytes   = 0;
    std::string peak_bytes;  // the cone scene's alone
};

// The CUDA context and its allocator, before the clock starts: creating them
// is per-process setup, not indexing, and a fixed cost that would otherwise
// swamp these numbers. The one-element allocation is what forces them up.
// Only the structures that use the device make one.
void warm_cuda()
{
    DeviceBuffer<uint32_t> warm( 1 );
}

Measured cone_scene( const PointSet& fac )
{
    OptixContext ctx;
    warm_cuda();

    Stopwatch                   sw;
    const DeviceBuffer<Point2u> facilities( fac.points );
    DeviceBuffer<uint32_t>      triangle_facility;
    std::unique_ptr<OptixGas>   gas;
    uint64_t                    vertex_bytes = 0;
    {
        // As RtEngine::build: the host scene and the device vertex buffer
        // live only while the GAS is built, and freeing them is part of the
        // construction.
        const ConeScene scene = build_cone_scene( fac.frame, fac.points );
        triangle_facility     = DeviceBuffer<uint32_t>( scene.triangle_facility );
        const DeviceBuffer<float> vertices( scene.vertices );
        gas          = std::make_unique<OptixGas>( ctx, vertices.data(), uint32_t( vertices.size() / 3 ) );
        vertex_bytes = bytes_of( scene.vertices );
    }
    cuda_check( cudaDeviceSynchronize(), "cudaDeviceSynchronize cone-scene" );
    const double seconds = sw.seconds();

    // Sizes, after the clock has been read.
    const uint64_t bytes = uint64_t( facilities.size() ) * sizeof( Point2u ) +
                           uint64_t( triangle_facility.size() ) * sizeof( uint32_t ) + gas->bytes();
    const uint64_t peak = bytes + vertex_bytes + gas->temp_bytes();
    std::fprintf( stderr, "  %zu triangles; %.1f MB at the peak\n", triangle_facility.size(), double( peak ) / 1048576.0 );
    return { seconds, bytes, std::to_string( peak ) };
}

Measured rtree( const PointSet& set )
{
    Stopwatch      sw;
    const RTree    tree    = RTree::build( set.points, RTree::Params{ fanout( set.tree ) } );
    const double   seconds = sw.seconds();
    const uint64_t bytes   = bytes_of( tree.nodes ) + bytes_of( tree.leaves );
    return { seconds, bytes, "" };
}

Measured pointer_rtree( const PointSet& set )
{
    Stopwatch          sw;
    const PointerRTree tree    = PointerRTree::build( set.points, RTree::Params{ fanout( set.tree ) } );
    const double       seconds = sw.seconds();
    return { seconds, tree.bytes(), "" };
}

Measured morton_upload( PointSet& set )
{
    warm_cuda();
    const size_t n = set.points.size();

    Stopwatch             sw;
    DeviceBuffer<Point2u> device;
    {
        // As order_users permutes them: the points and their ids in Morton
        // order; then the upload, as DeviceDataset's. The old arrays and the
        // order are freed inside the interval.
        const std::vector<uint32_t> order = morton_order( set.points, set.frame );
        std::vector<Point2u>        points;
        std::vector<int64_t>        ids;
        points.reserve( n );
        ids.reserve( n );
        for( const uint32_t i : order )
        {
            points.push_back( set.points[i] );
            ids.push_back( set.ids[i] );
        }
        set.points.swap( points );
        set.ids.swap( ids );
        device = DeviceBuffer<Point2u>( set.points );
    }
    cuda_check( cudaDeviceSynchronize(), "cudaDeviceSynchronize user-morton-upload" );
    const double seconds = sw.seconds();
    return { seconds, uint64_t( n ) * sizeof( Point2u ), "" };
}

}  // namespace

int main( int argc, char** argv )
{
    std::string structure, facilities, users, out_path;
    for( int i = 1; i < argc; ++i )
    {
        const std::string a     = argv[i];
        auto              value = [&]() -> std::string {
            if( i + 1 >= argc )
                usage_error( a + " needs a value" );
            return argv[++i];
        };
        if( a == "-s" )
            structure = value();
        else if( a == "-f" )
            facilities = value();
        else if( a == "-u" )
            users = value();
        else if( a == "-o" )
            out_path = value();
        else if( a == "-h" || a == "--help" )
        {
            std::fputs( kUsage, stdout );
            return 0;
        }
        else
            usage_error( "unknown option " + a );
    }
    const bool facility_side = structure == "cone-scene" || structure == "facility-rtree";
    const bool user_side =
        structure == "user-rtree" || structure == "user-rtree-pointer" || structure == "user-morton-upload";
    if( !facility_side && !user_side )
        usage_error( structure.empty() ? "-s is required" : "unknown structure " + structure );
    if( facility_side && ( facilities.empty() || !users.empty() ) )
        usage_error( structure + " takes -f and no -u" );
    if( user_side && ( users.empty() || !facilities.empty() ) )
        usage_error( structure + " takes -u and no -f" );

    try
    {
        const std::string& path = facility_side ? facilities : users;
        std::fprintf( stderr, "reading %s\n", path.c_str() );
        PointSet set = read_rtree_file( path );
        std::fprintf( stderr, "  %zu %s (fanout %u)\n", set.points.size(), facility_side ? "facilities" : "users",
                      fanout( set.tree ) );

        Measured m;
        if( structure == "cone-scene" )
            m = cone_scene( set );
        else if( structure == "facility-rtree" || structure == "user-rtree" )
            m = rtree( set );
        else if( structure == "user-rtree-pointer" )
            m = pointer_rtree( set );
        else
            m = morton_upload( set );

        CsvOut     csv( out_path, kHeader );
        std::FILE* out = csv.get();
        if( facility_side )
            std::fprintf( out, "%s,%s,,%zu,,%u,%.9g,%llu,%s\n", structure.c_str(), set.name.c_str(), set.points.size(),
                          fanout( set.tree ), m.seconds, ( unsigned long long )m.bytes, m.peak_bytes.c_str() );
        else
            std::fprintf( out, "%s,,%s,,%zu,,%.9g,%llu,\n", structure.c_str(), set.name.c_str(), set.points.size(),
                          m.seconds, ( unsigned long long )m.bytes );
        std::fprintf( stderr, "  %s %.3f s / %.2f MB\n", structure.c_str(), m.seconds, double( m.bytes ) / 1048576.0 );
        return 0;
    }
    catch( const std::exception& e )
    {
        std::fprintf( stderr, "rknn-index-stats: %s\n", e.what() );
        return 1;
    }
}
