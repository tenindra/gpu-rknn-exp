// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// Runs one method over one dataset and writes one CSV row per (k, q).
//
// Measurement protocol (the only place it is defined):
//   1. read the facility and user .rtree files (points + R-trees, built
//      offline by rknn-build-rtree), apply --order   untimed
//   2. method.build(dataset, options)              untimed; its duration
//      goes to stderr only. It is per-process setup (context, uploads,
//      scratch), not indexing time, which rknn-index-stats measures on
//      its own.
//   3. one warm-up query, first (q, k)        untimed, discarded
//   4. for each k, for each q: query          total_s
// Run one method per process (tools/run.py does), so no method
// inherits another's state. --verify and --dump do extra work
// between timed queries, and --phases reads the clock inside each query:
// use them for correctness and breakdown runs, not timing runs.
#include "driver/driver.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <unistd.h>

#include "core/csv_out.h"
#include "core/dataset.h"
#include "core/ordering.h"
#include "core/parse.h"
#include "core/queries.h"
#include "core/result.h"
#include "core/timer.h"
#include "index/rtree_file.h"

namespace rknn {

namespace {

const char* g_program = "rknn";

std::string usage()
{
    const std::string p = g_program;
    return "usage: " + p + " --list\n"
           "       " + p + " -m METHOD -f FAC.rtree -u USR.rtree -k K[,K...] --nq N\n"
           "            [--order file|morton] [-o OUT.csv] [--dump DIR] [--verify]\n"
           "            [--phases]\n"
           "\n"
           "  -m        method name (--list)\n"
           "  -f        facility .rtree file (rknn-build-rtree)\n"
           "  -u        user .rtree file (rknn-build-rtree); any pair from the same source works\n"
           "  -k        k values, comma separated\n"
           "  --nq      query the first N facilities; above |F|, a multiple of it,\n"
           "            N / |F| passes over all of them in order\n"
           "  --order   user order every method sees: file (default) or morton; applied after\n"
           "            loading, before build(), untimed\n"
           "  -o        append rows to OUT.csv (header written if the file is new); default stdout\n"
           "  --dump    write each answer's sorted user ids to DIR/k<K>_q<Q>.ids (untimed);\n"
           "            `diff -r` two dump directories to see which users differ\n"
           "  --verify  compare every answer with cuda-scan (rknn-cuda, rknn-optix); on the\n"
           "            first mismatch, print the missed and extra user ids and exit 2\n"
           "  --phases  record the per-phase breakdown, the host clock at each phase's end;\n"
           "            GPU work a phase issues is timed where the host waits for it\n";
}

struct Options
{
    bool                  list = false;
    std::string           method, facilities, users, out, dump_dir;
    std::vector<uint32_t> ks;
    uint32_t              nq     = 0;
    UserOrder             order  = UserOrder::File;
    bool                  verify = false;
    bool                  phases = false;
};

[[noreturn]] void usage_error( const std::string& msg )
{
    std::fprintf( stderr, "%s: %s\n\n%s", g_program, msg.c_str(), usage().c_str() );
    std::exit( 64 );
}

std::vector<uint32_t> parse_list( const std::string& s )
{
    std::vector<uint32_t> v;
    size_t                pos = 0;
    while( pos <= s.size() )
    {
        const size_t comma = s.find( ',', pos );
        const size_t end   = comma == std::string::npos ? s.size() : comma;
        try
        {
            v.push_back( parse_u32( s.substr( pos, end - pos ) ) );
        }
        catch( const std::exception& )
        {
            usage_error( "bad number list '" + s + "'" );
        }
        pos = end + 1;
    }
    return v;
}

Options parse_args( int argc, char** argv )
{
    Options o;
    for( int i = 1; i < argc; ++i )
    {
        const std::string a     = argv[i];
        auto              value = [&]() -> std::string {
            if( i + 1 >= argc )
                usage_error( "missing value for " + a );
            return argv[++i];
        };
        if( a == "--list" )             o.list     = true;
        else if( a == "-m" )            o.method   = value();
        else if( a == "-f" )            o.facilities = value();
        else if( a == "-u" )            o.users    = value();
        else if( a == "-o" )            o.out      = value();
        else if( a == "-k" )            o.ks       = parse_list( value() );
        else if( a == "--nq" )          o.nq       = parse_list( value() ).at( 0 );
        else if( a == "--dump" )        o.dump_dir = value();
        else if( a == "--order" )
        {
            if( !parse_user_order( value(), o.order ) )
                usage_error( "--order must be file or morton" );
        }
        else if( a == "--verify" )      o.verify   = true;
        else if( a == "--phases" )      o.phases   = true;
        else if( a == "-h" || a == "--help" ) { std::fputs( usage().c_str(), stdout ); std::exit( 0 ); }
        else usage_error( "unknown option " + a );
    }
    if( o.list )
        return o;
    if( o.method.empty() || o.facilities.empty() || o.users.empty() || o.ks.empty() )
        usage_error( "-m, -f, -u and -k are required" );
    if( o.nq == 0 )
        usage_error( "--nq is required" );
    return o;
}

constexpr const char* kCsvHeader =
    "method,facilities,users,facility_fanout,user_fanout,order,n_facilities,n_users,k,q,"
    "filter_s,verify_s,total_s,found,hash,run,nq\n";

// Identifies this invocation in the CSV's `run` column: UTC second and pid,
// so a configuration's rows say which run produced them. `-o` appends, so a
// re-run leaves the earlier rows in place and the tools take the newest run
// that is complete (tools/run.py) instead of blending two runs. The
// `nq` column next to it says how many queries that run was asked for, so a
// run's rows carry what the run was, not only what each query measured.
// There is no query seed: the queries are the first `nq` facilities, or
// whole passes over all of them where `nq` exceeds |F| (core/queries.h),
// and which facilities those are is the data's own seed,
// which the `facilities` and `users` columns spell out
// (NY_fac_n1000_s1_fanout8).
std::string run_id()
{
    const std::time_t t = std::time( nullptr );
    std::tm           utc{};
    gmtime_r( &t, &utc );
    char stamp[32];
    std::strftime( stamp, sizeof stamp, "%Y%m%dT%H%M%SZ", &utc );
    return std::string( stamp ) + "-" + std::to_string( getpid() );
}

void dump_ids( const std::string& dir, uint32_t k, uint32_t q, const std::vector<int64_t>& ids )
{
    const std::string path = dir + "/k" + std::to_string( k ) + "_q" + std::to_string( q ) + ".ids";
    FILE*             f    = std::fopen( path.c_str(), "w" );
    if( !f )
        throw std::runtime_error( "cannot write " + path );
    for( int64_t id : ids )
        std::fprintf( f, "%" PRId64 "\n", id );
    std::fclose( f );
}

void print_ids( const char* label, uint64_t n, const std::vector<uint32_t>& positions, const Dataset& ds )
{
    std::fprintf( stderr, "  %s: %" PRIu64 " user(s)", label, n );
    for( uint32_t i : positions )
        std::fprintf( stderr, " %" PRId64, ds.user_ids[i] );
    std::fprintf( stderr, "%s\n", n > positions.size() ? " ..." : "" );
}

void report_mismatch( const char* method, const Dataset& ds, uint32_t q, uint32_t k, const ResultDiff& diff )
{
    std::fprintf( stderr, "VERIFY FAILED: %s, facilities %s, users %s, q=%u (facility id %" PRId64 "), k=%u\n",
                  method, ds.facilities_name.c_str(), ds.users_name.c_str(), q, ds.facility_ids[q], k );
    print_ids( "missed (cuda-scan only)", diff.missed, diff.first_missed, ds );
    print_ids( "extra  (method only)    ", diff.extra, diff.first_extra, ds );
}

// Negative phase = not applicable = empty field.
std::string seconds_field( double s )
{
    if( s < 0 )
        return "";
    char buf[32];
    std::snprintf( buf, sizeof buf, "%.9g", s );
    return buf;
}

int run( const Options& o, const DriverConfig& config )
{
    const MethodInfo& info = find_method( config.methods, o.method );
    if( o.verify && !config.make_referee )
        usage_error( "--verify needs cuda-scan, which is not in this binary. Compare the hash column "
                     "with an rknn-cuda cuda-scan run, or --dump both runs and diff -r the directories" );

    std::fprintf( stderr, "reading %s and %s\n", o.facilities.c_str(), o.users.c_str() );
    Dataset ds = make_dataset( read_rtree_file( o.facilities ), read_rtree_file( o.users ) );
    order_users( ds, o.order );
    const uint32_t n_fac = uint32_t( ds.facilities.size() );
    const uint32_t n_usr = uint32_t( ds.users.size() );
    const uint32_t f_fanout = fanout( ds.facility_tree ), u_fanout = fanout( ds.user_tree );
    std::fprintf( stderr, "  %u facilities, %u users, %s order\n", n_fac, n_usr, to_string( o.order ) );

    // A query is a facility position (the convention of every published
    // implementation; queries at other points are not supported), so a
    // facility set bounds how many distinct queries exist. Above that, --nq
    // is taken only as whole passes over every facility, in order
    // (core/queries.h), so each carries the same weight in the mean. Anything
    // else is refused rather than truncated: an experiment that asked for
    // more would otherwise report a smaller sample than it states, and
    // silently a different one per |F|.
    if( o.nq > n_fac && ( n_fac == 0 || o.nq % n_fac != 0 ) )
        usage_error( "--nq " + std::to_string( o.nq ) + " exceeds the " + std::to_string( n_fac ) +
                     " facilities, which are the queries, and is not a whole number of passes over them" );
    const std::vector<uint32_t> qs = query_facilities( n_fac, o.nq );
    for( uint32_t k : o.ks )
        if( k == 0 )
            usage_error( "k must be at least 1" );
    if( !o.dump_dir.empty() )
        std::filesystem::create_directories( o.dump_dir );
    // -o's directory too, here and not where the CSV is opened, between the
    // warm-up and the first timed query.
    if( const std::filesystem::path out_dir = std::filesystem::path( o.out ).parent_path(); !out_dir.empty() )
        std::filesystem::create_directories( out_dir );

    const BuildOptions      build_options{ o.phases };
    std::unique_ptr<Method> method = info.make();
    Stopwatch               sw;
    method->build( ds, build_options );
    // stderr, not a column: nothing reads a build time per row, and a build
    // that fails writes no row at all.
    std::fprintf( stderr, "  %s built in %.3f s\n", info.name, sw.seconds() );

    std::unique_ptr<Method> referee;
    if( o.verify )
    {
        referee = config.make_referee();
        referee->build( ds, build_options );
    }

    // Warm-up query with results discarded
    {
        PhaseTimes discarded;
        method->query( qs[0], o.ks[0], discarded );
    }

    CsvOut csv( o.out, kCsvHeader );
    const std::string run = run_id();
    for( uint32_t k : o.ks )
    {
        for( uint32_t q : qs )
        {
            PhaseTimes phases;
            sw.restart();
            const ResultView result  = method->query( q, k, phases );
            const double     total_s = sw.seconds();

            // Between two timed queries only this: a popcount (a list's
            // size), a one-pass hash, the CSV row. Anything heavier (sorting
            // ids for --dump, --verify) is for correctness runs, not timing
            // runs.
            const uint64_t found = result_count( result );
            const uint64_t hash  = result_hash( result, ds.user_ids );
            if( !o.dump_dir.empty() )
                dump_ids( o.dump_dir, k, q, result_ids( result, ds.user_ids ) );

            if( referee )
            {
                PhaseTimes       discarded;
                const ResultView expected = referee->query( q, k, discarded );
                const ResultDiff diff     = result_diff( result, expected, 20 );
                if( !diff.identical() )
                {
                    report_mismatch( info.name, ds, q, k, diff );
                    return 2;
                }
            }

            std::fprintf( csv.get(), "%s,%s,%s,%u,%u,%s,%u,%u,%u,%u,%s,%s,%s,%zu,%016" PRIx64 ",%s,%zu\n",
                          info.name, ds.facilities_name.c_str(), ds.users_name.c_str(),
                          f_fanout, u_fanout, to_string( o.order ),
                          n_fac, n_usr, k, q,
                          seconds_field( phases.filter ).c_str(),
                          seconds_field( phases.verify ).c_str(), seconds_field( total_s ).c_str(),
                          size_t( found ), hash, run.c_str(), qs.size() );
        }
        std::fflush( csv.get() );
    }
    if( referee )
        std::fprintf( stderr, "  verified %zu queries x %zu k against cuda-scan\n", qs.size(), o.ks.size() );
    return 0;
}

}  // namespace

int driver_main( int argc, char** argv, const DriverConfig& config )
{
    g_program = config.program;
    try
    {
        const Options o = parse_args( argc, argv );
        if( o.list )
        {
            for( const MethodInfo& m : config.methods )
                std::printf( "  %-22s %s\n", m.name, m.description );
            return 0;
        }
        return run( o, config );
    }
    catch( const std::exception& e )
    {
        std::fprintf( stderr, "%s: %s\n", g_program, e.what() );
        return 1;
    }
}

}  // namespace rknn
