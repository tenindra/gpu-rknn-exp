// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rknn-prune-stats: how much of the user set each pruner decides, running
// no query at all.
//
//   rknn-prune-stats -f FAC.rtree -u USR.rtree -k K[,K...] [--nq N] [-o OUT.csv]
//
// Writes one row per (pruner, k, q):
//   pruner,facilities,users,n_facilities,n_users,k,q,reject,accept,undecided
// The three counts sum to |U|; report them as fractions of it, since counts
// are incomparable across user sets.
//
// Why a separate program rather than counters in the driver. The numbers are
// a property of the pruner, not of a method, and the pruners are already
// separate from the engines: their tests are RKNN_HOSTDEV and their host
// preparation runs under MemSpace::Host (as tests/test_pruner_soundness.cpp
// does). So this needs no counters inside any GPU pipeline, and it covers
// InfZone, which is not an engine and pruner pair.
#include <cstdio>
#include <exception>
#include <optional>
#include <string>
#include <vector>

#include "core/csv_out.h"
#include "core/parse.h"
#include "core/queries.h"
#include "index/rtree_file.h"
#include "prune/12r/12r.h"
#include "prune/sixr/sixr.h"
#include "prune/slice/slice.h"
#include "prune/tplpp/tplpp.h"
#include "shared/influence_zone.h"
#include "shared/zone_device.h"

using namespace rknn;

namespace {

struct Counts
{
    uint64_t reject = 0, accept = 0, undecided = 0;
};

void write_row( std::FILE* out, const char* pruner, const Dataset& ds, uint32_t k, uint32_t q, Counts c )
{
    std::fprintf( out, "%s,%s,%s,%zu,%zu,%u,%u,%llu,%llu,%llu\n", pruner, ds.facilities_name.c_str(),
                  ds.users_name.c_str(), ds.facilities.size(), ds.users.size(), k, q,
                  ( unsigned long long )c.reject, ( unsigned long long )c.accept,
                  ( unsigned long long )c.undecided );
}

// A pruner from src/prune/: prepare on the host, then the same two tests
// the engines run, in the same order (prune/pruner.h).
template <class P>
void count_pruner( std::FILE* out, const Dataset& ds, const std::vector<uint32_t>& qs,
                   const std::vector<uint32_t>& ks )
{
    typename P::Index index = P::build( ds, BuildOptions{} );
    for( uint32_t q : qs )
        for( uint32_t k : ks )
        {
            const auto query = P::prepare( index, ds.facilities[q], k, MemSpace::Host );
            Counts     c;
            for( uint32_t i = 0; i < ds.users.size(); ++i )
            {
                const UserRef u{ ds.users.data(), i, ds.facilities[q] };
                if( rejects( query, u ) )
                    ++c.reject;
                else if( accepts( query, u ) )
                    ++c.accept;
                else
                    ++c.undecided;
            }
            write_row( out, P::name, ds, k, q, c );
        }
    std::fprintf( stderr, "  %-12s done\n", P::name );
}

// InfZone decides every user outright: in the zone or not. It has no
// undecided verdict, which is the point of showing it beside the others --
// it prunes everything, and pays for the zone to do it.
void count_infzone( std::FILE* out, const Dataset& ds, const std::vector<uint32_t>& qs,
                    const std::vector<uint32_t>& ks )
{
    InfluenceZone zone;
    zone.reserve( ds.facility_tree );
    for( uint32_t q : qs )
        for( uint32_t k : ks )
        {
            zone.build( ds.frame, ds.facility_tree, ds.facilities[q], k );
            const ZoneView z = zone.view();
            Counts         c;
            for( uint32_t i = 0; i < ds.users.size(); ++i )
                ( zone_contains( z, ds.users[i] ) ? c.accept : c.reject )++;
            write_row( out, "infzone", ds, k, q, c );
        }
    std::fprintf( stderr, "  %-12s done\n", "infzone" );
}

const char* const kUsage =
    "usage: rknn-prune-stats -f FAC.rtree -u USR.rtree -k K[,K...] [--nq N] [-o OUT.csv]\n";

[[noreturn]] void usage_error( const std::string& message )
{
    std::fprintf( stderr, "rknn-prune-stats: %s\n%s", message.c_str(), kUsage );
    std::exit( 64 );
}

uint32_t parse_count( const std::string& s )
{
    try
    {
        return parse_u32( s );
    }
    catch( const std::exception& e )
    {
        usage_error( e.what() );
    }
}

std::vector<uint32_t> parse_list( const std::string& s )
{
    std::vector<uint32_t> out;
    size_t                start = 0;
    while( start <= s.size() )
    {
        const size_t comma = s.find( ',', start );
        const size_t end   = comma == std::string::npos ? s.size() : comma;
        if( end > start )
            out.push_back( parse_count( s.substr( start, end - start ) ) );
        if( comma == std::string::npos )
            break;
        start = comma + 1;
    }
    return out;
}

}  // namespace

int main( int argc, char** argv )
{
    std::string facilities, users, out_path, ks_text;
    uint32_t    nq = 100;
    for( int i = 1; i < argc; ++i )
    {
        const std::string a = argv[i];
        auto              value = [&]() -> std::string {
            if( i + 1 >= argc )
                usage_error( a + " needs a value" );
            return argv[++i];
        };
        if( a == "-f" )
            facilities = value();
        else if( a == "-u" )
            users = value();
        else if( a == "-k" )
            ks_text = value();
        else if( a == "--nq" )
            nq = parse_count( value() );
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
    if( facilities.empty() || users.empty() || ks_text.empty() )
        usage_error( "-f, -u and -k are all required" );

    const std::vector<uint32_t> ks = parse_list( ks_text );
    if( ks.empty() )
        usage_error( "-k listed no values" );

    std::fprintf( stderr, "reading %s and %s\n", facilities.c_str(), users.c_str() );
    const Dataset ds = make_dataset( read_rtree_file( facilities ), read_rtree_file( users ) );
    if( nq > ds.facilities.size() )
        usage_error( "--nq " + std::to_string( nq ) + " exceeds the " + std::to_string( ds.facilities.size() ) +
                     " facilities, which are the queries; ask for at most that many" );
    const std::vector<uint32_t> qs = query_facilities( uint32_t( ds.facilities.size() ), nq );

    std::optional<CsvOut> csv;
    try
    {
        csv.emplace( out_path, "pruner,facilities,users,n_facilities,n_users,k,q,reject,accept,undecided\n" );
    }
    catch( const std::exception& e )
    {
        usage_error( e.what() );
    }
    std::FILE* out = csv->get();

    count_pruner<Sixr>( out, ds, qs, ks );
    count_pruner<TwelveR>( out, ds, qs, ks );
    count_pruner<Slice>( out, ds, qs, ks );
    count_pruner<Tplpp>( out, ds, qs, ks );
    count_infzone( out, ds, qs, ks );

    return 0;
}
