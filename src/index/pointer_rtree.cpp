// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "index/pointer_rtree.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace rknn {

// =====================================================================
// One-at-a-time insertion: the R*-tree (Beckmann, Kriegel, Schneider,
// Seeger, SIGMOD 1990), its Insert, ChooseSubtree and OverflowTreatment
// (ReInsert, then Split), with the parameters below; the functions below
// name the steps they are. It departs from the paper in four places: far
// reinsertion (farthest entry first, where the paper prefers close),
// overlap enlargement compared only when no child holds the entry without
// growing, split axis and sort chosen together by the minimum of the low
// and high sorts' total perimeter (not their sum per axis), and one split
// distribution more than the paper's M - 2m + 2, whose second group holds
// m - 1 entries.
//
// Boxes are integer here, so every area, perimeter and enlargement is an
// exact int64 (sides < 2^26); the overlap-enlargement sum is a double.
// Three details:
//   * Equal keys keep their previous order (std::stable_sort).
//   * A split never empties a group: at fanout 2 or 3, m = 1, and the
//     extra distribution would leave the second group empty.
//   * When the root splits, its level is marked as having had its overflow
//     treatment in this insertion, so a further overflow there splits (the
//     paper's rule).
// =====================================================================
namespace {

constexpr size_t kOverlapCandidates = 32;   // ChooseSubtree's p: overlap compared among this many
constexpr double kSplitFactor       = 0.4;  // a split group holds at least m - 1, m = floor(0.4 (M + 1))
constexpr double kReinsertFactor    = 0.3;  // ceil(0.3 (M + 1)) entries are reinserted

int64_t area( const Box& b )
{
    return int64_t( b.hi.x - b.lo.x ) * int64_t( b.hi.y - b.lo.y );
}

int64_t perimeter( const Box& b )
{
    return 2 * ( int64_t( b.hi.x - b.lo.x ) + int64_t( b.hi.y - b.lo.y ) );
}

// Boxes that only touch overlap by 0.
int64_t overlap( const Box& a, const Box& b )
{
    if( a.lo.x >= b.hi.x || a.hi.x <= b.lo.x || a.lo.y >= b.hi.y || a.hi.y <= b.lo.y )
        return 0;
    return int64_t( std::min( a.hi.x, b.hi.x ) - std::max( a.lo.x, b.lo.x ) ) *
           int64_t( std::min( a.hi.y, b.hi.y ) - std::max( a.lo.y, b.lo.y ) );
}

struct RStar
{
    struct Node
    {
        Box                   box;
        uint32_t              level;    // 0: a leaf, its entries point positions; else node ids
        std::vector<uint32_t> entries;
    };

    const std::vector<Point2u>& points;
    size_t                      M;
    std::vector<Node>           nodes;    // every node made; ids are indices
    uint32_t                    root = 0;
    std::vector<uint8_t>        treated;  // per level: overflow treated in this insertion

    Box entry_box( uint32_t level, uint32_t e ) const
    {
        return level == 0 ? Box{ points[e], points[e] } : nodes[e].box;
    }

    void refit( uint32_t n )
    {
        Node& nd = nodes[n];
        Box   b  = entry_box( nd.level, nd.entries[0] );
        for( size_t i = 1; i < nd.entries.size(); ++i )
            b = box_union( b, entry_box( nd.level, nd.entries[i] ) );
        nd.box = b;
    }

    void refit_path( const std::vector<uint32_t>& path )  // path root-first; refits deepest first, root last
    {
        for( size_t i = path.size(); i-- > 0; )
            refit( path[i] );
    }

    void insert_point( uint32_t p )
    {
        treated.assign( nodes[root].level + 1, 0 );
        insert( p, 0 );
    }

    // Insert: entry e into a node at `level`.
    void insert( uint32_t e, uint32_t level )
    {
        std::vector<uint32_t> path;  // the chosen node's ancestors, root first
        const uint32_t        n = choose_subtree( entry_box( level, e ), level, path );
        insert_into( n, e, path );
    }

    // ChooseSubtree: least area enlargement down to the target level, and
    // into a leaf least overlap enlargement.
    uint32_t choose_subtree( const Box& b, uint32_t level, std::vector<uint32_t>& path ) const
    {
        uint32_t n = root;
        while( nodes[n].level != level && nodes[n].level > 1 )
        {
            path.push_back( n );
            n = least_enlargement( n, b );
        }
        if( nodes[n].level == level )
            return n;
        path.push_back( n );
        return least_overlap( n, b );
    }

    // Least area enlargement, then least area.
    uint32_t least_enlargement( uint32_t n, const Box& b ) const
    {
        const Node& nd   = nodes[n];
        size_t      best = 0;
        int64_t     best_enl = INT64_MAX, best_area = 0;
        for( size_t i = 0; i < nd.entries.size(); ++i )
        {
            const Box&    c   = nodes[nd.entries[i]].box;
            const int64_t a   = area( c );
            const int64_t enl = area( box_union( c, b ) ) - a;
            if( enl < best_enl || ( enl == best_enl && a < best_area ) )
                best = i, best_enl = enl, best_area = a;
        }
        return nd.entries[best];
    }

    // Least overlap enlargement: the least area enlargement, then least
    // area, if that enlargement is 0; otherwise, among the 32 children of
    // least area enlargement (all of them, if no more), the least overlap
    // enlargement, then least area enlargement, then least area.
    uint32_t least_overlap( uint32_t n, const Box& b ) const
    {
        struct Cand
        {
            Box     ori, comb;
            int64_t area, enl;
        };
        const Node&       nd   = nodes[n];
        const size_t      size = nd.entries.size();
        std::vector<Cand> c( size );
        size_t            best = 0;
        for( size_t i = 0; i < size; ++i )
        {
            const Box& ori = nodes[nd.entries[i]].box;
            c[i] = { ori, box_union( ori, b ), area( ori ), 0 };
            c[i].enl = area( c[i].comb ) - c[i].area;
            if( c[i].enl < c[best].enl || ( c[i].enl == c[best].enl && c[i].area < c[best].area ) )
                best = i;
        }
        if( c[best].enl == 0 )
            return nd.entries[best];

        std::vector<size_t> order( size );
        std::iota( order.begin(), order.end(), size_t( 0 ) );
        size_t candidates = size;
        if( size > kOverlapCandidates )
        {
            std::stable_sort( order.begin(), order.end(), [&]( size_t a, size_t z ) { return c[a].enl < c[z].enl; } );
            candidates = kOverlapCandidates;
        }
        double least = std::numeric_limits<double>::max();
        for( size_t t = 0; t < candidates; ++t )
        {
            const size_t i    = order[t];
            double       diff = 0.0;
            for( size_t j = 0; j < size; ++j )
            {
                if( j == i )
                    continue;
                const int64_t f = overlap( c[i].comb, c[j].ori );
                if( f != 0 )
                    diff += double( f - overlap( c[i].ori, c[j].ori ) );
            }
            if( diff < least )
                least = diff, best = i;
            else if( diff == least &&
                     ( c[i].enl == c[best].enl ? c[i].area < c[best].area : c[i].enl < c[best].enl ) )
                best = i;
        }
        return nd.entries[best];
    }

    // Entry e into node n, whose ancestors are `path`; OverflowTreatment
    // when n is full.
    void insert_into( uint32_t n, uint32_t e, std::vector<uint32_t>& path )
    {
        const uint32_t level = nodes[n].level;
        if( nodes[n].entries.size() < M )  // room
        {
            const Box b = entry_box( level, e );
            nodes[n].box       = nodes[n].entries.empty() ? b : box_union( nodes[n].box, b );
            nodes[n].entries.push_back( e );
            refit_path( path );
            return;
        }
        std::vector<uint32_t> all = nodes[n].entries;
        all.push_back( e );
        if( !path.empty() && !treated[level] )  // the first overflow at this level: reinsert
        {
            treated[level]                         = 1;
            const std::vector<uint32_t> reinserted = choose_reinsert( n, all );
            refit( n );
            refit_path( path );
            for( uint32_t r : reinserted )
                insert( r, level );
            return;
        }
        const uint32_t right = split( n, all );
        if( path.empty() )  // the root: a new root above the two halves
        {
            nodes.push_back( { box_union( nodes[n].box, nodes[right].box ), level + 1, { n, right } } );
            root           = uint32_t( nodes.size() - 1 );
            treated[level] = 1;
            treated.push_back( 0 );
            return;
        }
        const uint32_t parent = path.back();
        path.pop_back();
        refit( parent );
        insert_into( parent, right, path );
    }

    // ReInsert: of the M + 1 entries, the ceil(0.3 (M + 1)) whose
    // centres lie farthest from the centre of n's box (before e joined it)
    // leave, farthest first; the rest stay in n, farthest first. Squared
    // distances between doubled centres: exact, and in the same order.
    std::vector<uint32_t> choose_reinsert( uint32_t n, const std::vector<uint32_t>& all )
    {
        const uint32_t       level = nodes[n].level;
        const Box            nb    = nodes[n].box;
        const int64_t        cx = int64_t( nb.lo.x ) + nb.hi.x, cy = int64_t( nb.lo.y ) + nb.hi.y;
        std::vector<int64_t> d( all.size() );
        for( size_t i = 0; i < all.size(); ++i )
        {
            const Box     b  = entry_box( level, all[i] );
            const int64_t dx = int64_t( b.lo.x ) + b.hi.x - cx, dy = int64_t( b.lo.y ) + b.hi.y - cy;
            d[i]             = dx * dx + dy * dy;
        }
        std::vector<size_t> order( all.size() );
        std::iota( order.begin(), order.end(), size_t( 0 ) );
        std::stable_sort( order.begin(), order.end(), [&]( size_t a, size_t z ) { return d[a] < d[z]; } );

        const size_t          p    = size_t( std::ceil( ( double( M ) + 1.0 ) * kReinsertFactor ) );
        const size_t          last = all.size() - 1;
        std::vector<uint32_t> reinserted;
        for( size_t i = 0; i < p; ++i )
            reinserted.push_back( all[order[last - i]] );
        nodes[n].entries.clear();
        for( size_t i = last - p + 1; i-- > 0; )
            nodes[n].entries.push_back( all[order[i]] );
        return reinserted;
    }

    // Split: the M + 1 entries `all` of node n into n and a new node,
    // whose id it returns. The (axis, low/high sort) pair with least total
    // perimeter over its distributions (on a tie, high within an axis and x
    // between axes); then the distribution of that sort with least overlap,
    // then least area.
    // Distribution j = 1 .. D puts the first m - 1 + j entries in n.
    uint32_t split( uint32_t n, const std::vector<uint32_t>& all )
    {
        const uint32_t level = nodes[n].level;
        const size_t   total = all.size();
        const size_t   m     = size_t( ( double( M ) + 1.0 ) * kSplitFactor );
        const size_t   D     = std::min( total - 2 * m + 2, total - m );  // never an empty group
        std::vector<Box> box( total );
        for( size_t i = 0; i < total; ++i )
            box[i] = entry_box( level, all[i] );
        auto group = [&]( const std::vector<size_t>& order, size_t from, size_t to ) {
            Box b = box[order[from]];
            for( size_t i = from + 1; i < to; ++i )
                b = box_union( b, box[order[i]] );
            return b;
        };
        auto edge = [&]( size_t i, int axis, bool high ) {
            const Point2u& q = high ? box[i].hi : box[i].lo;
            return axis ? q.y : q.x;
        };

        std::vector<size_t> by_lo( total ), by_hi( total );
        std::iota( by_lo.begin(), by_lo.end(), size_t( 0 ) );
        by_hi              = by_lo;
        int64_t min_margin = INT64_MAX;
        int     axis       = 0;
        bool    high       = false;
        for( int a = 0; a < 2; ++a )
        {
            std::stable_sort( by_lo.begin(), by_lo.end(), [&]( size_t i, size_t z ) { return edge( i, a, false ) < edge( z, a, false ); } );
            std::stable_sort( by_hi.begin(), by_hi.end(), [&]( size_t i, size_t z ) { return edge( i, a, true ) < edge( z, a, true ); } );
            int64_t margin_lo = 0, margin_hi = 0;
            for( size_t j = 1; j <= D; ++j )
            {
                const size_t k = m - 1 + j;
                margin_lo += perimeter( group( by_lo, 0, k ) ) + perimeter( group( by_lo, k, total ) );
                margin_hi += perimeter( group( by_hi, 0, k ) ) + perimeter( group( by_hi, k, total ) );
            }
            if( std::min( margin_lo, margin_hi ) < min_margin )
            {
                min_margin = std::min( margin_lo, margin_hi );
                axis       = a;
                high       = !( margin_lo < margin_hi );
            }
        }
        std::stable_sort( by_lo.begin(), by_lo.end(), [&]( size_t i, size_t z ) { return edge( i, axis, high ) < edge( z, axis, high ); } );

        int64_t min_overlap = INT64_MAX, min_area = INT64_MAX;
        size_t  split_at    = 0;
        for( size_t j = 1; j <= D; ++j )
        {
            const size_t  k  = m - 1 + j;
            const Box     b1 = group( by_lo, 0, k ), b2 = group( by_lo, k, total );
            const int64_t ov = overlap( b1, b2 ), ar = area( b1 ) + area( b2 );
            if( ov < min_overlap || ( ov == min_overlap && ar < min_area ) )
                min_overlap = ov, min_area = ar, split_at = k;
        }

        std::vector<uint32_t> left, right;
        for( size_t i = 0; i < total; ++i )
            ( i < split_at ? left : right ).push_back( all[by_lo[i]] );
        nodes[n].entries = std::move( left );
        refit( n );
        nodes.push_back( { Box{}, level, std::move( right ) } );
        const uint32_t id = uint32_t( nodes.size() - 1 );
        refit( id );
        return id;
    }
};

bool same_box( const Box& a, const Box& b )
{
    return a.lo.x == b.lo.x && a.lo.y == b.lo.y && a.hi.x == b.hi.x && a.hi.y == b.hi.y;
}

// Throws unless the records are a tree over every point once: breadth-first
// from the root (record 0), an internal node's children the next unclaimed
// records, one level below it, a leaf's points the next unclaimed
// positions, every count in 1 .. fanout and every box the box of what it
// holds.
void check_records( const std::vector<PointerRTree::Record>& records, const std::vector<uint32_t>& positions,
                    const std::vector<Point2u>& points, uint32_t fanout, const char* what )
{
    const auto fail = [what]( const std::string& msg ) { throw std::runtime_error( std::string( what ) + ": " + msg ); };
    if( fanout < 2 )
        fail( "fanout " + std::to_string( fanout ) + " is below 2" );
    if( positions.size() != points.size() )
        fail( "the tree holds " + std::to_string( positions.size() ) + " points, not " +
              std::to_string( points.size() ) );
    if( records.empty() )
    {
        if( !positions.empty() )
            fail( "points without nodes" );
        return;
    }
    std::vector<uint8_t> seen( points.size(), 0 );
    size_t               next_node = 1, next_point = 0;
    for( size_t i = 0; i < records.size(); ++i )
    {
        const PointerRTree::Record& r = records[i];
        if( r.size == 0 || r.size > fanout )
            fail( "node " + std::to_string( i ) + " holds " + std::to_string( r.size ) + " entries" );
        Box b;
        if( r.level == 0 )
        {
            if( r.first != next_point || size_t( r.first ) + r.size > positions.size() )
                fail( "leaf " + std::to_string( i ) + "'s points out of order" );
            next_point += r.size;
            for( uint32_t j = r.first; j < r.first + r.size; ++j )
            {
                const uint32_t p = positions[j];
                if( p >= points.size() || seen[p]++ )
                    fail( "point " + std::to_string( p ) + " out of range or held twice" );
                const Box pb{ points[p], points[p] };
                b = j == r.first ? pb : box_union( b, pb );
            }
        }
        else
        {
            if( r.first != next_node || size_t( r.first ) + r.size > records.size() )
                fail( "node " + std::to_string( i ) + "'s children out of order" );
            next_node += r.size;
            for( uint32_t c = r.first; c < r.first + r.size; ++c )
            {
                if( records[c].level + 1 != r.level )
                    fail( "node " + std::to_string( c ) + " is not one level below its parent" );
                b = c == r.first ? records[c].box : box_union( b, records[c].box );
            }
        }
        if( !same_box( b, r.box ) )
            fail( "node " + std::to_string( i ) + "'s box is not the box of what it holds" );
    }
    if( next_node != records.size() || next_point != positions.size() )
        fail( "nodes or points not reached from the root" );
}

}  // namespace

PointerRTree::PointerRTree( PointerRTree&& other ) noexcept
    : params( other.params ), root_( std::exchange( other.root_, nullptr ) ), nodes_( std::move( other.nodes_ ) ),
      points_( std::exchange( other.points_, 0 ) )
{
    other.nodes_.clear();
}

PointerRTree& PointerRTree::operator=( PointerRTree&& other ) noexcept
{
    if( this != &other )
    {
        free_all();
        params  = other.params;
        root_   = std::exchange( other.root_, nullptr );
        nodes_  = std::move( other.nodes_ );
        points_ = std::exchange( other.points_, 0 );
        other.nodes_.clear();
    }
    return *this;
}

PointerRTree::~PointerRTree()
{
    free_all();
}

void PointerRTree::free_all()
{
    for( Node* n : nodes_ )
    {
        if( !n )
            continue;
        if( n->level == 0 && n->entries )
            for( int64_t j = 0; j < n->size; ++j )
                if( n->entries[j] )
                {
                    delete n->entries[j]->mbr;
                    delete n->entries[j];
                }
        delete[] n->entries;
        delete n->mbr;
        delete n;
    }
    nodes_.clear();
    root_   = nullptr;
    points_ = 0;
}

// The objects, made as a tree read node by node from a file makes them:
// the root (its object, its box and an array of `fanout` slots), then the
// entries of the root; then, depth-first from a stack, each node's
// children read in order, each child's array, then its children's objects
// and boxes, or in a leaf each point's entry and box, before the child is
// pushed. A node's object comes before its box, and a point's entry
// before its box (C++17 makes a new-expression allocate before evaluating
// its arguments).
PointerRTree PointerRTree::load( const std::vector<Record>& records, const std::vector<uint32_t>& positions,
                                 const std::vector<Point2u>& points, const Params& params )
{
    PointerRTree t;
    t.params  = params;
    t.points_ = positions.size();
    if( records.empty() )
        return t;
    t.nodes_.assign( records.size(), nullptr );
    auto make_node = [&]( uint32_t i ) {
        const Record& r = records[i];
        Node*         n = new Node{};
        t.nodes_[i]     = n;
        n->id           = i;
        n->level        = r.level;
        n->size         = r.size;
        n->mbr          = new Box( r.box );
        return n;
    };
    // Node n: its array, then what it holds.
    auto fill = [&]( Node* n, size_t slots ) {
        const Record& r = records[size_t( n->id )];
        n->entries      = new Entry*[slots]();
        for( uint32_t j = 0; j < r.size; ++j )
            if( r.level == 0 )
            {
                const uint32_t p = positions[r.first + j];
                Entry*         e = new Entry{};
                n->entries[j]    = e;
                e->id            = p;
                e->count         = 1;
                e->mbr           = new Box{ points[p], points[p] };
            }
            else
                n->entries[j] = make_node( r.first + j );
    };
    t.root_ = make_node( 0 );
    fill( t.root_, std::max<size_t>( params.fanout, records[0].size ) );
    std::vector<Node*> stack{ t.root_ };
    while( !stack.empty() )
    {
        Node* n = stack.back();
        stack.pop_back();
        if( n->level == 0 )
            continue;
        for( int64_t j = 0; j < n->size; ++j )
        {
            Node* c = static_cast<Node*>( n->entries[j] );
            fill( c, size_t( c->size ) );
            stack.push_back( c );
        }
    }
    // The points below each node; children are numbered after their
    // parent.
    for( size_t i = records.size(); i-- > 0; )
    {
        Node* n  = t.nodes_[i];
        n->count = n->level == 0 ? n->size : 0;
        if( n->level != 0 )
            for( int64_t j = 0; j < n->size; ++j )
                n->count += n->entries[j]->count;
    }
    return t;
}

PointerRTree PointerRTree::build( const std::vector<Point2u>& points, const Params& params )
{
    if( params.fanout < 2 )
        throw std::invalid_argument( "R-tree fanout must be at least 2 (got " + std::to_string( params.fanout ) + ")" );
    const size_t n = points.size();
    if( n == 0 )
    {
        PointerRTree t;
        t.params = params;
        return t;
    }
    RStar rs{ points, params.fanout, { { Box{}, 0, {} } } };  // an empty leaf as the root
    for( uint32_t i = 0; i < n; ++i )
        rs.insert_point( i );

    // Breadth-first from the root, a node's children in its entry order, as
    // a file holds them. Not checked: the records are this insertion's own,
    // and the tests check built trees through write() and read().
    std::vector<Record>   records;
    std::vector<uint32_t> positions, order{ rs.root };
    positions.reserve( n );
    for( size_t i = 0; i < order.size(); ++i )
    {
        const RStar::Node& nd = rs.nodes[order[i]];
        Record             r{ nd.box, 0, uint32_t( nd.entries.size() ), nd.level };
        if( nd.level == 0 )
        {
            r.first = uint32_t( positions.size() );
            positions.insert( positions.end(), nd.entries.begin(), nd.entries.end() );
        }
        else
        {
            r.first = uint32_t( order.size() );
            order.insert( order.end(), nd.entries.begin(), nd.entries.end() );
        }
        records.push_back( r );
    }
    return load( records, positions, points, params );
}

void PointerRTree::write( std::FILE* f ) const
{
    std::vector<Record>   records;
    std::vector<uint32_t> positions;
    records.reserve( nodes_.size() );
    positions.reserve( points_ );
    for( const Node* n : nodes_ )
    {
        Record r{ *n->mbr, 0, uint32_t( n->size ), uint32_t( n->level ) };
        if( n->level == 0 )
        {
            r.first = uint32_t( positions.size() );
            for( int64_t j = 0; j < n->size; ++j )
                positions.push_back( uint32_t( n->entries[j]->id ) );
        }
        else
            r.first = uint32_t( n->entries[0]->id );
        records.push_back( r );
    }
    const uint64_t counts[2] = { records.size(), positions.size() };
    if( std::fwrite( &params, sizeof params, 1, f ) != 1 || std::fwrite( counts, sizeof counts, 1, f ) != 1 ||
        ( !records.empty() && std::fwrite( records.data(), sizeof( Record ), records.size(), f ) != records.size() ) ||
        ( !positions.empty() &&
          std::fwrite( positions.data(), sizeof( uint32_t ), positions.size(), f ) != positions.size() ) )
        throw std::runtime_error( "PointerRTree::write: write failed" );
}

PointerRTree PointerRTree::read( std::FILE* f, const std::vector<Point2u>& points )
{
    Params   params;
    uint64_t counts[2];
    if( std::fread( &params, sizeof params, 1, f ) != 1 || std::fread( counts, sizeof counts, 1, f ) != 1 )
        throw std::runtime_error( "PointerRTree::read: truncated tree" );
    if( counts[1] != points.size() )
        throw std::runtime_error( "PointerRTree::read: the tree does not match the point set" );
    std::vector<Record>   records( static_cast<size_t>( counts[0] ) );
    std::vector<uint32_t> positions( static_cast<size_t>( counts[1] ) );
    if( ( !records.empty() && std::fread( records.data(), sizeof( Record ), records.size(), f ) != records.size() ) ||
        ( !positions.empty() &&
          std::fread( positions.data(), sizeof( uint32_t ), positions.size(), f ) != positions.size() ) )
        throw std::runtime_error( "PointerRTree::read: truncated tree" );
    check_records( records, positions, points, params.fanout, "PointerRTree::read" );
    return load( records, positions, points, params );
}

void PointerRTree::remap_positions( const std::vector<uint32_t>& new_position )
{
    if( new_position.size() != points_ )
        throw std::invalid_argument( "PointerRTree::remap_positions: permutation size does not match the tree" );
    for( Node* n : nodes_ )
        if( n->level == 0 )
            for( int64_t j = 0; j < n->size; ++j )
                n->entries[j]->id = new_position[size_t( n->entries[j]->id )];
}

uint64_t PointerRTree::bytes() const
{
    uint64_t b = uint64_t( nodes_.size() ) * ( sizeof( Node ) + sizeof( Box ) + sizeof( Node* ) ) +
                 uint64_t( points_ ) * ( sizeof( Entry ) + sizeof( Box ) );
    for( const Node* n : nodes_ )
        b += uint64_t( n == root_ ? std::max<int64_t>( params.fanout, n->size ) : n->size ) * sizeof( Entry* );
    return b;
}

}  // namespace rknn
