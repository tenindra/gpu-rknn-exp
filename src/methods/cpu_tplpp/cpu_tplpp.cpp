// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// TPL++ (VLDB 2015), bichromatic (overview in cpu_tplpp.h; filtering in
// prune/tplpp/tplpp_filter.h). Every decision is exact int64
// (core/tolerance.h); tplpp_filter.h rounds trimmed bounds outward.
//
// In the rounds, opening a node (on disk, the page read) is shared across
// candidates listed under it, while each listed candidate tests the node's
// entries in turn. Exact rearrangements (same decisions): the user-tree
// walk hands each node only the S_fil bisectors straddling its box (one
// wholly pruning or wholly missing the parent box does the same for every
// child, and is counted once or dropped) and only the skipped facility
// nodes able to overlap a user's circle in the box; a kept node left with
// neither is taken whole, since fewer than k facilities of S_fil hold its
// box and nothing else can beat q for a user in it. A round touches only
// the candidates listed under the opened node (a node that does not
// overlap a candidate's circle has no child that does), and choosing its
// node scans only active_, the nodes with candidates listed, not every
// facility node.
//
// Beyond the paper: accept radius floor(d_k^2 / 4) from S_fil[k - 1]
// (proof in prune/sixr/sixr_device.h, k-th member proof in tplpp.cpp) in
// R-tree form, exact because a child's box lies inside its parent's: nodes
// inside the circle are taken whole, nodes beyond it skip accept checks
// for their subtree, and only edge leaves test users.
#include "methods/cpu_tplpp/cpu_tplpp.h"

#include "shared/bisector_box.h"

#include <algorithm>
#include <numeric>


namespace rknn {

namespace {

constexpr uint32_t kNone = UINT32_MAX;

int64_t boxes_mindist2( const Box& a, const Box& b )
{
    const int64_t dx = a.hi.x < b.lo.x ? coord_diff( b.lo.x, a.hi.x ) : b.hi.x < a.lo.x ? coord_diff( a.lo.x, b.hi.x ) : 0;
    const int64_t dy = a.hi.y < b.lo.y ? coord_diff( b.lo.y, a.hi.y ) : b.hi.y < a.lo.y ? coord_diff( a.lo.y, b.hi.y ) : 0;
    return dx * dx + dy * dy;
}

// Points below each node and its level (leaves 0), by node number.
template <class T>
void subtree_counts( const T& t, typename T::NodeRef n, std::vector<uint32_t>& count, std::vector<uint32_t>& level )
{
    const uint32_t i = t.id( n );
    if( t.is_leaf( n ) )
    {
        count[i] = t.count( n );
        return;
    }
    const auto ch = t.children( n );
    for( uint32_t j = 0; j < t.count( n ); ++j )
    {
        const auto c = t.child( ch, j );
        subtree_counts( t, c, count, level );
        count[i] += count[t.id( c )];
        level[i] = level[t.id( c )] + 1;
    }
}

}  // namespace

void CpuTplpp::build( const Dataset& ds, const BuildOptions& options )
{
    ds_    = &ds;
    clock_ = PhaseClock( options.phases );
    const size_t fnodes = node_count( ds.facility_tree );

    // Facility tree: points per subtree and level, leaves 0.
    fcount_.assign( fnodes, 0 );
    flevel_.assign( fnodes, 0 );
    std::visit(
        [&]( const auto& ft ) {
            if( !ft.empty() )
                subtree_counts( ft, ft.root(), fcount_, flevel_ );
        },
        ds.facility_tree );

    const uint32_t height = rknn::height( ds.user_tree );

    filter_.reserve( ds.facility_tree );
    fac_.assign( height + 1, {} );
    node_.assign( height + 1, {} );
    for( uint32_t d = 0; d <= height; ++d )
    {
        fac_[d].reserve( ds.facilities.size() );
        node_[d].reserve( fnodes );
    }
    // Answers are at most every user; candidate, pending-node and link-pool
    // scratch start smaller and grow as needed.
    found_.reserve( ds.users.size() );
    cands_.reserve( ds.users.size() / 2 );
    pend_.reserve( ds.users.size() / 2 );
    // Clean here and after every query's rounds, which open every node they
    // list and clear it.
    head_.assign( fnodes, kNone );
    listed_.assign( fnodes, 0 );
    active_.reserve( fnodes );
    pool_.reserve( ds.users.size() / 4 );
}

// One step of the user-tree walk into a node with box `ubox` at `depth`:
// its lists from the parent's, Algorithm 1 on its box. Returns false when
// the node is filtered; count_in_child is the facilities holding its whole
// box. far2: maxdist2(q, ubox) if the caller has it, else -1.
template <class F>
bool CpuTplpp::step( const F& ft, const Box& ubox, uint32_t depth, uint32_t count_in, uint32_t& count_in_child,
                     Point2u q, uint32_t k, int64_t far2 )
{
    const DBox             box = Filter::dbox( ubox, q );
    std::vector<uint32_t>& fac = fac_[depth];
    fac.clear();
    uint32_t count = count_in;
    for( const uint32_t i : fac_[depth - 1] )
    {
        const int c = Filter::classify( filter_.sfil[i], box );
        if( c == kIn )
            ++count;
        else if( c == kStraddle )
            fac.push_back( i );
    }
    count_in_child = count;
    if( count < k )
        count = filter_.covered( box, count, fac.data(), fac.size(), k );
    if( count >= k )
        return false;
    // Skipped facility nodes that can still overlap some user's circle:
    // not those at least as far from the box as its farthest point is from q.
    std::vector<uint32_t>& node = node_[depth];
    node.clear();
    if( far2 < 0 )
        far2 = maxdist2( q, ubox );
    for( const uint32_t j : node_[depth - 1] )
        if( boxes_mindist2( ft.box( ft.node( filter_.skipped[j] ) ), ubox ) < far2 )
            node.push_back( j );
    return true;
}

// Every user below node nd, as answers: the accept radius holds its box,
// or nothing can beat q for any user in it (descend()).
template <class U>
void CpuTplpp::collect( const U& ut, typename U::NodeRef nd )
{
    const uint32_t m = ut.count( nd );
    if( ut.is_leaf( nd ) )
    {
        const auto pts = ut.points( nd );
        for( uint32_t i = 0; i < m; ++i )
            found_.push_back( ut.position( pts, i ) );
        return;
    }
    const auto ch = ut.children( nd );
    for( uint32_t i = 0; i < m; ++i )
        collect( ut, ut.child( ch, i ) );
}

// The walk below node nd; may_accept: the accept radius reaches nd's box.
template <class U, class F>
void CpuTplpp::descend( const U& ut, const F& ft, typename U::NodeRef nd, uint32_t depth, uint32_t count_in, Point2u q,
                        uint32_t k, bool may_accept )
{
    if( ut.is_leaf( nd ) )
    {
        // A leaf the radius reaches straddles its edge (one inside it was
        // taken whole), and has a straddling facility or skipped node (one
        // without was taken whole too), so its users have tests to skip.
        if( may_accept )
            leaf<true>( ut, ft, nd, depth, count_in, q, k );
        else
            leaf<false>( ut, ft, nd, depth, count_in, q, k );
        return;
    }
    const uint32_t m  = ut.count( nd );
    const auto     ch = ut.children( nd );
    for( uint32_t i = 0; i < m; ++i )
    {
        const auto  c    = ut.child( ch, i );
        const auto& box  = ut.box( c );
        bool        may  = may_accept;
        int64_t     far2 = -1;  // maxdist2(q, box), computed once if at all
        if( may )
        {
            may = mindist2( q, box ) <= accept2_;
            if( may )
            {
                far2 = maxdist2( q, box );
                if( far2 <= accept2_ )
                {
                    collect( ut, c );
                    continue;
                }
            }
        }
        uint32_t cin;
        if( !step( ft, box, depth + 1, count_in, cin, q, k, far2 ) )
            continue;
        // Fewer than k facilities of S_fil hold the box, none straddles it
        // and no skipped node can reach a user's circle in it, so nothing
        // else can beat q for any user below: every one is an answer.
        if( fac_[depth + 1].empty() && node_[depth + 1].empty() )
            collect( ut, c );
        else
            descend( ut, ft, c, depth + 1, cin, q, k, may );
    }
}

// A leaf's users: TPL++'s candidate test, after the accept radius if Accept.
template <bool Accept, class U, class F>
void CpuTplpp::leaf( const U& ut, const F& ft, typename U::NodeRef nd, uint32_t depth, uint32_t count_in, Point2u q,
                     uint32_t k )
{
    const uint32_t               m     = ut.count( nd );
    const std::vector<uint32_t>& fac   = fac_[depth];
    const std::vector<uint32_t>& nodes = node_[depth];
    const auto                   pts   = ut.points( nd );
    for( uint32_t i = 0; i < m; ++i )
    {
        const Point2u u  = ut.point( pts, i );
        const int64_t dx = coord_diff( u.x, q.x ), dy = coord_diff( u.y, q.y );
        if constexpr( Accept )
            if( dx * dx + dy * dy <= accept2_ )
            {
                found_.push_back( ut.position( pts, i ) );
                continue;
            }
        const int64_t X = 2 * dx, Y = 2 * dy;
        uint32_t      count = count_in;
        for( const uint32_t f : fac )
        {
            const Bisector& l = filter_.sfil[f];
            if( l.a * X + l.b * Y > l.c && ++count >= k )
                break;
        }
        if( count >= k )
            continue;
        const int32_t counter = int32_t( k - count );
        const int64_t r2      = dx * dx + dy * dy;
        bool          dead    = false;
        for( const uint32_t j : nodes )
        {
            const auto fn = ft.node( filter_.skipped[j] );
            if( maxdist2( u, ft.box( fn ) ) < r2 && fcount_[ft.id( fn )] >= uint32_t( counter ) )
            {
                dead = true;
                break;
            }
        }
        if( dead )
            continue;
        const size_t first = pend_.size();
        for( const uint32_t j : nodes )
        {
            const auto fn = ft.node( filter_.skipped[j] );
            if( mindist2( u, ft.box( fn ) ) < r2 )
                pend_.push_back( ft.id( fn ) );
        }
        if( pend_.size() == first )
            found_.push_back( ut.position( pts, i ) );
        else
            cands_.push_back( { ut.position( pts, i ), u, r2, counter, int32_t( pend_.size() - first ) } );
    }
}

void CpuTplpp::candidates( Point2u q, uint32_t k )
{
    fac_[0].resize( filter_.sfil.size() );
    std::iota( fac_[0].begin(), fac_[0].end(), 0u );
    node_[0].resize( filter_.skipped.size() );
    std::iota( node_[0].begin(), node_[0].end(), 0u );
    std::visit(
        [&]( const auto& ut, const auto& ft ) {
            if( ut.empty() )
                return;
            // Every user when the radius holds the root's box, as it does when
            // S_fil has fewer than k members (accept2_ = INT64_MAX).
            const auto& box = ut.box( ut.root() );
            if( maxdist2( q, box ) <= accept2_ )
                collect( ut, ut.root() );
            else
                descend( ut, ft, ut.root(), 0, 0, q, k, mindist2( q, box ) <= accept2_ );
        },
        ds_->user_tree, ds_->facility_tree );
}

template <class F>
void CpuTplpp::rounds( const F& ft )
{
    pool_.clear();
    for( uint32_t i = 0, p = 0; i < cands_.size(); ++i )
        for( int32_t n = 0; n < cands_[i].pending; ++n, ++p )
        {
            const uint32_t node = pend_[p];
            pool_.push_back( { i, head_[node] } );
            head_[node] = uint32_t( pool_.size() - 1 );
            if( listed_[node]++ == 0 )
                active_.push_back( node );
        }
    while( !active_.empty() )
    {
        // The next node: the deepest with candidates listed, then the one
        // with the most, then the lowest numbered.
        size_t at = 0;
        for( size_t j = 1; j < active_.size(); ++j )
        {
            const uint32_t n = active_[j], b = active_[at];
            if( flevel_[n] < flevel_[b] ||
                ( flevel_[n] == flevel_[b] && ( listed_[n] > listed_[b] || ( listed_[n] == listed_[b] && n < b ) ) ) )
                at = j;
        }
        const uint32_t best = active_[at];
        const auto     nd = ft.node_at( best );
        const uint32_t m  = ft.count( nd );
        for( uint32_t link = head_[best]; link != kNone; link = pool_[link].next )
        {
            const uint32_t gid = pool_[link].cand;
            Candidate&     c   = cands_[gid];
            if( c.pending <= 0 )
                continue;  // rejected earlier
            const Point2u u = c.u;
            if( ft.is_leaf( nd ) )
            {
                const auto pts = ft.points( nd );
                for( uint32_t i = 0; i < m && c.pending > 0; ++i )
                    if( dist2( u, ft.point( pts, i ) ) < c.r2 && --c.counter <= 0 )
                        c.pending = -1;
            }
            else
            {
                const auto children = ft.children( nd );
                for( uint32_t i = 0; i < m && c.pending > 0; ++i )
                {
                    const auto ch = ft.child( children, i );
                    if( maxdist2( u, ft.box( ch ) ) < c.r2 && fcount_[ft.id( ch )] >= uint32_t( c.counter ) )
                        c.pending = -1;
                }
                for( uint32_t i = 0; i < m && c.pending > 0; ++i )
                {
                    const auto ch = ft.child( children, i );
                    if( mindist2( u, ft.box( ch ) ) < c.r2 )
                    {
                        const uint32_t id = ft.id( ch );
                        pool_.push_back( { gid, head_[id] } );
                        head_[id] = uint32_t( pool_.size() - 1 );
                        if( listed_[id]++ == 0 )
                            active_.push_back( id );
                        ++c.pending;
                    }
                }
            }
            if( c.pending > 0 && --c.pending == 0 )
                found_.push_back( c.position );
        }
        // Opening it listed candidates only under its children, appended to
        // active_, so `at` still holds it.
        head_[best]   = kNone;
        listed_[best] = 0;
        active_[at]   = active_.back();
        active_.pop_back();
    }
}

ResultView CpuTplpp::query( uint32_t q, uint32_t k, PhaseTimes& t )
{
    found_.clear();
    cands_.clear();
    pend_.clear();

    const Point2u q_pt = ds_->facilities[q];
    clock_.start();
    filter_.run( ds_->facility_tree, q_pt, k );
    accept2_ = filter_.sfil.size() >= k ? filter_.sfil[k - 1].c / 4 : INT64_MAX;  // c = d_k^2
    clock_.lap( t.filter );
    candidates( q_pt, k );
    std::visit( [&]( const auto& ft ) { rounds( ft ); }, ds_->facility_tree );
    clock_.lap( t.verify );
    return { nullptr, uint32_t( ds_->users.size() ), found_.data(), uint32_t( found_.size() ) };
}

std::unique_ptr<Method> make_cpu_tplpp()
{
    return std::make_unique<CpuTplpp>();
}

}  // namespace rknn
