// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// SLICE verification (Algorithm 3; overview in cpu_slice.h, pruning in
// prune/slice/slice_filter.h, per-user scan in shared/slice_verify.h).
// Beyond the paper: per-slice k-th lower-arc accept (slice_device.h) in
// R-tree form, exact because a child's box lies inside its parent's: a node
// within the accept radius, min(k-th lower arc, r_B), of every slice its
// points can lie in is taken whole, and a node beyond the greatest accept
// radius turns off accept checks for its subtree.
//
// Exact walk rearrangement (same decisions in int64): each node inherits,
// per reached slice, only the bisectors straddling its box: one strictly
// closer than q for the whole box is counted once for every user in it,
// one for no point of it is dropped, and the list is cut at the first
// lower arc reaching the box's farthest point, where every user's scan in
// the box has stopped. A node whose farthest point is within r_B of all
// its slices and whose lists come out empty with fewer than k facilities
// holding it is taken whole: every user's scan in it would accept at once.
#include "methods/cpu_slice/cpu_slice.h"

#include <algorithm>
#include <iterator>

#include "shared/bisector_box.h"

namespace rknn {

namespace {

// The slices the points of a box without q can lie in: from the slice of
// its first extreme corner direction to that of its last (exact, from cross
// products; such a box spans less than a half turn).
void slice_range( Point2u q, const Box& b, uint32_t& s0, uint32_t& s1 )
{
    const int64_t cx[4] = { coord_diff( b.lo.x, q.x ), coord_diff( b.hi.x, q.x ), coord_diff( b.hi.x, q.x ),
                            coord_diff( b.lo.x, q.x ) };
    const int64_t cy[4] = { coord_diff( b.lo.y, q.y ), coord_diff( b.lo.y, q.y ), coord_diff( b.hi.y, q.y ),
                            coord_diff( b.hi.y, q.y ) };
    int first = 0, last = 0;
    for( int i = 0; i < 4; ++i )
    {
        bool f = true, l = true;
        for( int j = 0; j < 4; ++j )
        {
            const int64_t c = cx[i] * cy[j] - cy[i] * cx[j];
            f &= c >= 0;
            l &= c <= 0;
        }
        if( f )
            first = i;
        if( l )
            last = i;
    }
    s0 = slice_of( cx[first], cy[first], cx[first] * cx[first], cy[first] * cy[first] );
    s1 = slice_of( cx[last], cy[last], cx[last] * cx[last], cy[last] * cy[last] );
}

}  // namespace

// Test box b against the slices (Reach fields in cpu_slice.h): all slices
// when b holds q; otherwise its slice range, keeping each slice when
// m2 <= bound_lo_ or its wedge mindist2 is within r_B. A user of b in
// slice s within r_B is in a slice of that range with b's wedge distance
// below its own, so s is in the mask. blo/alo/ahi span the angular range,
// not just the mask (a slice beyond r_B holds pruned users). All three are
// -1 when b's mindist2 is beyond the greatest r_B (bound_hi_), and alo and
// ahi whenever accept is off; an empty mask can still come with them set,
// and step() tests the mask.
CpuSlice::Reach CpuSlice::reach( Point2u q, const Box& b, bool accept ) const
{
    Reach r{ 0, 0, -1, -1, -1 };
    if( box_contains( b, q ) )
    {
        r.mask = ( 1u << kSlices ) - 1;
        r.blo  = bound_lo_;
        if( accept )
            r.alo = accept_lo_, r.ahi = accept_hi_;
        return r;
    }
    r.m2 = mindist2( q, b );
    if( r.m2 > bound_hi_ )
        return r;
    uint32_t s0, s1;
    slice_range( q, b, s0, s1 );
    r.blo = INT64_MAX;
    if( accept )
        r.alo = INT64_MAX, r.ahi = 0;
    for( uint32_t s = s0;; s = ( s + 1 ) % kSlices )
    {
        if( r.m2 <= bound_lo_ || slice_geom::within( slice_geom::wedge_mindist2( q, b, s ), filter_.bound2[s] ) )
            r.mask |= 1u << s;
        r.blo = std::min( r.blo, filter_.bound2[s] );
        if( accept )
        {
            r.alo = std::min( r.alo, accept2_[s] );
            r.ahi = std::max( r.ahi, accept2_[s] );
        }
        if( s == s1 )
            break;
    }
    return r;
}

void CpuSlice::build( const Dataset& ds, const BuildOptions& options )
{
    ds_    = &ds;
    clock_ = PhaseClock( options.phases );
    filter_.reserve( ds.facility_tree );

    const uint32_t height = rknn::height( ds.user_tree );
    lists_.assign( size_t( height + 1 ) * kSlices, {} );
    for( std::vector<SliceSigEntry>& l : lists_ )
        l.reserve( ds.facilities.size() );
    cin_.assign( size_t( height + 1 ) * kSlices, 0 );
    mask_.assign( height + 1, 0 );
    found_.reserve( ds.users.size() );
}

// One step of the walk into a node with `box` at `depth`. With may_accept,
// a box that the accept radius of every slice its points can lie in holds
// is taken whole (take), and may_accept is left saying whether any of
// those radii reaches the box, for its subtree. Otherwise its slice mask
// and, per slice in it, its lists from the parent's (walk), or skip when the
// box lies beyond r_B in every slice; and take again when those lists leave
// nothing to test for any user of the box.
CpuSlice::Step CpuSlice::step( const Box& box, uint32_t depth, Point2u q, uint32_t k, bool& may_accept )
{
    const Reach r    = reach( q, box, may_accept );
    int64_t     far2 = -1;
    // Beyond r_B in every slice it can reach, the box holds no answer, and
    // no point within any accept radius (accept2_ <= r_B) either.
    if( r.mask == 0 )
        return Step::skip;
    if( may_accept )
    {
        if( r.m2 <= r.alo )  // its farthest point within alo needs its nearest
        {
            far2 = maxdist2( q, box );
            if( far2 <= r.alo )
                return Step::take;
        }
        may_accept = r.m2 <= r.ahi;
    }
    mask_[depth] = r.mask;
    const int64_t x0 = 2 * coord_diff( box.lo.x, q.x ), x1 = 2 * coord_diff( box.hi.x, q.x );
    const int64_t y0 = 2 * coord_diff( box.lo.y, q.y ), y1 = 2 * coord_diff( box.hi.y, q.y );
    if( far2 < 0 )
        far2 = maxdist2( q, box );
    // Every user of the box is within its slice's r_B, so scanned, when its
    // farthest point is within blo; then with no straddler left in any slice
    // and fewer than k facilities holding the box, every scan accepts at
    // once, and the box is taken whole.
    bool whole = far2 <= r.blo;
    for( uint32_t s = 0; s < kSlices; ++s )
    {
        if( !( r.mask >> s & 1u ) )
            continue;
        const size_t                at = size_t( depth ) * kSlices + s, up = at - kSlices;
        std::vector<SliceSigEntry>& l  = lists_[at];
        uint32_t                    cin = cin_[up];
        l.clear();
        for( const SliceSigEntry& e : lists_[up] )
        {
            if( e.lower2 >= far2 )
                break;  // every scan of a user of the box stops here or before
            const int c = classify_box( e.a, e.b, e.c, x0, x1, y0, y1 );
            if( c == kIn )
                ++cin;
            else if( c == kStraddle )
                l.push_back( e );
        }
        cin_[at] = cin;
        whole    = whole && cin < k && l.empty();
    }
    return whole ? Step::take : Step::walk;
}

// Every user below a node, as answers: a subtree step() takes whole, where
// the accept radius holds its box, or its farthest point is within r_B of
// every slice and every user's scan would accept at once, with no bisector
// left straddling the box and fewer than k facilities holding it.
template <class T>
void CpuSlice::collect( const T& t, typename T::NodeRef node )
{
    const uint32_t m = t.count( node );
    if( t.is_leaf( node ) )
    {
        const auto pts = t.points( node );
        for( uint32_t i = 0; i < m; ++i )
            found_.push_back( t.position( pts, i ) );
        return;
    }
    const auto ch = t.children( node );
    for( uint32_t i = 0; i < m; ++i )
        collect( t, t.child( ch, i ) );
}

// The walk below a node; may_accept: some accept radius of the slices its
// points can lie in reaches its box.
template <class T>
void CpuSlice::descend( const T& t, typename T::NodeRef node, uint32_t depth, Point2u q, uint32_t k, bool may_accept )
{
    const uint32_t m = t.count( node );
    if( !t.is_leaf( node ) )
    {
        const auto ch = t.children( node );
        for( uint32_t i = 0; i < m; ++i )
        {
            const auto c   = t.child( ch, i );
            bool       may = may_accept;
            const Step s   = step( t.box( c ), depth + 1, q, k, may );
            if( s == Step::take )
                collect( t, c );
            else if( s == Step::walk )
                descend( t, c, depth + 1, q, k, may );
        }
        return;
    }
    const uint32_t mask = mask_[depth];
    const auto     pts  = t.points( node );
    for( uint32_t i = 0; i < m; ++i )
    {
        const Point2u  u  = t.point( pts, i );
        const int64_t  dx = coord_diff( u.x, q.x ), dy = coord_diff( u.y, q.y );
        const int64_t  d2 = dx * dx + dy * dy;
        const uint32_t s  = slice_of( dx, dy, dx * dx, dy * dy );
        if( d2 > filter_.bound2[s] || !( mask >> s & 1u ) )
            continue;  // beyond the bounding arc, or slice skipped by step()
        // Algorithm 3, isRkNN(u): the k-th lower arc accept, then the scan
        // (shared/slice_verify.h) over the leaf's straddlers from the
        // inherited count.
        const size_t                       at = size_t( depth ) * kSlices + s;
        const std::vector<SliceSigEntry>& l  = lists_[at];
        if( d2 <= kth_lower2_[s] || slice_scan( l.data(), uint32_t( l.size() ), d2, 2 * dx, 2 * dy, k, cin_[at] ) )
            found_.push_back( t.position( pts, i ) );
    }
}

void CpuSlice::verify( Point2u q, uint32_t k )
{
    mask_[0] = ( 1u << kSlices ) - 1;
    for( uint32_t s = 0; s < kSlices; ++s )
        cin_[s] = 0;
    std::visit(
        [&]( const auto& t ) {
            if( t.empty() )
                return;
            // The root is walked from the whole sigLists (mask_[0]); only its
            // accept range is taken from reach().
            const auto& box = t.box( t.root() );
            const Reach r   = reach( q, box, true );
            if( maxdist2( q, box ) <= r.alo )
                collect( t, t.root() );
            else
                descend( t, t.root(), 0, q, k, r.m2 <= r.ahi );
        },
        ds_->user_tree );
}

ResultView CpuSlice::query( uint32_t q, uint32_t k, PhaseTimes& t )
{
    found_.clear();
    const Point2u q_pt = ds_->facilities[q];
    clock_.start();
    filter_.run( ds_->frame, ds_->facility_tree, q_pt, k );
    // The sorted sigLists, packed, are the walk's level-0 lists, appended
    // within the capacity build() reserved.
    for( uint32_t s = 0; s < kSlices; ++s )
    {
        std::vector<SliceSigEntry>& l = lists_[s];
        l.clear();
        kth_lower2_[s] = pack_slice_sig( filter_.sig[s], filter_.bound2[s], q_pt, k, std::back_inserter( l ) );
        accept2_[s]    = std::min( kth_lower2_[s], filter_.bound2[s] );
    }
    slice_geom::min_max( filter_.bound2, bound_lo_, bound_hi_ );
    slice_geom::min_max( accept2_, accept_lo_, accept_hi_ );
    clock_.lap( t.filter );
    verify( q_pt, k );
    clock_.lap( t.verify );
    return { nullptr, uint32_t( ds_->users.size() ), found_.data(), uint32_t( found_.size() ) };
}

std::unique_ptr<Method> make_cpu_slice()
{
    return std::make_unique<CpuSlice>();
}

}  // namespace rknn
