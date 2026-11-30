// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// cpu-tplpp: TPL++ (Yang, Cheema, Lin, Wang, VLDB 2015, Section 3.3), TPL
// with its filtering replaced by Algorithm 1 (isFiltered: disjoint groups of
// facilities that jointly cover an entry) and Optimization 2 (every facility
// reached joins the filtering set S_fil), on the in-memory trees
// (index/tree.h).
// Verification is TPL's: candidates counted against S_fil, then rounds that
// open the facility nodes the filtering skipped and their children: each
// node is chosen once, and every candidate listed under it tests its
// entries itself. Beyond the paper: the TPL++ pruner's accept radius, half
// of q's k-th nearest facility's distance (cpu_tplpp.cpp).
// Single-threaded.
#include <cstdint>
#include <memory>
#include <vector>

#include "core/timer.h"
#include "methods/method.h"
#include "prune/tplpp/tplpp_filter.h"

namespace rknn {

class CpuTplpp final : public Method
{
public:
    void       build( const Dataset& ds, const BuildOptions& options ) override;
    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override;

private:
    using Filter   = TplppFilter<>;  // with the skipped nodes, for the rounds
    using Bisector = Filter::Bisector;
    using DBox     = Filter::DBox;

    // A user that fewer than k facilities of S_fil prune, still to be
    // decided by the rounds: counter = k - that count, pending = the
    // facility nodes not yet opened that overlap its circle (centred at it
    // through q: mindist2 < r2). An int32_t counter is enough:
    // below k = 2^31 it is positive, and from there k is above |F|
    // (core/point_set.h), where the filter skips no node (a skip needs k
    // bisectors of S_fil), so no candidate reaches the rounds that read it.
    struct Candidate
    {
        uint32_t position;  // in Dataset::users
        Point2u  u;         // its point, so the rounds read it here
        int64_t  r2;        // dist2(u, q)
        int32_t  counter;
        int32_t  pending;   // -1 once rejected
    };

    // Each a template over the trees it walks (index/tree.h): U the user
    // tree's, F the facility tree's.
    template <class F>
    bool step( const F& ft, const Box& box, uint32_t depth, uint32_t count_in, uint32_t& count_in_child, Point2u q,
               uint32_t k, int64_t far2 );
    template <class U, class F>
    void descend( const U& ut, const F& ft, typename U::NodeRef node, uint32_t depth, uint32_t count_in, Point2u q,
                  uint32_t k, bool may_accept );
    template <bool Accept, class U, class F>
    void leaf( const U& ut, const F& ft, typename U::NodeRef node, uint32_t depth, uint32_t count_in, Point2u q,
               uint32_t k );
    template <class U>
    void collect( const U& ut, typename U::NodeRef node );
    void candidates( Point2u q, uint32_t k );
    template <class F>
    void rounds( const F& ft );

    const Dataset* ds_ = nullptr;

    PhaseClock     clock_;

    // Facility tree: points per subtree and level (leaves 0), for the
    // rounds; by node number (index/tree.h's id()), as are head_ and listed_.
    std::vector<uint32_t> fcount_, flevel_;

    // Per query: S_fil (as bisectors) and the facility nodes Algorithm 1
    // skipped (prune/tplpp/tplpp_filter.h, shared with the TPL++ pruner),
    // and the accept radius, floor(d_k^2 / 4) (INT64_MAX: every user).
    Filter  filter_;
    int64_t accept2_ = 0;

    // The user-tree walk's state per level (root 0): the facilities of S_fil
    // straddling the box and the skipped facility nodes that can overlap the
    // circle of a user in it; its outputs: answers, candidates and the
    // nodes overlapping their circles.
    std::vector<std::vector<uint32_t>> fac_, node_;
    std::vector<uint32_t>              found_;  // answers, the walk's then the rounds' (the result's list form)
    std::vector<Candidate>             cands_;
    std::vector<uint32_t>              pend_;   // node ids, cands_[i].pending of them per candidate in order

    // Rounds: per facility node the candidates whose circle it overlaps (a
    // pool of (candidate, next) links).
    struct Link
    {
        uint32_t cand, next;
    };
    std::vector<Link>     pool_;
    std::vector<uint32_t> head_, listed_;  // per node: first link (UINT32_MAX none), candidates listed
    std::vector<uint32_t> active_;         // the nodes with candidates listed, in no order
};

std::unique_ptr<Method> make_cpu_tplpp();

}  // namespace rknn
