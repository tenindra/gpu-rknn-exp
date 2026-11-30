// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// cpu-slice: SLICE (Yang, Cheema, Lin, Zhang, ICDE 2014), bichromatic, as
// published, on the in-memory trees (index/tree.h): the pruning phase of
// prune/slice/slice_filter.h (shared with cuda-slice and Slice) followed by
// SLICE's own verification (Algorithm 3).
// Single-threaded.
#include <cstdint>
#include <memory>
#include <vector>

#include "core/timer.h"
#include "methods/method.h"
#include "prune/slice/slice_filter.h"

namespace rknn {

class CpuSlice final : public Method
{
public:
    void       build( const Dataset& ds, const BuildOptions& options ) override;
    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override;

private:
    // A box against the slices (reach(), cpu_slice.cpp).
    struct Reach
    {
        uint32_t mask;      // the slices whose bounding arc it reaches inside
        int64_t  m2;        // its mindist2 from q, 0 when it holds q
        int64_t  blo;       // the least r_B over the slices its points can lie in
        int64_t  alo, ahi;  // with accept: the least and greatest accept radius there
    };
    Reach reach( Point2u q, const Box& b, bool accept ) const;
    enum class Step { skip, take, walk };
    Step step( const Box& box, uint32_t depth, Point2u q, uint32_t k, bool& may_accept );
    template <class T>
    void descend( const T& t, typename T::NodeRef node, uint32_t depth, Point2u q, uint32_t k, bool may_accept );
    template <class T>
    void collect( const T& t, typename T::NodeRef node );
    void verify( Point2u q, uint32_t k );

    const Dataset* ds_ = nullptr;
    PhaseClock     clock_;

    SliceFilter<> filter_;
    int64_t                       kth_lower2_[kSlices];  // per slice, of its sorted sigList
    int64_t                       accept2_[kSlices];     // per slice, min(kth_lower2_, r_B): the pruner's accept2
    // Per query: the least and greatest r_B and accept radius over the slices.
    int64_t bound_lo_ = 0, bound_hi_ = 0, accept_lo_ = 0, accept_hi_ = 0;

    // The user-tree walk's state per level (root 0) and slice: the
    // significant facilities whose bisector straddles the box, before the
    // box's cut, in sigList order (level 0: the whole sorted sigList), the
    // count of those holding the whole box, and the slices the box reaches
    // inside. Reserved in build().
    std::vector<std::vector<SliceSigEntry>> lists_;  // [depth * kSlices + s]
    std::vector<uint32_t>                   cin_;    // [depth * kSlices + s]
    std::vector<uint32_t>                   mask_;   // [depth]
    std::vector<uint32_t>                   found_;  // answer user positions
};

std::unique_ptr<Method> make_cpu_slice();

}  // namespace rknn
