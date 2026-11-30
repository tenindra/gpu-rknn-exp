// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>

#include "core/build_options.h"
#include "core/dataset.h"
#include "core/result.h"

namespace rknn {

// Self-reported breakdown of one query, in seconds (core/timer.h's
// PhaseClock: host clock only under --phases, no device wait; fields stay
// negative in timing runs -> empty CSV columns). The authoritative time is
// the driver's total_s.
// The two phases every RkNN paper reports: filter is the per-query work on
// the facilities, on the host, before any user is examined (a pruner's
// host preparation, SLICE's or TPL++'s filtering, InfZone's zone, of which
// rt-rknn runs the pruning phase alone); it issues no GPU work.
// verify is the pass over the users and what it is given to run on: for a
// GPU method, the per-query uploads and rt-rknn's occluders or
// rt-infzone's fan and their BVHs, and it ends when the result bitmask is
// back on the host, whose blocking readback waits for all of that GPU work.
struct PhaseTimes
{
    double filter = -1;
    double verify = -1;
};

// One RkNN method. The driver owns the measurement protocol
// (driver/driver.cpp: untimed build(), one untimed warm-up query, then
// timed query() calls with only count, hash and CSV in between,
// core/result.h).
//
// Rules for implementations:
//   * Touch no GPU API before build(); CPU methods must not create a GPU
//     context.
//   * Assume nothing about the queries to come: k arrives with each query().
//     Per-query scratch (heaps, per-sector or per-slice lists, staging and
//     device buffers for them) is owned by the method and reused across
//     queries, never allocated afresh per query. What has a bound known
//     from the data alone (the tree's size, |U|, |F|) is allocated for it in
//     build(); what k or the data sets (a k-heap, a zone's vertices) starts
//     smaller and grows with the input, in the query that needs it, and
//     keeps its capacity for the next.
//   * query() returns only once the answer is in host memory (the result
//     readback waits for every launch), so total_s covers all of the
//     method's work.
//   * The returned view is indexed by user position in the Dataset passed
//     to build() (which may be reordered, --order), stays valid until the
//     next query() call, and uses the form natural to the method: list for
//     CPU, bitmask for GPU (core/result.h).
//   * The Dataset passed to build() outlives the method; keeping a pointer
//     to it is fine.
class Method
{
public:
    virtual ~Method() = default;

    virtual void       build( const Dataset& ds, const BuildOptions& options ) = 0;
    virtual ResultView query( uint32_t q, uint32_t k, PhaseTimes& phases ) = 0;
};

}  // namespace rknn
