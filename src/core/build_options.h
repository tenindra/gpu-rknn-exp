// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once

namespace rknn {

// What the driver knows before build() that a method or a pruner may need
// to configure itself. Passed to Method::build and, by the engines, to
// every pruner's build (prune/pruner.h). Nothing about the queries: a
// method learns k from each query() call.
struct BuildOptions
{
    bool phases = false;  // --phases: record PhaseTimes, the host clock read
                          // at the end of each phase; never set in a timing
                          // run
};

}  // namespace rknn
