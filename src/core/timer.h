// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <chrono>

namespace rknn {

// Host wall clock: the driver's total_s, and PhaseClock below.
class Stopwatch
{
public:
    Stopwatch() : start_( clock::now() ) {}
    void   restart() { start_ = clock::now(); }
    double seconds() const
    {
        return std::chrono::duration<double>( clock::now() - start_ ).count();
    }

private:
    using clock = std::chrono::steady_clock;
    clock::time_point start_;
};

// Phase attribution. A method holds one, set in build()
// from BuildOptions::phases (the driver's --phases).
//   Off, as in every timing run: start() and lap() do nothing, no clock is
//   read between phases, and PhaseTimes stays "not applicable", so the
//   CSV's phase columns are empty.
//   On: lap() reads the host clock and nothing else; it never waits for the
//   device, so the query runs as it does in a timing run. GPU work a phase
//   issues is timed where the host waits for it: for a GPU method, the
//   verify phase's blocking result readback. Filter plus verify is then the
//   query's time, apart from the clock reads.
class PhaseClock
{
public:
    explicit PhaseClock( bool enabled = false ) : enabled_( enabled ) {}
    void start()
    {
        if( enabled_ )
            sw_.restart();
    }
    void lap( double& phase )
    {
        if( !enabled_ )
            return;
        phase = sw_.seconds();
        sw_.restart();
    }

private:
    bool      enabled_;
    Stopwatch sw_;
};

}  // namespace rknn
