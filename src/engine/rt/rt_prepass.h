// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <memory>

#include "core/types.h"

namespace rknn {

// The CUDA pass before the RT launch (rt-cone-slice-cudapre): run
// rejects/accepts on every user, set the result bit of each accepted user,
// and compact the indices of undecided users into d_candidates. run()
// leaves the candidate count on the device and returns a pointer to it,
// without synchronising (engine/rt/rt_engine.h, kCandidateLaunchWidth).
//
// Compaction is cub::DeviceSelect::Flagged: the classification kernel
// writes a byte flag per user (undecided or not) and sets the accept bits,
// then the select compacts the flagged indices in order. This keeps the
// full user order (--order morton) for the launch, and avoids a per-thread
// atomic on one counter, which serialises the threads. The flag array, the
// select's temporary storage and the count are allocated once here, never
// per query. run() is instantiated in rt_prepass.cu for SliceQuery.
class Prepass
{
public:
    explicit Prepass( uint32_t n_users );
    ~Prepass();
    Prepass( const Prepass& )            = delete;
    Prepass& operator=( const Prepass& ) = delete;

    template <class Query>
    const uint32_t* run( const Query& query, DatasetView d, Point2u q_pt, uint32_t* d_result_bits,
                         uint32_t* d_candidates );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rknn
