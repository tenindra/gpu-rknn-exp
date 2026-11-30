// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// cpu-infzone: InfZone (Cheema, Lin, Zhang, Zhang, ICDE 2011), bichromatic,
// as published, on the in-memory trees (index/tree.h): the influence zone
// of shared/influence_zone.h (shared with cuda-infzone, rt-infzone and
// rt-rknn) followed by its containment phase (Section IV-A). InfZone has no
// verification: a user in the zone is an answer.
// Single-threaded.
#include <cstdint>
#include <memory>
#include <vector>

#include "core/timer.h"
#include "methods/method.h"
#include "shared/influence_zone.h"

namespace rknn {

class CpuInfzone final : public Method
{
public:
    void       build( const Dataset& ds, const BuildOptions& options ) override;
    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override;

private:
    template <class T>
    void contain( const T& t );
    template <class T>
    void collect( const T& t, typename T::NodeRef nd );

    const Dataset* ds_ = nullptr;
    InfluenceZone  zone_;
    PhaseClock     clock_;

    // Scratch, reserved in build(): the user-tree stack (nodes, as
    // index/tree.h's TreeRef) and the answers (user positions, the
    // result's list form, core/result.h).
    std::vector<TreeRef>  stack_;
    std::vector<uint32_t> found_;
};

std::unique_ptr<Method> make_cpu_infzone();

}  // namespace rknn
