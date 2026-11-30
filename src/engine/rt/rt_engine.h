// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// RT over the cone scene, templated on a pruner P and where its test runs:
//   Placement::InPipeline   rejects/accepts in ray generation, one launch
//                           over all users (rt-cone, rt-cone-{sixr,12r,
//                           slice,tplpp})
//   Placement::CudaPrepass  rejects/accepts in a CUDA pass, one launch over
//                           compacted candidates (rt-cone-slice-cudapre)
#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "core/timer.h"
#include "cuda/device_buffer.h"
#include "cuda/device_dataset.h"
#include "cuda/result_readback.h"
#include "engine/rt/cone_scene.h"
#include "engine/rt/rt_params.h"
#include "engine/rt/rt_prepass.h"
#include "methods/method.h"
#include "optix/optix_program.h"
#include "prune/none/none.h"

namespace rknn {

enum class Placement
{
    InPipeline,
    CudaPrepass,
};

// The candidate launch's width. The count stays on the device, so the GPU
// never waits for a round trip to the host mid-query, and the launch cannot
// be sized to it: min(|U|, this) threads, each looping over the candidates
// at that stride. 2^16 made rt-cone-slice-cudapre slower at USA k = 200,
// about 250k candidates, which its threads then traced in series.
constexpr uint32_t kCandidateLaunchWidth = 1u << 18;

template <class P, Placement where>
class RtEngine final : public Method
{
    static constexpr bool prepass = where == Placement::CudaPrepass;
    // A candidate-list module has no pruning compiled into ray generation.
    using LaunchQuery = std::conditional_t<prepass, NoPruneQuery, typename P::Query>;

public:
    // ir_name: embedded module for this (P, where); see CMakeLists.txt.
    explicit RtEngine( const char* ir_name ) : ir_name_( ir_name ) {}

    void build( const Dataset& ds, const BuildOptions& options ) override
    {
        ds_       = &ds;
        ctx_      = std::make_unique<OptixContext>();
        data_     = std::make_unique<DeviceDataset>( ds );
        readback_ = std::make_unique<ResultReadback>( uint32_t( ds.users.size() ) );

        const ConeScene scene = build_cone_scene( ds.frame, ds.facilities );
        tmax_pad_             = scene.tmax_pad;
        triangle_facility_    = DeviceBuffer<uint32_t>( scene.triangle_facility );
        {
            // The GAS keeps its own copy of the triangles, so the vertex
            // buffer is needed only while it is built: at |F| = 10^5 it is
            // 3.6 GB that no query reads.
            const DeviceBuffer<float> vertices( scene.vertices );
            gas_ = std::make_unique<OptixGas>( *ctx_, vertices.data(), uint32_t( vertices.size() / 3 ) );
        }
        program_ = std::make_unique<OptixProgram>( *ctx_, embedded_ir( ir_name_ ), sizeof( RtLaunchParams<LaunchQuery> ),
                                                   kRtPayloadValues );
        if( prepass )
        {
            candidates_ = DeviceBuffer<uint32_t>( ds.users.size() );
            prepass_    = std::make_unique<Prepass>( uint32_t( ds.users.size() ) );
        }

        index_ = P::build( ds, options );
        P::upload( index_ );
        clock_ = PhaseClock( options.phases );
    }

    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override
    {
        clock_.start();
        const Point2u            q_pt = ds_->facilities[q];
        const typename P::Query pq    = P::prepare( index_, q_pt, k, MemSpace::Device );
        clock_.lap( t.filter );

        P::upload_query( index_, pq );
        RtLaunchParams<LaunchQuery> params = launch_params( q_pt, k );
        uint32_t                    width  = uint32_t( ds_->users.size() );
        if constexpr( prepass )
        {
            // The pre-pass sets accepted users' bits, so clear ahead of it.
            // Because the count stays on the device (kCandidateLaunchWidth),
            // the fixed-width launch runs even if zero candidates remain.
            readback_->clear_device();
            params.candidate_count = prepass_->run( pq, data_->view(), q_pt, readback_->device_bits(), candidates_.data() );
            width                  = std::min( width, kCandidateLaunchWidth );
        }
        if constexpr( !prepass )
            params.query = pq;
        if( width > 0 )
            program_->set_launch_params( &params, sizeof( params ) );
        if constexpr( !prepass )
            readback_->clear_device();
        if( width > 0 )
            program_->launch( width );
        const ResultView result = readback_->fetch();
        clock_.lap( t.verify );
        return result;
    }

private:
    RtLaunchParams<LaunchQuery> launch_params( Point2u q_pt, uint32_t k ) const
    {
        const DatasetView           d = data_->view();
        RtLaunchParams<LaunchQuery> p{};
        p.users             = d.users;
        p.facilities        = d.facilities;
        p.triangle_facility = triangle_facility_.data();
        p.candidates        = candidates_.data();
        p.result_bits       = readback_->device_bits();
        p.traversable       = gas_->traversable();
        p.tmax_pad          = tmax_pad_;
        p.q_pt              = q_pt;
        p.k                 = k;
        return p;
    }

    const char*    ir_name_;
    const Dataset* ds_       = nullptr;
    float          tmax_pad_ = 0;
    PhaseClock     clock_;
    // Declaration order is destruction order in reverse: everything that
    // lives in the OptiX context is declared after it.
    std::unique_ptr<OptixContext>   ctx_;
    std::unique_ptr<DeviceDataset>  data_;
    std::unique_ptr<ResultReadback> readback_;
    DeviceBuffer<uint32_t>          triangle_facility_;
    DeviceBuffer<uint32_t>          candidates_;
    std::unique_ptr<Prepass>        prepass_;
    std::unique_ptr<OptixGas>       gas_;
    std::unique_ptr<OptixProgram>   program_;
    typename P::Index               index_;
};

}  // namespace rknn
