// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The CUDA scan with a pruner's test in the kernel: cuda-scan
// (ScanEngine<NoPrune>, also the verification referee) and cuda-scan-*.
// All share one kernel, so they differ only in the pruning test. The kernel
// itself is checked against a CPU scan in tests/test_scan_cuda.cpp.
#include <cstdint>
#include <memory>

#include "core/timer.h"
#include "cuda/device_dataset.h"
#include "cuda/result_readback.h"
#include "engine/scan/scan_kernel.h"
#include "methods/method.h"

namespace rknn {

template <class P>
class ScanEngine final : public Method
{
public:
    void build( const Dataset& ds, const BuildOptions& options ) override
    {
        ds_       = &ds;
        data_     = std::make_unique<DeviceDataset>( ds );
        readback_ = std::make_unique<ResultReadback>( uint32_t( ds.users.size() ) );
        index_    = P::build( ds, options );
        P::upload( index_ );
        clock_    = PhaseClock( options.phases );
    }

    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override
    {
        clock_.start();
        const Point2u            q_pt = ds_->facilities[q];
        const typename P::Query pq    = P::prepare( index_, q_pt, k, MemSpace::Device );
        clock_.lap( t.filter );

        P::upload_query( index_, pq );
        readback_->clear_device();
        scan_launch( pq, data_->view(), q_pt, k, readback_->device_bits() );
        const ResultView result = readback_->fetch();
        clock_.lap( t.verify );
        return result;
    }

private:
    const Dataset*                  ds_ = nullptr;
    std::unique_ptr<DeviceDataset>  data_;
    std::unique_ptr<ResultReadback> readback_;
    typename P::Index               index_;
    PhaseClock                      clock_;
};

}  // namespace rknn
