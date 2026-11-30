// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// cuda-slice: SLICE (Yang, Cheema, Lin, Zhang, ICDE 2014), bichromatic,
// with its pruning phase on the host (prune/slice/slice_filter.h, the code
// path cpu-slice runs, shared with Slice) and its verification
// (Algorithm 3) as a CUDA kernel over every user: the slice's bounding
// arc, its k-th lower arc, otherwise the scan of the slice's sigList in
// lower-arc order (methods/cuda_slice/cuda_slice_kernel.h). No user tree.
// Every user is decided exactly, so the answers are cpu-slice's.
#include <cstdint>
#include <memory>

#include "core/timer.h"
#include "cuda/device_buffer.h"
#include "cuda/device_dataset.h"
#include "cuda/result_readback.h"
#include "methods/cuda_slice/cuda_slice_kernel.h"
#include "methods/method.h"
#include "prune/slice/slice_filter.h"

namespace rknn {

class CudaSlice final : public Method
{
public:
    ~CudaSlice() override;
    void       build( const Dataset& ds, const BuildOptions& options ) override;
    ResultView query( uint32_t q, uint32_t k, PhaseTimes& t ) override;

private:
    const Dataset*                  ds_ = nullptr;
    SliceFilter<>   filter_;
    std::unique_ptr<DeviceDataset>  data_;
    std::unique_ptr<ResultReadback> readback_;
    // The sorted sigLists, packed per query: device buffer and pinned
    // staging, sized in build() for every facility in every slice.
    DeviceBuffer<SliceSigEntry> d_sig_;
    SliceSigEntry*              h_sig_ = nullptr;
    PhaseClock                  clock_;
};

std::unique_ptr<Method> make_cuda_slice();

}  // namespace rknn
