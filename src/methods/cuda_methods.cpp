// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "methods/cuda_methods.h"

#include "engine/scan/scan_methods.h"
#include "methods/cuda_infzone/cuda_infzone.h"
#include "methods/cuda_slice/cuda_slice.h"

namespace rknn {

const std::vector<MethodInfo>& cuda_methods()
{
    static const std::vector<MethodInfo> methods = {
        { "cuda-scan", "CUDA scan, no pruning; verification referee", make_cuda_scan },
        { "cuda-scan-sixr", "CUDA scan + Six-regions", make_cuda_scan_sixr },
        { "cuda-scan-12r", "CUDA scan + 12-Region", make_cuda_scan_12r },
        { "cuda-scan-slice", "CUDA scan + SLICE", make_cuda_scan_slice },
        { "cuda-scan-tplpp", "CUDA scan + TPL++", make_cuda_scan_tplpp },

        // Not an engine and pruner pair.
        { "cuda-infzone", "InfZone: zone on the host, containment as a CUDA kernel", make_cuda_infzone },
        { "cuda-slice", "SLICE: filtering on the host, verification as a CUDA kernel", make_cuda_slice },
    };
    return methods;
}

}  // namespace rknn
