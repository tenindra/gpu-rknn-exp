// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "methods/optix_methods.h"

#include "engine/rt/rt_methods.h"
#include "methods/rt_infzone/rt_infzone.h"
#include "methods/rt_rknn/rt_rknn.h"

namespace rknn {

const std::vector<MethodInfo>& optix_methods()
{
    static const std::vector<MethodInfo> methods = {
        { "rt-rknn", "RT-RkNN (competitor), re-implemented", make_rt_rknn },
        { "rt-infzone", "InfZone: zone on the host, containment as a ray trace", make_rt_infzone },
        { "rt-cone", "RT cone scene, no pruning", make_rt_cone },
        { "rt-cone-sixr", "RT + Six-regions in ray generation", make_rt_cone_sixr },
        { "rt-cone-12r", "RT + 12-Region in ray generation", make_rt_cone_12r },
        { "rt-cone-slice", "RT + SLICE in ray generation", make_rt_cone_slice },
        { "rt-cone-tplpp", "RT + TPL++ (filter on the host, bisector count) in ray generation", make_rt_cone_tplpp },
        { "rt-cone-slice-cudapre", "RT + SLICE in a CUDA pre-pass", make_rt_cone_slice_cudapre },
    };
    return methods;
}

}  // namespace rknn
