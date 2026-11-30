// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "methods/cpu_methods.h"

#include "methods/cpu_infzone/cpu_infzone.h"
#include "methods/cpu_slice/cpu_slice.h"
#include "methods/cpu_tplpp/cpu_tplpp.h"

namespace rknn {

const std::vector<MethodInfo>& cpu_methods()
{
    static const std::vector<MethodInfo> methods = {
        { "cpu-slice", "SLICE", make_cpu_slice },
        { "cpu-infzone", "InfZone", make_cpu_infzone },
        { "cpu-tplpp", "TPL++", make_cpu_tplpp },
    };
    return methods;
}

}  // namespace rknn
