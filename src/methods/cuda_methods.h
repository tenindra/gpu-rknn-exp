// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <vector>

#include "methods/registry.h"

namespace rknn {

// Methods built into rknn-cuda: CUDA kernels only, no OptiX.
const std::vector<MethodInfo>& cuda_methods();

}  // namespace rknn
