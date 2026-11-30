// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <vector>

#include "methods/registry.h"

namespace rknn {

// Methods built into rknn-cpu. No CUDA or OptiX anywhere in this binary.
const std::vector<MethodInfo>& cpu_methods();

}  // namespace rknn
