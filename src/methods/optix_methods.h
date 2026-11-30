// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <vector>

#include "methods/registry.h"

namespace rknn {

// Methods built into rknn-optix: everything that traces rays.
const std::vector<MethodInfo>& optix_methods();

}  // namespace rknn
