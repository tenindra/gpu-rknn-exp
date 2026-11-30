// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <memory>

#include "methods/method.h"

namespace rknn {

// Pruning in ray generation.
std::unique_ptr<Method> make_rt_cone();
std::unique_ptr<Method> make_rt_cone_sixr();
std::unique_ptr<Method> make_rt_cone_12r();
std::unique_ptr<Method> make_rt_cone_slice();
std::unique_ptr<Method> make_rt_cone_tplpp();

// Pruning in a CUDA pass before the launch.
std::unique_ptr<Method> make_rt_cone_slice_cudapre();

}  // namespace rknn
