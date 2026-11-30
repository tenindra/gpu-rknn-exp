// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <memory>

#include "methods/method.h"

namespace rknn {

// cuda-scan is both a timed method and the verification referee.
std::unique_ptr<Method> make_cuda_scan();
std::unique_ptr<Method> make_cuda_scan_sixr();
std::unique_ptr<Method> make_cuda_scan_12r();
std::unique_ptr<Method> make_cuda_scan_slice();
std::unique_ptr<Method> make_cuda_scan_tplpp();

}  // namespace rknn
