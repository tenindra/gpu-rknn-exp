// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The driver shared by rknn-cpu, rknn-cuda and rknn-optix: command line,
// measurement protocol, CSV output, --dump, --verify. All binaries
// run exactly this code; they differ only in the methods they contain.
#include <memory>
#include <vector>

#include "methods/registry.h"

namespace rknn {

struct DriverConfig
{
    const char*                    program;  // "rknn-cpu" / "rknn-cuda" / "rknn-optix"
    const std::vector<MethodInfo>& methods;
    // The --verify referee (cuda-scan); null in a binary without one.
    std::unique_ptr<Method> ( *make_referee )();
};

int driver_main( int argc, char** argv, const DriverConfig& config );

}  // namespace rknn
