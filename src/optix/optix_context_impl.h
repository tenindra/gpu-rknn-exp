// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The one definition of OptixContext::Impl, shared by the files that
// include the OptiX host API (optix_context.cpp, optix_program.cpp,
// optix_pipeline.cpp, optix_mesh_scene.cpp).
#include <optix.h>

#include "optix/optix_context.h"

namespace rknn {

struct OptixContext::Impl
{
    OptixDeviceContext context = nullptr;
};

}  // namespace rknn
