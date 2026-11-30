// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <string_view>

namespace rknn {

// An OptiX IR module compiled at build time and linked into the executable
// (cmake/OptixIr.cmake).
struct EmbeddedIr
{
    const unsigned char* data;
    std::size_t          size;
};

// Throws if no module of that name was embedded. Names are the second
// argument of rknn_add_optix_ir in CMakeLists.txt.
EmbeddedIr embedded_ir( std::string_view name );

}  // namespace rknn
