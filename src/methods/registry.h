// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <memory>
#include <string_view>
#include <vector>

#include "methods/method.h"

namespace rknn {

struct MethodInfo
{
    const char*               name;  // CLI and CSV name
    const char*               description;
    std::unique_ptr<Method> ( *make )();
};

// Throws std::invalid_argument for names not in `methods`.
const MethodInfo& find_method( const std::vector<MethodInfo>& methods, std::string_view name );

}  // namespace rknn
