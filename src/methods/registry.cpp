// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "methods/registry.h"

#include <stdexcept>
#include <string>

namespace rknn {

const MethodInfo& find_method( const std::vector<MethodInfo>& methods, std::string_view name )
{
    for( const MethodInfo& m : methods )
        if( m.name == name )
            return m;
    throw std::invalid_argument( "unknown method '" + std::string( name ) + "' (see --list)" );
}

}  // namespace rknn
