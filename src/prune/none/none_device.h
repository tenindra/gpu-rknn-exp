// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include "core/exact.h"
#include "core/types.h"

namespace rknn {

// No pruning: every user is refined (rt-cone, cuda-scan, and the
// candidate-list RT module whose pruning ran in a CUDA pre-pass).
struct NoPruneQuery
{
};

RKNN_HOSTDEV bool rejects( const NoPruneQuery&, const UserRef& )
{
    return false;
}

RKNN_HOSTDEV bool accepts( const NoPruneQuery&, const UserRef& )
{
    return false;
}

}  // namespace rknn
