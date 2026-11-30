// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rt-cone-slice-cudapre: pruning ran in the CUDA pre-pass (rt_prepass.cu);
// rays for candidates only.
#include "prune/none/none_device.h"
#define RKNN_RT_QUERY rknn::NoPruneQuery
#define RKNN_RT_CANDIDATES
#include "engine/rt/device/rt_programs.h"
