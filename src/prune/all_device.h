// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Every pruner's device half, for the kernels that run the tests
// (engine/scan/scan_kernel.cu, engine/rt/rt_prepass.cu). Each of those
// instantiates its template for the Query types its methods use.
#include "prune/12r/12r_device.h"
#include "prune/none/none_device.h"
#include "prune/sixr/sixr_device.h"
#include "prune/slice/slice_device.h"
#include "prune/tplpp/tplpp_device.h"
