// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "engine/scan/scan_methods.h"

#include "engine/scan/scan_engine.h"
#include "prune/12r/12r.h"
#include "prune/none/none.h"
#include "prune/sixr/sixr.h"
#include "prune/slice/slice.h"
#include "prune/tplpp/tplpp.h"

namespace rknn {

std::unique_ptr<Method> make_cuda_scan()       { return std::make_unique<ScanEngine<NoPrune>>(); }
std::unique_ptr<Method> make_cuda_scan_sixr()  { return std::make_unique<ScanEngine<Sixr>>(); }
std::unique_ptr<Method> make_cuda_scan_12r()   { return std::make_unique<ScanEngine<TwelveR>>(); }
std::unique_ptr<Method> make_cuda_scan_slice() { return std::make_unique<ScanEngine<Slice>>(); }
std::unique_ptr<Method> make_cuda_scan_tplpp() { return std::make_unique<ScanEngine<Tplpp>>(); }

}  // namespace rknn
