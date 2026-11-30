// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rknn-optix: every method that traces rays (rt-*). It also links
// the cuda-scan kernel, used only as the --verify referee; cuda-scan is not
// one of this binary's methods (time it with rknn-cuda).
#include "driver/driver.h"
#include "engine/scan/scan_methods.h"
#include "methods/optix_methods.h"

int main( int argc, char** argv )
{
    return rknn::driver_main( argc, argv, { "rknn-optix", rknn::optix_methods(), rknn::make_cuda_scan } );
}
