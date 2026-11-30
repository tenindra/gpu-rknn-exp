// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rknn-cuda: the CUDA methods (cuda-scan*, cuda-infzone, cuda-slice). Links
// CUDA but no OptiX.
#include "driver/driver.h"
#include "engine/scan/scan_methods.h"
#include "methods/cuda_methods.h"

int main( int argc, char** argv )
{
    return rknn::driver_main( argc, argv, { "rknn-cuda", rknn::cuda_methods(), rknn::make_cuda_scan } );
}
