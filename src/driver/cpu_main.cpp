// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rknn-cpu: the CPU competitors. Links no CUDA or OptiX, so it builds and
// runs on machines without a GPU and never creates a GPU context.
#include "driver/driver.h"
#include "methods/cpu_methods.h"

int main( int argc, char** argv )
{
    return rknn::driver_main( argc, argv, { "rknn-cpu", rknn::cpu_methods(), nullptr } );
}
