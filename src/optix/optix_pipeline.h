// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Internal to src/optix/*.cpp (includes the OptiX SDK): error checking and
// module/pipeline creation for OptixProgram (optix/optix_program.h defines
// the entry points, header-only SBT and `params` contract).
#include <optix.h>

#include <cstdint>

#include "optix/embedded_ir.h"
#include "optix/optix_context.h"

namespace rknn {

void optix_check( OptixResult r, const char* what );

struct OptixPipelineParts
{
    OptixModule       module   = nullptr;
    OptixProgramGroup raygen   = nullptr;
    OptixProgramGroup miss     = nullptr;
    OptixProgramGroup hitgroup = nullptr;
    OptixPipeline     pipeline = nullptr;
};

// Module, the three program groups and the linked pipeline with its stack
// sizes: traversable graph a single GAS, triangles only, no exceptions,
// launch params in `params`, max trace depth 1.
OptixPipelineParts create_pipeline( const OptixContext& ctx, EmbeddedIr ir, uint32_t num_payload_values );
void               destroy_pipeline( OptixPipelineParts& p );

}  // namespace rknn
