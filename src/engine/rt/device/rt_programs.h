// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The cone-scene RT device programs, shared by every rt_*.cu module. A module
// includes one pruner's device header, defines RKNN_RT_QUERY (and
// RKNN_RT_CANDIDATES for a candidate-list module), then includes this file.
// All modules therefore trace identically and differ only in the pruning
// test compiled into ray generation.
#include <optix.h>

#include "core/exact.h"
#include "core/types.h"
#include "engine/rt/rt_params.h"

#ifndef RKNN_RT_QUERY
#error "define RKNN_RT_QUERY before including rt_programs.h"
#endif

using RtParams = rknn::RtLaunchParams<RKNN_RT_QUERY>;

// OptiX launch parameters (pipelineLaunchParamsVariableName = "params").
extern "C" { __constant__ RtParams params; }

// One user's ray (and, in-pipeline, its tests first).
// Payload layout: rt_params.h (kRtPayloadValues).
static __forceinline__ __device__ void rknn_user( const uint32_t ui )
{
    const rknn::UserRef u{ params.users, ui, params.q_pt };

#ifndef RKNN_RT_CANDIDATES
    if( rknn::rejects( params.query, u ) )
        return;
    if( rknn::accepts( params.query, u ) )
    {
        rknn::set_result_bit( params.result_bits, ui );
        return;
    }
#endif

    // Shares its computation with any geometry() call in the tests above.
    const rknn::UserToQuery g = u.geometry();

    uint32_t count = 0;  // displacing facilities found so far (payload 0)
    // A user at q's location (r2 == 0) has no facility strictly closer than
    // q: no ray, always an answer.
    if( g.r2 > 0 )
    {
        // r rounded UP: exact conversion and square root with round-up
        // rounding, so conversion never eats into the pad, fast-math or not.
        const float r    = __fsqrt_ru( __ll2float_ru( g.r2 ) );
        const float tmax = r + params.tmax_pad - rknn::kRayOriginZ;
        uint32_t    ux   = g.u.x, uy = g.u.y;
        uint32_t    r2lo = uint32_t( uint64_t( g.r2 ) ), r2hi = uint32_t( uint64_t( g.r2 ) >> 32 );
        optixTrace( params.traversable, make_float3( float( g.u.x ), float( g.u.y ), rknn::kRayOriginZ ),
                    make_float3( 0.0f, 0.0f, 1.0f ), 0.0f, tmax, 0.0f, OptixVisibilityMask( 255 ),
                    OPTIX_RAY_FLAG_NONE, 0, 1, 0, count, ux, uy, r2lo, r2hi );
    }
    if( count < params.k )
        rknn::set_result_bit( params.result_bits, ui );
}

extern "C" __global__ void __raygen__rknn()
{
#ifdef RKNN_RT_CANDIDATES
    // The candidates left by the CUDA pre-pass. Their count stays on the
    // device, so the launch has a fixed width and each thread takes the
    // candidates below the count at that stride.
    const uint32_t n = *params.candidate_count, width = optixGetLaunchDimensions().x;
    for( uint32_t i = optixGetLaunchIndex().x; i < n; i += width )
        rknn_user( params.candidates[i] );
#else
    rknn_user( optixGetLaunchIndex().x );
#endif
}

// The triangle is only a locator: the exact test decides, on the user
// coordinates and r2 carried in the payloads (never reloaded).
extern "C" __global__ void __anyhit__rknn()
{
    const uint32_t      f = params.triangle_facility[optixGetPrimitiveIndex()];
    const rknn::Point2u u{ optixGetPayload_1(), optixGetPayload_2() };
    const int64_t       r2 = int64_t( ( uint64_t( optixGetPayload_4() ) << 32 ) | optixGetPayload_3() );
    if( !rknn::displaces( u, params.facilities[f], r2 ) )
    {
        optixIgnoreIntersection();  // geometry slack/pad: not actually closer
        return;
    }
    const uint32_t count = optixGetPayload_0() + 1;
    optixSetPayload_0( count );
    if( count >= params.k )
        optixTerminateRay();  // k displacing facilities: not an answer
    else
        optixIgnoreIntersection();
}

extern "C" __global__ void __miss__rknn()
{
}
