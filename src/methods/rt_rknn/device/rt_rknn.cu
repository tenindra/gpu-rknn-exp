// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rt-rknn device programs (RT-RkNN, Section 3.4 and Algorithm 2): a ray per
// user from above the scene straight down; the any-hit program counts the
// occluders hit and terminates the ray at k. The competitor's own module,
// independent of the cone-scene programs in engine/rt/device/, and in the
// same form as theirs (rt_programs.h).
//
// From Algorithm 2: the count, the early termination at k, one ray per
// user; its isRkNN is the count below k after the trace. Added, as
// infrastructure: the user's coordinates and r2 in payloads
// (rt_rknn_params.h), the exact int64 judge in the any-hit (the occluder
// is a float32 locator padded outward), no ray for a user at q's location
// (no facility can be strictly closer), the result as one bit per user,
// the occluder's data read by primitive index from one flat array (as the
// cone scene's any-hit reads its facility), and the occluder's weight (the
// zone merges the bisectors of facilities at one location into one line).
#include <optix.h>

#include "core/exact.h"
#include "core/types.h"
#include "methods/rt_rknn/rt_rknn_params.h"

extern "C" { __constant__ rknn::RtRknnParams params; }

// Payload layout: rt_rknn_params.h (kRtRknnPayloadValues).
extern "C" __global__ void __raygen__rknn()
{
    const uint32_t      idx = optixGetLaunchIndex().x;
    const rknn::Point2u u   = params.users[idx];
    const int64_t       r2  = rknn::dist2( u, params.q );
    uint32_t            count = 0;  // displacing facilities found so far (payload 0)
    if( r2 > 0 )
    {
        uint32_t ux = u.x, uy = u.y;
        uint32_t r2lo = uint32_t( uint64_t( r2 ) ), r2hi = uint32_t( uint64_t( r2 ) >> 32 );
        optixTrace( params.traversable, make_float3( float( u.x ), float( u.y ), params.z_origin ),
                    make_float3( 0.0f, 0.0f, -1.0f ), 0.0f, params.tmax, 0.0f, OptixVisibilityMask( 255 ),
                    OPTIX_RAY_FLAG_NONE, 0, 1, 0, count, ux, uy, r2lo, r2hi );
    }
    if( count < params.k )
        rknn::set_result_bit( params.result_bits, idx );
}

// The occluder is only a locator: the exact test decides, on the user
// coordinates and r2 carried in the payloads (never reloaded).
extern "C" __global__ void __anyhit__rknn()
{
    const rknn::RtRknnHit hit = params.hits[optixGetPrimitiveIndex()];
    const rknn::Point2u   u{ optixGetPayload_1(), optixGetPayload_2() };
    const int64_t         r2 = int64_t( ( uint64_t( optixGetPayload_4() ) << 32 ) | optixGetPayload_3() );
    if( !rknn::displaces( u, hit.facility, r2 ) )
    {
        optixIgnoreIntersection();  // the pad's slack: not actually closer
        return;
    }
    const uint32_t count = optixGetPayload_0() + hit.weight;
    optixSetPayload_0( count );
    if( count >= params.k )
        optixTerminateRay();  // k displacing facilities: not an answer
    else
        optixIgnoreIntersection();
}

extern "C" __global__ void __miss__rknn()
{
}
