// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// rt-infzone device programs: InfZone's containment phase traced instead of
// searched. The zone is star-shaped with q in its kernel (InfZone paper,
// Lemma 11), so the triangles (q, v_i, v_{i+1}) over its angle-sorted
// polygon tile it exactly and do not overlap. The two circles decide a user
// first, as in cpu-infzone and cuda-infzone; for the rest, one ray straight
// up at the fan (layout in rt_infzone.cpp): a triangle it hits names a
// sector, as the binary search in shared/zone_device.h does on the CPU and
// in cuda-infzone. Triangles 0..n-1 map 1-to-1 to sectors; a sector cut to
// the frame takes overflow triangles at n+, with its sector in
// params.extra_sector.
//
// Each sector's three edge lines are moved out by the pad (F32,
// core/tolerance.h) before its piece is cut to the frame and fanned into
// triangles (rt_infzone.cpp), so hits can land in a neighbouring sector;
// the any-hit checks exact sector membership before testing the edge,
// using 64-bit emulation in shared/zone_device_rt.h because nvcc
// --optix-ir rejects __int128.
#include <optix.h>

#include "core/exact.h"
#include "core/types.h"
#include "methods/rt_infzone/rt_infzone_params.h"
#include "shared/zone_device_rt.h"

extern "C" { __constant__ rknn::RtInfzoneParams params; }

extern "C" __global__ void __raygen__rknn()
{
    const uint32_t      idx = optixGetLaunchIndex().x;
    const rknn::Point2u u   = params.users[idx];
    const int64_t       dx  = rknn::coord_diff( u.x, params.q.x );
    const int64_t       dy  = rknn::coord_diff( u.y, params.q.y );
    const int64_t       d2  = dx * dx + dy * dy;
    // The two circles first, as cpu-infzone and cuda-infzone run them
    // (zone_contains): no ray for a user they decide.
    if( d2 > params.rmax2_up )
        return;
    if( d2 < params.rmin2 )
    {
        rknn::set_result_bit( params.result_bits, idx );
        return;
    }
    uint32_t inside = 0, X = uint32_t( int32_t( 2 * dx ) ), Y = uint32_t( int32_t( 2 * dy ) );
    optixTrace( params.traversable, make_float3( float( u.x ), float( u.y ), 0.0f ), make_float3( 0.0f, 0.0f, 1.0f ),
                0.0f, params.tmax, 0.0f, OptixVisibilityMask( 255 ), OPTIX_RAY_FLAG_NONE, 0, 1, 0, inside, X, Y );
    if( inside )
        rknn::set_result_bit( params.result_bits, idx );
}

extern "C" __global__ void __anyhit__rknn()
{
    const uint32_t t = optixGetPrimitiveIndex();
    const uint32_t i = t < params.n ? t : params.extra_sector[t - params.n];
    const int64_t  X = int32_t( optixGetPayload_1() ), Y = int32_t( optixGetPayload_2() );
    if( !rknn::zone_in_sector( params.polygon, params.n, i, X, Y ) )
    {
        optixIgnoreIntersection();  // the pad's slack: a neighbour's triangle
        return;
    }
    // The user's own sector, and there is exactly one: its edge decides.
    const rknn::ZoneEdge& e = params.polygon[i];
    if( e.a * X + e.b * Y <= e.c )
        optixSetPayload_0( 1 );
    optixTerminateRay();
}

extern "C" __global__ void __miss__rknn()
{
}
