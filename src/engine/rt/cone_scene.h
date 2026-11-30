// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <vector>

#include "core/points.h"
#include "core/types.h"

namespace rknn {

// Float geometry for the cone-based RT methods, built once per dataset.
// A ray per user finds candidate facilities; the exact decision is always
// made with core/exact.h on integer coordinates, so the float geometry only
// has to be conservative (never miss a facility that displaces q).
//
// Encoding: facility f gets a 45-degree cone with apex at (f, z = 0), so a
// vertical ray from user u crosses it at height d(u, f). The ray is traced
// to height z = d(u, q) + pad, so every facility strictly closer than q is
// hit and the any-hit program counts it after the exact test.
//
// Tessellation (engine/rt/cone_scene.cpp): concentric z-bands from
// [0, band_base] up to 1.05 times the frame diagonal (defaults: 16
// quads/ring, 1.25x band growth). Ring polygons are CIRCUMSCRIBED (pushed
// out by 1/cos(pi/nseg)), so in exact geometry the mesh never lies above
// the true cone and never reports a crossing late; float32's error is the
// pad's (below). Shared ring directions keep the mesh watertight;
// REQUIRE_SINGLE_ANYHIT_CALL plus OptiX's built-in shared-edge/vertex
// tie-break ensures one hit per cone (optix/optix_program.cpp; tested on
// OptiX 9.0).
struct ConeScene
{
    std::vector<float>    vertices;           // xyz, 3 vertices per triangle
    std::vector<uint32_t> triangle_facility;  // facility position per triangle
    float                 tmax_pad = 0;       // see below
};

// Ray length padding (F32 in core/tolerance.h), derived per dataset at
// build time. A ray from u ends at height z = r + tmax_pad (OptiX tmax =
// r + tmax_pad - kRayOriginZ, rt_params.h), with r = dist(u, q) rounded UP
// (__fsqrt_ru of __ll2float_ru; immune to fast-math). The pad must cover
// every float32 error that can raise a displacing facility's crossing above
// r. Every ray origin and vertex coordinate is an int64 or double value
// (a vertex's with double cos and sin) rounded to float32 once; with
// u(x) = float32 spacing:
//   * ray origin x, y off by <= u(M_o)/2 each; the cone rises 1 per unit of
//     horizontal distance, so the crossing moves by <= u(M_o)/sqrt(2)
//   * vertex x, y, z off by <= u(M_v)/2 each -> ring-triangle crossing
//     <= (1/2 + 1/sqrt(2)) u(M_v) <= 1.21 u(M_v)
//   * OptiX's own ray/triangle arithmetic: no published bound, budgeted as
//     kOptixSpacings u(M_v)
//   => tmax_pad = kSafety * ( u(M_o)/sqrt(2) + (1.21 + kOptixSpacings) u(M_v) )
//      = f32_pad( M_o, 1.21, M_v ). kOptixSpacings and kSafety are budgets
//      (core/tolerance.h), validated by tests/data/farcorner_* under --verify.
// Not modelled: the float32 sum r + tmax_pad - kRayOriginZ (rt_programs.h)
// rounds to nearest, by up to u(tmax) <= u(M_v) over its two additions,
// which kSafety's margin covers.
// M_o = frame.max_extent() (upper bound on shifted ray origin coordinates),
// M_v = max |vertex coordinate| of the emitted scene (cones reach 1.05 frame
// diagonals beyond the facilities).
ConeScene build_cone_scene( const Frame& frame, const std::vector<Point2u>& facilities );

}  // namespace rknn
