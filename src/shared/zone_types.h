// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The zone's polygon as host and device code both see it. Split out of
// shared/zone_device.h so that a module which cannot use `__int128` --
// every OptiX one, since nvcc --optix-ir rejects it -- can have the
// layouts without the test built on them (shared/zone_device_rt.h).
// <cstdint> and core/types.h only.
#include <cstdint>

#include "core/types.h"

namespace rknn {

// One vertex of the zone's polygon and the edge leaving it, in angular
// order from q (InfluenceZone::PolyVertex and lines[edge]):
//   * the vertex's direction (X, Y), two 128-bit integers split into halves
//     (the sector search needs only the direction; the denominator D > 0
//     is dropped);
//   * lower: the direction is in the lower half (Y < 0, or Y == 0 and X < 0);
//   * the edge's line a X + b Y = c; the pruned side is a X + b Y > c.
// Only int64 and uint32 fields, so host and device lay it out alike.
struct ZoneEdge
{
    uint64_t xlo;
    int64_t  xhi;
    uint64_t ylo;
    int64_t  yhi;
    int64_t  a, b, c;
    uint32_t lower;
    uint32_t pad;
};

// The zone as the containment test reads it (host or device pointer).
// Trivially copyable: a kernel argument or launch parameter.
struct ZoneView
{
    const ZoneEdge* RKNN_RESTRICT edges;
    uint32_t                      n;
    Point2u                       q;
    int64_t                       rmax2_up;  // >= r_max^2 (Lemma 10)
    int64_t                       rmin2;     // d2 < rmin2: within r_min (Lemma 9), in the zone
};

}  // namespace rknn
