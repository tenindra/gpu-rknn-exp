// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Numeric tolerance policy for LOCATOR decisions (which users, facilities,
// nodes, vertices or ray lengths a method inspects before the exact judge
// in core/exact.h decides; the judge itself needs no tolerance).
//
// Rule 1: exact integers first. Any locator test expressible in int64 over
// stored coordinates (< 2^26, core/point_set.h) must be, with no tolerance:
//   * squared distances: dist2(a, b) < dist2(c, e) (< 2^53 each)
//   * bisector side: sign((2p - q - f) . (f - q)), terms < 2^27 * 2^26,
//     sum < 2^54
//   * orientation: cross products of coordinate differences (< 2^53)
//   * sectors/slices: signs of dx, dy and dy^2 vs. tan^2(boundary) * dx^2
//     (60 deg: 3; 30 deg: 1/3 and 3). No boundary ties: tan(30/60 deg) is
//     irrational (sqrt(3)), and axes are half-open by convention.
//   * point-to-box: mindist2 / maxdist2 (index/box.h)
//   * unavoidable integer sqrt: conservative integer sqrt, not double sqrt
//
// Rule 2: when a test cannot be exact, tolerance is set by error SOURCE
// (not by method) and derived beside it, so methods with the same source
// share the same bound and no method is padded more than its arithmetic
// requires. Always round towards undecided (reject less, accept less, widen
// search windows): more work, same answers.
//
//   F32  float32 geometry from integer coordinates: a few float32 spacings
//        at the largest magnitude, derived from frame/vertices at build
//        time (engine/rt/cone_scene.h tmax_pad; rt-rknn and rt-infzone
//        pad_).
//
//   F64  double bounds from a short op sequence on integer inputs. SLICE
//        arcs (prune/slice/slice_filter.h) need cos D of a facility's angle
//        D to a slice boundary without trig: unit direction f (1 sqrt, 2
//        divs), cos D = f . b, sin D = |f x b| for boundary unit vector b,
//        angle pad p = kF64AngleRad via cos(D +- p) = cos D cos p -+
//        sin D sin p (cos p -> 1, sin p -> p), then d2 / (4 cos^2). Every
//        product and sum forming the cosine has magnitude <= 1 and rounds
//        by <= 1 ulp, so |delta cos| < 2^-48.
//        Two constants cover this together: kF64AngleRad shifts cos by
//        sin D * p (> 2^-48 whenever sin D > 2^-18); closer to the axis,
//        cos is within 2^-37 of 1, the bound's relative error is < 2^-47,
//        and kF64Relative covers it. The pad is on the angle because near
//        90 deg cos D tends to 0, so a bounded absolute error in it is an
//        unbounded relative error in the arc d2 / (4 cos^2 D), which no
//        relative pad on the value covers. f64_round_up/down then convert
//        to int64 towards undecided. Also used for InfZone r_max and
//        cpu-slice box tests.
//
//   VTX  zone vertices (intersections of two bisectors,
//        shared/influence_zone.h): exact rationals in __int128, no
//        tolerance (built on host for every caller; never slope-intercept).
//        In the doubled frame P = 2 (p - q), bisector(q, f) is a X + b Y =
//        c with (a, b) = f - q (|a|, |b| < 2^26) and c = a^2 + b^2 < 2^53.
//        A vertex is (X/D, Y/D) with |D| < 2^53, |X|, |Y| < 2^80; parallel
//        iff D == 0; third-line side sign(a3 X + b3 Y - c3 D) * sign(D)
//        stays < 2^108 in __int128. Facilities at q's location (d2 == 0, by
//        location not index) give a = b = c = 0 (D == 0 with every line,
//        looking parallel) and never displace q, so zone builders skip
//        them. Vertex distances (which overflow int128, e.g. 2x farthest
//        vertex) are bounds computed in double and rounded outward.
#include <cmath>
#include <cstdint>

namespace rknn {

constexpr double kF64AngleRad = 0x1p-30;  // >> 2^-48 cosine error bound (above)
constexpr double kF64Relative = 0x1p-40;  // >> 2^-47 largest relative value error

// A double bound to int64, rounded towards undecided. Values beyond int64
// clamp to INT64_MAX, which every test treats as "no bound".
inline int64_t f64_round_up( double v )
{
    v = std::ceil( v * ( 1 + kF64Relative ) );
    return v >= 9.2e18 ? INT64_MAX : int64_t( v );
}

inline int64_t f64_round_down( double v )
{
    v = std::floor( v * ( 1 - kF64Relative ) );
    return v >= 9.2e18 ? INT64_MAX : v <= 0 ? 0 : int64_t( v );
}

// F32: the float32 spacing at magnitude x (x >= 0), the unit every float32
// error budget uses (engine/rt/cone_scene.h, methods/rt_rknn,
// methods/rt_infzone).
inline double f32_spacing( double x )
{
    const float f = float( x );
    return double( std::nextafter( f, INFINITY ) - f );
}

// The F32 pad every ray-traced scene adds to its ray lengths or its
// triangles: a ray origin is the float32 of an integer coordinate (half a
// spacing per axis, spacing / sqrt 2 in distance), vertex rounding shifts
// the crossing or edge by vertex_spacings of the spacing at the largest
// vertex magnitude, OptiX's own ray/triangle arithmetic is taken as
// kOptixSpacings more, and the sum is scaled by kSafety. Each site says
// where its vertex term comes from (engine/rt/cone_scene.h, methods/rt_rknn,
// methods/rt_infzone). OptiX publishes no error bound for its ray/triangle
// test, so the two constants are budgets, not derivations, and kSafety is
// the margin over the modelled terms. The far-corner test set
// (tests/data/farcorner_*, a 60,000,000-wide frame, where float32 spacing
// is largest) validates them for every RT method under --verify.
constexpr double kOptixSpacings = 2.0;
constexpr double kSafety        = 2.0;

inline double f32_pad( double max_origin, double vertex_spacings, double max_vertex )
{
    return kSafety * ( f32_spacing( max_origin ) / std::sqrt( 2.0 ) +
                       ( vertex_spacings + kOptixSpacings ) * f32_spacing( max_vertex ) );
}

}  // namespace rknn
