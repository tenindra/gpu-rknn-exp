// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// A box against a bisector, both in the doubled frame relative to q (X =
// 2 (x - qx), shared/slice_verify.h): the bisector of q and a facility f is
// a X + b Y = c with (a, b) = f - q and c = a^2 + b^2, and a point is
// strictly closer to f than to q iff a X + b Y > c. A box [x0, x1] x
// [y0, y1] is decided by two corners: where a X + b Y is smallest (kIn when
// even that exceeds c: every point of the box is closer to f) and where it
// is largest (kOut when even that does not: no point is); otherwise the
// bisector straddles the box. Exact in int64: |a|, |b| < 2^26 and c < 2^53
// (core/tolerance.h, VTX), |X|, |Y| < 2^27. Used by cpu-slice, cpu-tplpp
// and TplppFilter.
#include <cstdint>

namespace rknn {

constexpr int kIn = 1, kOut = -1, kStraddle = 0;

inline int classify_box( int64_t a, int64_t b, int64_t c, int64_t x0, int64_t x1, int64_t y0, int64_t y1 )
{
    const int64_t lo = a * ( a > 0 ? x0 : x1 ) + b * ( b > 0 ? y0 : y1 );
    if( lo > c )
        return kIn;
    const int64_t hi = a * ( a > 0 ? x1 : x0 ) + b * ( b > 0 ? y1 : y0 );
    return hi <= c ? kOut : kStraddle;
}

}  // namespace rknn
