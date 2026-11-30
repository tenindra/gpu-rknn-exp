// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// The pruner contract. Documentation only; the engines are templates over any
// type P that provides the following.
//
// Device half, in <family>_device.h (compilable by g++, nvcc and
// nvcc --optix-ir; no standard library beyond <cstdint>):
//
//   struct <Name>Query { ... };        trivially copyable per-(q, k) data;
//                                      pointers inside refer to host or
//                                      device memory (see MemSpace)
//   RKNN_HOSTDEV bool rejects( const <Name>Query&, const UserRef& u );
//   RKNN_HOSTDEV bool accepts( const <Name>Query&, const UserRef& u );
//
//   u (core/exact.h) is the user's index plus q; a test calls u.geometry()
//   for its coordinates and distances. Callers always evaluate:
//       if( rejects( query, u ) ) return;                      // no ray
//       if( accepts( query, u ) ) { set result bit; return; }  // no ray
//       g = u.geometry(); ...refine with g.r2...
//   and the compiler computes geometry() once however many calls use it.
//   Two bool functions rather than one function returning a three-way enum:
//   with the enum, NVVM keeps the verdict in a register and adds a compare
//   and branch per user; two predicates compile to exactly the code of
//   writing both if statements inline (verified on -O3 PTX output).
//
// Host half, in <family>.h:
//
//   struct P {
//       using Query = <Name>Query;
//       using Index = ...;             per dataset: host data, device mirrors,
//                                      per-query scratch and staging (below)
//       static constexpr const char* name;
//       static Index build( const Dataset&, const BuildOptions& );  untimed
//       static void  upload( Index& );                          untimed
//       static Query prepare( Index&, Point2u q_pt, uint32_t k,
//                             MemSpace );                          timed
//       static void  upload_query( Index&, const Query& );        timed
//   };
//
// Phases: engines time prepare(..., Device) as filter (host-only, no GPU
// work), then call upload_query() in verify to enqueue any device-backed
// per-query copy (TPL++'s S_fil; no-op for others) first on the stream,
// ahead of clear_device() and launch.
//
// prepare() is timed, so it allocates nothing afresh: Index owns and
// reuses per-query scratch (heaps, per-sector/per-slice arrays; hence
// non-const Index&). The one exception is scratch that k or the data sizes,
// which grows in the query that first needs more and keeps its capacity,
// since nothing tells a pruner which k it will be asked (method.h).
//
// Per-query data: Query travels in RT launch parameters or CUDA kernel
// arguments, so it stays small (inline scalars/radii, never q, which comes
// via UserRef). Larger state (TPL++'s S_fil) lives in Index-owned host or
// device buffers per MemSpace (host callers: test_pruner_soundness.cpp,
// rknn-prune-stats), referenced by pointer in Query.
//
// Placements: identical tests run in ray generation (in-pipeline rt-cone-*),
// in a CUDA pre-pass (rt-cone-slice-cudapre), in the scan kernel
// (cuda-scan-*), and on host (soundness test, rknn-prune-stats), which is
// what makes the placement comparison clean.
//
// Numerics (core/tolerance.h): exact integers wherever possible; double
// radii round towards undecided (reject up, accept down) with the
// derivation beside them.
//
// Soundness (tests/test_pruner_soundness.cpp, against a CPU scan):
//   rejects(...)  =>  u is not in RkNN(q, k)
//   accepts(...)  =>  u is in RkNN(q, k)
// Returning false is always sound (NoPrune returns false for both, folding
// away at compile time).
#include "core/build_options.h"
#include "core/dataset.h"
#include "core/types.h"
