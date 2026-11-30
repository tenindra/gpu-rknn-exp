// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <vector>

namespace rknn {

// n query positions: i mod n_facilities for i in [0, n). Callers enforce
// their own rule: the driver takes n <= n_facilities or a whole number of
// passes above it, rknn-prune-stats only n <= n_facilities.
//
// Why a prefix: a facility file holds the leading |F| of a seeded
// permutation (tools/gen_dataset.py), so its prefix is already a uniform
// sample, and the files of one source and seed are nested across |F|. A
// sweep over them therefore runs the SAME n queries at every |F| >= n, and
// a prefix of them below (a fresh draw of 100 from 1000 shares only ~10
// points with 100 from 100, confounding query choice with |F|).
//
// Why whole passes when |F| < n: at |F| = 100 all facilities are tested
// (no sampling error), and 10 passes make the same 1000 timed calls as
// |F| = 1000 does, so timing jitter averages over as many; each pass runs
// in order, so a query repeats only after every other facility has run.
// Provenance is the facility set's seed in the CSV `facilities` stem.
std::vector<uint32_t> query_facilities( uint32_t n_facilities, uint32_t n );

}  // namespace rknn
