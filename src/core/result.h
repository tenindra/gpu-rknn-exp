// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <vector>

namespace rknn {

// A method's answer for one (q, k), indexed by user position
// (core/dataset.h), in one of two forms:
//   a bitmask (words set): bit i % 32 of word i / 32 set iff user i is in
//     RkNN(q, k); bits past n_users in the last word are 0. The GPU
//     methods' form: each thread sets its own user's bit.
//   a list (words null): the n_listed positions in `listed`, each once, in
//     any order. The CPU methods' form: each answer is appended as it is
//     found, so nothing is set or cleared per answer.
// Owned by the method; valid until its next query() call.
struct ResultView
{
    const uint32_t* words    = nullptr;
    uint32_t        n_users  = 0;
    const uint32_t* listed   = nullptr;
    uint32_t        n_listed = 0;
};

inline uint32_t result_words( uint32_t n_users )
{
    return ( n_users + 31u ) / 32u;
}

uint64_t result_count( ResultView r );

// The result set as sorted file ids (user_ids: the dataset's, in the current
// user order). Independent of --order and of the binary that produced it.
std::vector<int64_t> result_ids( ResultView r, const std::vector<int64_t>& user_ids );

// Hash of the result SET: the sum (mod 2^64) of a 64-bit mix of each answer's
// user id. Order-independent by construction, so it needs no sort and no
// allocation (one pass over the bitmask or the list): the driver's work
// between two timed queries stays about as small as a popcount, and the
// GPU never idles long enough to pay a wake-up on the next query.
// Recorded in every CSV row: equal hashes mean equal result sets, across
// methods, orders and binaries. It says THAT two sets differ, not where;
// for that, rerun with --verify (rknn-cuda, rknn-optix) or --dump both runs
// and diff them. Assumes user ids are unique.
uint64_t result_hash( ResultView r, const std::vector<int64_t>& user_ids );

// got vs expected. missed = in expected only, extra = in got only.
// The first max_listed user positions of each kind are listed. A list with a
// position past n_users or listed twice throws: a defect, not a difference.
struct ResultDiff
{
    uint64_t              missed = 0, extra = 0;
    std::vector<uint32_t> first_missed, first_extra;
    bool                  identical() const { return missed == 0 && extra == 0; }
};

ResultDiff result_diff( ResultView got, ResultView expected, uint32_t max_listed );

}  // namespace rknn
