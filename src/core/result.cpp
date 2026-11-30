// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "core/result.h"

#include <algorithm>
#include <stdexcept>

namespace rknn {

namespace {
// f(position) for every answer, in either form.
template <class F>
void for_each_answer( ResultView r, F&& f )
{
    if( !r.words )
    {
        for( uint32_t i = 0; i < r.n_listed; ++i )
            f( r.listed[i] );
        return;
    }
    for( uint32_t w = 0; w < result_words( r.n_users ); ++w )
        for( uint32_t bits = r.words[w]; bits; bits &= bits - 1 )
            f( w * 32 + __builtin_ctz( bits ) );
}

// A list as a bitmask, for result_diff alone (correctness runs).
std::vector<uint32_t> as_words( ResultView r )
{
    std::vector<uint32_t> w( result_words( r.n_users ), 0 );
    for( uint32_t i = 0; i < r.n_listed; ++i )
    {
        const uint32_t p = r.listed[i];
        if( p >= r.n_users || ( w[p >> 5] >> ( p & 31u ) & 1u ) )
            throw std::logic_error( "result list: a position past |U| or listed twice" );
        w[p >> 5] |= 1u << ( p & 31u );
    }
    return w;
}
}  // namespace

uint64_t result_count( ResultView r )
{
    if( !r.words )
        return r.n_listed;
    uint64_t n = 0;
    for( uint32_t w = 0; w < result_words( r.n_users ); ++w )
        n += __builtin_popcount( r.words[w] );
    return n;
}

std::vector<int64_t> result_ids( ResultView r, const std::vector<int64_t>& user_ids )
{
    std::vector<int64_t> ids;
    for_each_answer( r, [&]( uint32_t p ) { ids.push_back( user_ids[p] ); } );
    std::sort( ids.begin(), ids.end() );
    return ids;
}

namespace {
// One splitmix64 step: golden-ratio increment and finaliser (Sebastiano
// Vigna's public-domain splitmix64.c), a 64-bit mix with full avalanche.
uint64_t mix64( uint64_t x )
{
    x += 0x9e3779b97f4a7c15ull;
    x = ( x ^ ( x >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
    x = ( x ^ ( x >> 27 ) ) * 0x94d049bb133111ebull;
    return x ^ ( x >> 31 );
}
}  // namespace

uint64_t result_hash( ResultView r, const std::vector<int64_t>& user_ids )
{
    uint64_t h = 0;
    for_each_answer( r, [&]( uint32_t p ) { h += mix64( uint64_t( user_ids[p] ) ); } );
    return h;
}

ResultDiff result_diff( ResultView got, ResultView expected, uint32_t max_listed )
{
    if( got.n_users != expected.n_users )
        throw std::invalid_argument( "result_diff: different user counts" );
    std::vector<uint32_t> got_list, expected_list;
    const uint32_t*       g = got.words ? got.words : ( got_list = as_words( got ) ).data();
    const uint32_t*       e = expected.words ? expected.words : ( expected_list = as_words( expected ) ).data();
    ResultDiff            d;
    for( uint32_t w = 0; w < result_words( got.n_users ); ++w )
    {
        uint32_t missed = e[w] & ~g[w];
        uint32_t extra  = g[w] & ~e[w];
        d.missed += __builtin_popcount( missed );
        d.extra += __builtin_popcount( extra );
        for( ; missed && d.first_missed.size() < max_listed; missed &= missed - 1 )
            d.first_missed.push_back( w * 32 + __builtin_ctz( missed ) );
        for( ; extra && d.first_extra.size() < max_listed; extra &= extra - 1 )
            d.first_extra.push_back( w * 32 + __builtin_ctz( extra ) );
    }
    return d;
}

}  // namespace rknn
