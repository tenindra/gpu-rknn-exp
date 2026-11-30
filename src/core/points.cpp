// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "core/points.h"

#include <cstdio>
#include <memory>
#include <stdexcept>

namespace rknn {

namespace {

// Reads the whole file once and parses integers in place: USA has 24M
// lines, and stream extraction would take minutes.
class IntReader
{
public:
    explicit IntReader( const std::string& path ) : path_( path )
    {
        std::FILE* f = std::fopen( path.c_str(), "rb" );
        if( !f )
            throw std::runtime_error( "cannot open " + path );
        std::fseek( f, 0, SEEK_END );
        const long size = std::ftell( f );
        std::fseek( f, 0, SEEK_SET );
        buf_.reset( new char[size_t( size ) + 1] );
        if( size > 0 && std::fread( buf_.get(), 1, size_t( size ), f ) != size_t( size ) )
        {
            std::fclose( f );
            throw std::runtime_error( "cannot read " + path );
        }
        std::fclose( f );
        buf_[size_t( size )] = '\0';
        cur_               = buf_.get();
    }

    // The next whitespace-separated token as an integer; anything else is
    // an error (the format has no other tokens).
    int64_t next()
    {
        while( *cur_ == ' ' || *cur_ == '\n' || *cur_ == '\r' || *cur_ == '\t' )
            ++cur_;
        if( *cur_ == '\0' )
            throw std::runtime_error( path_ + ": unexpected end of file" );
        const char* start = cur_;
        auto        token = [&]() {
            const char* e = start;
            while( *e && *e != ' ' && *e != '\n' && *e != '\r' && *e != '\t' )
                ++e;
            return std::string( start, size_t( e - start ) );
        };
        bool neg = false;
        if( *cur_ == '-' )
        {
            neg = true;
            ++cur_;
        }
        int64_t v = 0;
        if( *cur_ < '0' || *cur_ > '9' )
            throw std::runtime_error( path_ + ": not an integer: '" + token() + "'" );
        while( *cur_ >= '0' && *cur_ <= '9' )
            v = v * 10 + ( *cur_++ - '0' );
        if( *cur_ != ' ' && *cur_ != '\n' && *cur_ != '\r' && *cur_ != '\t' && *cur_ != '\0' )
            throw std::runtime_error( path_ + ": not an integer: '" + token() + "'" );
        return neg ? -v : v;
    }

    bool at_end()
    {
        while( *cur_ == ' ' || *cur_ == '\n' || *cur_ == '\r' || *cur_ == '\t' )
            ++cur_;
        return *cur_ == '\0';
    }

private:
    std::string             path_;
    std::unique_ptr<char[]> buf_;
    const char*             cur_ = nullptr;
};

}  // namespace

RawPoints read_points( const std::string& path )
{
    IntReader in( path );
    RawPoints raw;
    const int64_t n = in.next();
    if( n < 0 )
        throw std::runtime_error( path + ": negative point count" );
    raw.frame.min_x = in.next();
    raw.frame.min_y = in.next();
    raw.frame.max_x = in.next();
    raw.frame.max_y = in.next();
    raw.ids.reserve( size_t( n ) );
    raw.xs.reserve( size_t( n ) );
    raw.ys.reserve( size_t( n ) );
    for( int64_t i = 0; i < n; ++i )
    {
        raw.ids.push_back( in.next() );
        raw.xs.push_back( in.next() );
        raw.ys.push_back( in.next() );
    }
    if( !in.at_end() )
        throw std::runtime_error( path + ": more lines than the header's count " + std::to_string( n ) );
    return raw;
}

}  // namespace rknn
