// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// A CSV written by appending: rows go after whatever the file holds, the
// header once at the top of a new file, or to stdout when the path is empty.
// A file whose first line is not `header` (a column added or removed since
// it was written) is refused: its rows would not line up.
#include <cstdio>
#include <stdexcept>
#include <string>

namespace rknn {

class CsvOut
{
public:
    CsvOut( const std::string& path, const char* header )
    {
        if( path.empty() )
        {
            f_ = stdout;
            std::fputs( header, f_ );
            return;
        }
        if( FILE* existing = std::fopen( path.c_str(), "r" ) )
        {
            char       line[512] = { 0 };
            const bool has       = std::fgets( line, sizeof line, existing ) != nullptr;
            std::fclose( existing );
            if( has && std::string( line ) != header )
                throw std::runtime_error( path + ": its header is not this build's; start a new file" );
        }
        f_ = std::fopen( path.c_str(), "a" );
        if( !f_ )
            throw std::runtime_error( "cannot open " + path );
        if( std::ftell( f_ ) == 0 )
            std::fputs( header, f_ );
    }
    ~CsvOut()
    {
        if( f_ && f_ != stdout )
            std::fclose( f_ );
    }
    CsvOut( const CsvOut& )            = delete;
    CsvOut& operator=( const CsvOut& ) = delete;
    FILE*   get() const { return f_; }

private:
    FILE* f_ = nullptr;
};

}  // namespace rknn
