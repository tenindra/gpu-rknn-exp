// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

// InfZone containment phase (overview in cpu_infzone.h; zone construction
// in shared/influence_zone.h). Beyond the paper, the inner circle r_min is
// applied to nodes (InfluenceZone::box_in_zone): a box with maxdist2 <
// rmin2 is taken whole. Because the node test already computes mindist2
// for r_max and only checks maxdist2 inside r_min, no flag is passed down.
#include "methods/cpu_infzone/cpu_infzone.h"


namespace rknn {

void CpuInfzone::build( const Dataset& ds, const BuildOptions& options )
{
    ds_ = &ds;
    clock_ = PhaseClock( options.phases );
    zone_.reserve( ds.facility_tree );
    stack_.reserve( node_count( ds.user_tree ) );
    found_.reserve( ds.users.size() );
}

// Every user below a node, as answers: the inner circle holds its box.
template <class T>
void CpuInfzone::collect( const T& t, typename T::NodeRef nd )
{
    const uint32_t m = t.count( nd );
    if( t.is_leaf( nd ) )
    {
        const auto pts = t.points( nd );
        for( uint32_t i = 0; i < m; ++i )
            found_.push_back( t.position( pts, i ) );
        return;
    }
    const auto ch = t.children( nd );
    for( uint32_t i = 0; i < m; ++i )
        collect( t, t.child( ch, i ) );
}

template <class T>
void CpuInfzone::contain( const T& t )
{
    stack_.clear();
    if( !t.empty() )
        stack_.push_back( t.ref( t.root() ) );
    while( !stack_.empty() )
    {
        const auto nd = t.node( stack_.back() );
        stack_.pop_back();
        const InfluenceZone::BoxIn in = zone_.box_in_zone( t.box( nd ) );
        if( in == InfluenceZone::BoxIn::outside )
            continue;
        if( in == InfluenceZone::BoxIn::inside )
        {
            collect( t, nd );
            continue;
        }
        const uint32_t m = t.count( nd );
        if( t.is_leaf( nd ) )
        {
            const auto pts = t.points( nd );
            for( uint32_t i = 0; i < m; ++i )
                if( zone_.contains( t.point( pts, i ) ) )
                    found_.push_back( t.position( pts, i ) );
        }
        else
        {
            const auto ch = t.children( nd );
            for( uint32_t i = 0; i < m; ++i )
                stack_.push_back( t.ref( t.child( ch, i ) ) );
        }
    }
}

ResultView CpuInfzone::query( uint32_t q, uint32_t k, PhaseTimes& t )
{
    found_.clear();
    clock_.start();
    zone_.build( ds_->frame, ds_->facility_tree, ds_->facilities[q], k );
    clock_.lap( t.filter );
    std::visit( [&]( const auto& ut ) { contain( ut ); }, ds_->user_tree );
    clock_.lap( t.verify );
    return { nullptr, uint32_t( ds_->users.size() ), found_.data(), uint32_t( found_.size() ) };
}

std::unique_ptr<Method> make_cpu_infzone()
{
    return std::make_unique<CpuInfzone>();
}

}  // namespace rknn
