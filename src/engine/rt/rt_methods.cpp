// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "engine/rt/rt_methods.h"

#include "engine/rt/rt_engine.h"
#include "prune/12r/12r.h"
#include "prune/none/none.h"
#include "prune/sixr/sixr.h"
#include "prune/slice/slice.h"
#include "prune/tplpp/tplpp.h"

namespace rknn {

namespace {
template <class P, Placement where>
std::unique_ptr<Method> make( const char* ir_name )
{
    return std::make_unique<RtEngine<P, where>>( ir_name );
}
constexpr Placement InPipeline  = Placement::InPipeline;
constexpr Placement CudaPrepass = Placement::CudaPrepass;
}  // namespace

// The IR names are the modules declared in CMakeLists.txt.
std::unique_ptr<Method> make_rt_cone()        { return make<NoPrune, InPipeline>( "rt_cone" ); }
std::unique_ptr<Method> make_rt_cone_sixr()        { return make<Sixr, InPipeline>( "rt_sixr" ); }
std::unique_ptr<Method> make_rt_cone_12r()         { return make<TwelveR, InPipeline>( "rt_12r" ); }
std::unique_ptr<Method> make_rt_cone_slice() { return make<Slice, InPipeline>( "rt_slice" ); }
std::unique_ptr<Method> make_rt_cone_tplpp()       { return make<Tplpp, InPipeline>( "rt_tplpp" ); }

std::unique_ptr<Method> make_rt_cone_slice_cudapre() { return make<Slice, CudaPrepass>( "rt_candidates" ); }

}  // namespace rknn
