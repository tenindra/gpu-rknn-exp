// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#pragma once
// Host-side OptiX 9 wrapper. The headers that engines and methods include from
// here never include the OptiX SDK: they see only these opaque types. The SDK
// host API is confined to this directory's .cpp files and the two internal
// headers they share (optix_context_impl.h, optix_pipeline.h).
#include <memory>

namespace rknn {

// One OptiX device context on the current CUDA device. Construct it inside a
// method's build(), never earlier: CPU methods must not create GPU contexts.
class OptixContext
{
public:
    OptixContext();
    ~OptixContext();
    OptixContext( const OptixContext& )            = delete;
    OptixContext& operator=( const OptixContext& ) = delete;

    struct Impl;
    Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace rknn
