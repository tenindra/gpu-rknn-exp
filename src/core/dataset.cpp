// Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
// SPDX-License-Identifier: MIT

#include "core/dataset.h"

#include <stdexcept>
#include <utility>

namespace rknn {

Dataset make_dataset( PointSet&& facilities, PointSet&& users )
{
    if( facilities.frame != users.frame )
        throw std::runtime_error( facilities.name + " and " + users.name +
                                  " have different frames; pair files generated from the same input" );

    Dataset ds;
    ds.facilities_name = std::move( facilities.name );
    ds.users_name      = std::move( users.name );
    ds.facilities      = std::move( facilities.points );
    ds.users           = std::move( users.points );
    ds.facility_ids    = std::move( facilities.ids );
    ds.user_ids        = std::move( users.ids );
    ds.frame           = facilities.frame;
    ds.facility_tree   = std::move( facilities.tree );
    ds.user_tree       = std::move( users.tree );
    return ds;
}

}  // namespace rknn
