//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/phys/detail/PrimaryGeneratorUtils.hh
//! \sa test/celeritas/phys/PrimaryGenerator.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <variant>

#include "corecel/cont/Array.hh"
#include "corecel/cont/VariantUtils.hh"
#include "corecel/math/Quantity.hh"
#include "celeritas/inp/Events.hh"
#include "celeritas/inp/Quantities.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Convert a primary position distribution from centimeters to native units.
 */
inline inp::ShapeDistribution native_shape(inp::ShapeDistribution shape)
{
    auto to_native = [](Array<double, 3>& point) {
        for (double& x : point)
        {
            x = native_value_from(inp::Length{x});
        }
    };

    std::visit(Overload{[&](inp::PointDistribution& d) { to_native(d.value); },
                        [&](inp::UniformBoxDistribution& d) {
                            to_native(d.lower);
                            to_native(d.upper);
                        }},
               shape);
    return shape;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
