//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/surf/detail/PlanarSolver.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"
#include "corecel/cont/Array.hh"
#include "corecel/math/Algorithms.hh"
#include "orange/OrangeTypes.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
//---------------------------------------------------------------------------//
//! Solve a planar intersection
CELER_CONSTEXPR_FUNCTION auto solve_intersections(
    Array<real_type, 2> const& input, SurfaceState on_surface)
    -> Array<real_type, 1>
{
    real_type const dist = -input[0] / input[1];
    bool const valid
        = celeritas::logical_all(on_surface == SurfaceState::off, dist > 0);
    return {valid ? dist : no_intersection()};
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
