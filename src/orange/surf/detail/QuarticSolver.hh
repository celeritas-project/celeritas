//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/surf/detail/QuarticSolver.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/math/FerrariSolver.hh"
#include "orange/OrangeTypes.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//

//! Input data for solving a quartic intersection
using QuarticIntersectionInput = FerrariSolver::Real5;

//! Solve a quartic intersection
inline CELER_FUNCTION auto solve_intersections(
    QuarticIntersectionInput const& input, SurfaceState on_surface)
    -> Array<real_type, 4>
{
    FerrariSolver solve{};
    if (on_surface == SurfaceState::on)
    {
        auto [a, b, c, d, e] = input;
        return solve(FerrariSolver::Real4{a, b, c, d});
    }
    return solve(input);
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
