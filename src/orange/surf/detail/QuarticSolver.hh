//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/surf/detail/QuarticSolver.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/cont/Array.hh"
#include "corecel/math/FerrariSolver.hh"
#include "orange/OrangeTypes.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//

//! Solve a quartic intersection
inline CELER_FUNCTION auto solve_intersections(
    Array<real_type, 5> const& input, SurfaceState on_surface)
    -> Array<real_type, 4>
{
    FerrariSolver solve{};
    if (on_surface == SurfaceState::on)
    {
        return solve(
            FerrariSolver::Real4{input[4], input[3], input[2], input[1]});
    }
    return solve(FerrariSolver::Real5{
        input[4], input[3], input[2], input[1], input[0]});
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
