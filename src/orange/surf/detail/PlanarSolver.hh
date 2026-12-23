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
//! Input data for solving a planar intersection
struct PlanarIntersectionInput
{
    real_type displacement;
    real_type dot_pos;
    real_type dot_dir;
};

//---------------------------------------------------------------------------//
//! Solve a planar intersection
CELER_CONSTEXPR_FUNCTION auto solve_intersections(
    PlanarIntersectionInput const& input, SurfaceState on_surface)
    -> Array<real_type, 1>
{
    real_type const dist = (input.displacement - input.dot_pos) / input.dot_dir;
    bool const valid
        = celeritas::logical_all(on_surface == SurfaceState::off, dist > 0);
    return {valid ? dist : no_intersection()};
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
