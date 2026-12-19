//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/inp/Tracking.hh
//---------------------------------------------------------------------------//
#pragma once

#include <limits>

#include "corecel/Types.hh"

#include "Quantities.hh"

namespace celeritas
{
namespace inp
{
//---------------------------------------------------------------------------//
/*!
 * Hard cutoffs for counters.
 */
struct TrackingLimits
{
    //! Don't limit the number of steps
    static inline constexpr size_type unlimited
        = std::numeric_limits<size_type>::max();

    //! Steps per track before killing it
    size_type steps{unlimited};
    //! Step iterations before aborting a run
    size_type step_iters{unlimited};
};

//---------------------------------------------------------------------------//
/*!
 * Tracking limits for the main stepping loop.
 */
struct CoreTrackingLimits : TrackingLimits
{
    //! Integration substeps during field propagation before ending the step
    size_type field_substeps{10};

    //! Stop electron/positron below this energy
    // TODO: Energy electron_energy = Energy{0.001};
};

//---------------------------------------------------------------------------//
/*!
 * Tracking limits for the optical stepping loop.
 */
struct OpticalTrackingLimits : TrackingLimits
{
    //! Surface physics iterations per step for tracks crossing a surface
    size_type surface_substeps{1};
};

//---------------------------------------------------------------------------//
/*!
 * Specify non-physical parameters which can affect the physics.
 */
struct Tracking
{
    //! Hard-coded cutoffs before giving up
    CoreTrackingLimits limits;
    //! Limits for the optical stepping loop
    OpticalTrackingLimits optical_limits;

    //! Hardcoded maximum step for debugging charged particles (none if zero)
    Length force_step_limit{};
};

//---------------------------------------------------------------------------//
}  // namespace inp
}  // namespace celeritas
