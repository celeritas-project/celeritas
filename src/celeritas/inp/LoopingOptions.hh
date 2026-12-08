//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/inp/LoopingOptions.hh
//---------------------------------------------------------------------------//
#pragma once

#include <map>

#include "corecel/math/Quantity.hh"
#include "celeritas/UnitTypes.hh"
#include "celeritas/phys/PDGNumber.hh"

namespace celeritas
{
namespace inp
{
//---------------------------------------------------------------------------//
/*!
 * Particle-dependent parameters for killing looping tracks.
 *
 * A charged track "loops" in a magnetic field when field propagation reaches
 * the maximum number of substeps without completing the step. Looping tracks
 * below the threshold energy are killed quickly, and those above it are given
 * more steps to escape.
 */
struct LoopingThreshold
{
    using Energy = Quantity<units::Mev, double>;

    //! Number of steps a looping track above the threshold takes before it's
    //! killed
    int max_trials{10};
    //! Energy below which looping tracks are killed quickly
    Energy threshold_energy{250};

    //! Whether the parameters are valid
    explicit operator bool() const
    {
        return max_trials > 0 && threshold_energy >= zero_quantity();
    }
};

//---------------------------------------------------------------------------//
/*!
 * Options for killing tracks that loop in a magnetic field.
 *
 * These correspond to the parameters of Geant4's \c G4Transportation and its
 * \c G4PropagatorInField .
 *
 * \todo Substeps are also technically particle-dependent.
 */
struct LoopingOptions
{
    //! Thresholds for killing looping tracks
    std::map<PDGNumber, LoopingThreshold> thresholds;
    //! Maximum number of substeps in the Geant4 field propagator
    int max_field_substeps{1000};

    //! Whether the parameters are valid
    explicit operator bool() const { return max_field_substeps >= 0; }
};

//---------------------------------------------------------------------------//
}  // namespace inp
}  // namespace celeritas
