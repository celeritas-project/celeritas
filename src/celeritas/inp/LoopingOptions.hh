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
 * Low-energy charged particles in a magnetic field can spiral for a long time
 * while depositing little energy. These "looping" tracks are flagged when
 * field propagation reaches its maximum number of substeps without completing
 * the step. Those below the threshold energy are killed quickly; those above
 * it are given more chances to escape.
 */
struct LoopingThreshold
{
    using Energy = Quantity<units::Mev, double>;

    //! Max looping steps above the threshold energy before the track is killed
    int max_trials{10};
    //! Energy below which looping tracks are killed quickly [MeV]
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
 * \todo Substeps are also technically particle-dependent.
 */
struct LoopingOptions
{
    //! Thresholds for killing looping tracks
    std::map<PDGNumber, LoopingThreshold> thresholds;
    //! Maximum number of substeps in the field propagator
    int max_field_substeps{1000};

    //! Whether the parameters are valid
    explicit operator bool() const { return max_field_substeps >= 0; }
};

//---------------------------------------------------------------------------//
}  // namespace inp
}  // namespace celeritas
