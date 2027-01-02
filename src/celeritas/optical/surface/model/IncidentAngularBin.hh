//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/IncidentAngularBin.hh
//! \sa test/celeritas/optical/LookupTableInteractor.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>

#include "corecel/Assert.hh"
#include "corecel/Types.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/Turn.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Find the incident angular bin from the cosine of the incidence angle.
 *
 * The incidence angle from zero to a quarter turn is divided into \c num_bins
 * uniform bins. The cosine is not clamped by the caller: one or more (head-on)
 * is in the first bin, and zero or less (grazing), down to -1, is in the last
 * bin. The index is capped at the last bin, which takes angles of a quarter
 * turn and above, and angles just below it whose quotient rounds up to the
 * number of bins.
 *
 * For 90 bins this is the lookup of Geant4's \c
 * G4OpBoundaryProcess::DielectricLUTDAVIS, which truncates the angle in
 * degrees to an integer and caps it at 89.
 */
inline CELER_FUNCTION size_type find_incident_angular_bin(real_type cos_theta,
                                                          size_type num_bins)
{
    CELER_EXPECT(cos_theta >= -1);
    CELER_EXPECT(num_bins > 0);
    if (cos_theta >= 1)
    {
        return 0;
    }
    real_type const theta = std::acos(cos_theta);
    real_type const quotient = theta * static_cast<real_type>(num_bins)
                               / native_value_from(Turn_t<real_type>{0.25});
    return min(static_cast<size_type>(quotient), num_bins - 1);
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
