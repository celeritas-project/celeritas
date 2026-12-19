//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/DavisIncidentBin.hh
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
 * Find the Davis bin of an incidence angle from its cosine.
 *
 * The incidence angle from zero to a quarter turn is divided into \c num_bins
 * uniform bins. A cosine of one or more (head-on) is in the first bin, and a
 * cosine of zero or less (grazing) is in the last bin. In single precision the
 * quotient can round up to the number of bins just below the last edge, so the
 * index is capped.
 *
 * The reflectivity and the look-up table of a Davis surface must use this
 * function so that the bin of the reflectivity that chose between reflection
 * and transmission is the bin of the table list that gives the direction.
 */
inline CELER_FUNCTION size_type davis_incident_bin(real_type cos_theta,
                                                   size_type num_bins)
{
    CELER_EXPECT(num_bins > 0);
    size_type const last_bin = num_bins - 1;
    if (cos_theta >= 1)
    {
        return 0;
    }
    if (cos_theta <= 0)
    {
        return last_bin;
    }
    real_type const theta = std::acos(cos_theta);
    real_type const quotient = theta * static_cast<real_type>(num_bins)
                               / native_value_from(Turn_t<real_type>{0.25});
    return min(static_cast<size_type>(quotient), last_bin);
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
