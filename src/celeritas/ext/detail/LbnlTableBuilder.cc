//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/LbnlTableBuilder.cc
//---------------------------------------------------------------------------//
#include "LbnlTableBuilder.hh"

#include <cmath>
#include <vector>

#include "corecel/Assert.hh"
#include "corecel/math/Turn.hh"

namespace celeritas
{
namespace detail
{
namespace
{
using Direction = inp::SurfaceLookupTable::Direction;
using DirectionBin = inp::SurfaceLookupTable::DirectionBin;

//! One degree in radians
double const deg = native_value_from(Turn_t<double>{1.0 / 360});

//---------------------------------------------------------------------------//
/*!
 * Convert Geant4's theta and phi indices to a direction about the normal.
 *
 * See \rstref{LBNL tables,optical_lbnl_properties} for the rotation.
 */
Direction to_direction(size_type theta_index, size_type phi_index, float weight)
{
    double const theta
        = (-90 + LbnlTableBuilder::theta_step * static_cast<int>(theta_index))
          * deg;
    double const phi
        = (-90 + LbnlTableBuilder::phi_step * static_cast<int>(phi_index))
          * deg;
    // In-plane and perpendicular components and the normal component of the
    // unit direction (see the class documentation)
    double const along = -std::cos(phi) * std::sin(theta);
    double const across = std::sin(phi);
    double const normal = std::cos(phi) * std::cos(theta);
    double const azimuth = std::atan2(across, along);
    double const polar = std::atan2(std::hypot(along, across), normal);

    Direction result;
    result.azimuth
        = native_value_to<Turn_t<float>>(static_cast<float>(azimuth));
    result.polar = native_value_to<Turn_t<float>>(static_cast<float>(polar));
    result.weight = weight;
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Collect the sampled directions that point away from the surface.
 *
 * Geant4 draws the theta index in [0, num_theta - 1) and the phi index in
 * [0, num_phi - 1) (the last index is never drawn: Geant4 bug report 2817).
 * A direction with index zero in either has an angle of -90 degrees and is
 * tangent to the surface (a polar angle of 90 degrees): it is not a reflection
 * into the incident medium, which the table requires to have a positive polar
 * cosine. Geant4 keeps all draws of such cells at about 75 % of incidence
 * angles and repeats all at the others (see the import documentation). The
 * import omits these cells.
 */
DirectionBin extract_row(Span<float const> values,
                         size_type incident,
                         size_type num_theta,
                         size_type num_phi)
{
    constexpr size_type num_incident = LbnlTableBuilder::num_incident;

    DirectionBin result;
    for (size_type p = 1; p + 1 < num_phi; ++p)
    {
        for (size_type t = 1; t + 1 < num_theta; ++t)
        {
            float const value = values[incident + num_incident * t
                                       + num_incident * num_theta * p];
            CELER_VALIDATE(std::isfinite(value) && value >= 0 && value <= 1,
                           << "LBNL angular distribution value " << value
                           << " at incidence " << incident << ", theta index "
                           << t << ", phi index " << p << " is outside [0, 1]");
            if (value > 0)
            {
                result.push_back(to_direction(t, p, value));
            }
        }
    }
    CELER_VALIDATE(!result.empty(),
                   << "LBNL angular distribution has no reflected direction "
                      "at incidence angle "
                   << incident << " degrees");
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Build the table from the values of one finish.
 */
inp::SurfaceLookupTable LbnlTableBuilder::operator()(
    Span<float const> values, size_type num_theta, size_type num_phi) const
{
    // The angles of the last indices must be valid directions
    CELER_VALIDATE(
        num_theta > 2 && num_phi > 2
            && -90 + theta_step * static_cast<int>(num_theta - 1) <= 90
            && -90 + phi_step * static_cast<int>(num_phi - 1) <= 90,
        << "invalid LBNL angular distribution table with " << num_theta
        << " theta and " << num_phi << " phi indices");
    CELER_VALIDATE(values.size() == num_incident * num_theta * num_phi,
                   << "invalid size " << values.size()
                   << " of LBNL angular distribution table: expected "
                   << num_incident * num_theta * num_phi);

    inp::SurfaceLookupTable result;
    // Bin i is centered on i degrees
    using Turn = Turn_t<double>;
    result.incident_polar_grid = {
        Turn{-0.5 / 360}, Turn{(num_incident - 0.5) / 360}, num_incident + 1};
    result.reflection.reserve(num_incident);
    for (size_type i = 0; i < num_incident; ++i)
    {
        result.reflection.push_back(extract_row(values, i, num_theta, num_phi));
    }

    CELER_ENSURE(result);
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
