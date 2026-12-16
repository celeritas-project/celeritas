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
#include "corecel/Constants.hh"
#include "corecel/math/Turn.hh"

namespace celeritas
{
namespace detail
{
namespace
{
using Direction = inp::SurfaceLookupTable::Direction;
using DirectionBin = inp::SurfaceLookupTable::DirectionBin;

constexpr double pi = static_cast<double>(constants::pi);
constexpr double deg = pi / 180;

//---------------------------------------------------------------------------//
/*!
 * Convert Geant4's theta and phi indices to a direction about the normal.
 *
 * See the class documentation for the rotation.
 */
Direction to_direction(size_type theta_index, size_type phi_index, float weight)
{
    double const theta = (-90 + 4 * static_cast<int>(theta_index)) * deg;
    double const phi = (-90 + 5 * static_cast<int>(phi_index)) * deg;
    double const cos_polar = std::cos(phi) * std::cos(theta);
    double const azimuth
        = std::atan2(std::sin(phi), -std::cos(phi) * std::sin(theta));

    Direction result;
    result.azimuth = Turn_t<float>{static_cast<float>(azimuth / (2 * pi))};
    result.cos_polar = static_cast<float>(cos_polar);
    result.weight = weight;
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Collect the sampled, upward directions of one incidence angle.
 *
 * Geant4 draws the theta index in [0, num_theta - 1) and the phi index in
 * [0, num_phi - 1), and a direction with index zero in either has a polar
 * angle of 90 degrees.
 */
DirectionBin extract_row(Span<float const> values, size_type incident)
{
    constexpr size_type nt = LbnlTableBuilder::num_theta;
    constexpr size_type np = LbnlTableBuilder::num_phi;
    constexpr size_type ni = LbnlTableBuilder::num_incident;

    DirectionBin result;
    for (size_type p = 1; p + 1 < np; ++p)
    {
        for (size_type t = 1; t + 1 < nt; ++t)
        {
            float const value = values[incident + ni * t + ni * nt * p];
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
    Span<float const> values) const
{
    CELER_VALIDATE(values.size() == num_incident * num_theta * num_phi,
                   << "invalid size " << values.size()
                   << " of LBNL angular distribution table: expected "
                   << num_incident * num_theta * num_phi);

    inp::SurfaceLookupTable result;
    // Bin i is centered on i degrees
    using Turn = Turn_t<double>;
    result.incident_polar_grid = {
        Turn{-0.5 / 360}, Turn{(num_incident - 0.5) / 360}, num_incident + 1};
    result.reflectivity.assign(num_incident, 1.f);
    result.reflection.reserve(num_incident);
    for (size_type i = 0; i < num_incident; ++i)
    {
        result.reflection.push_back(extract_row(values, i));
    }

    CELER_ENSURE(result);
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
