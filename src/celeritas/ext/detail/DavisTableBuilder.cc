//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/DavisTableBuilder.cc
//---------------------------------------------------------------------------//
#include "DavisTableBuilder.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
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

//---------------------------------------------------------------------------//
//! Transmitted directions must point into the far medium by more than this
constexpr float max_trans_cos = -1e-6f;

//---------------------------------------------------------------------------//
/*!
 * Convert a float to the double with the same shortest decimal representation.
 *
 * Input values are doubles, so the single precision values in the Geant4 data
 * become the decimal numbers they were written as (0.1f gives 0.1).
 */
double to_nearest_decimal(float value)
{
    char buffer[32];
    for (int digits = 1; digits <= 9; ++digits)
    {
        std::snprintf(buffer, sizeof(buffer), "%.*g", digits, double{value});
        if (std::strtof(buffer, nullptr) == value)
        {
            break;
        }
    }
    return std::strtod(buffer, nullptr);
}

//---------------------------------------------------------------------------//
/*!
 * Convert a (azimuth, polar angle) pair in radians to a stored direction.
 */
Direction to_direction(float azimuth, float polar)
{
    Direction result;
    result.azimuth = native_value_to<Turn_t<float>>(azimuth);
    result.cos_polar = std::cos(polar);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Extract the directions from a block, dropping (0, 0) padding.
 */
DirectionBin extract_block(Span<float const> block)
{
    CELER_EXPECT(block.size() % 2 == 0);
    DirectionBin result;
    result.reserve(block.size() / 2);
    for (size_type i = 0; i < block.size(); i += 2)
    {
        float const azimuth = block[i];
        float const polar = block[i + 1];
        if (azimuth == 0 && polar == 0)
        {
            continue;
        }
        result.push_back(to_direction(azimuth, polar));
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Extract the directions of a transmission block.
 *
 * Pairs that do not point below the surface are placeholders (e.g. polar
 * angle pi/2) and are dropped.
 */
DirectionBin extract_transmission_block(Span<float const> block)
{
    auto result = extract_block(block);
    result.erase(std::remove_if(result.begin(),
                                result.end(),
                                [](Direction const& dir) {
                                    return !(dir.cos_polar < max_trans_cos);
                                }),
                 result.end());
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Check a reflection block and return it, or raise a validation error.
 */
DirectionBin reflection_block(Span<float const> block_data, size_type block)
{
    auto bin = extract_block(block_data);
    CELER_VALIDATE(!bin.empty(),
                   << "Davis reflection block " << block << " is empty");
    for (auto const& dir : bin)
    {
        CELER_VALIDATE(dir.cos_polar > 0,
                       << "Davis reflection block " << block
                       << " has a direction below the surface");
    }
    return bin;
}

//---------------------------------------------------------------------------//
/*!
 * Require a transmitted direction in every bin that can transmit.
 *
 * Bin zero is skipped because it never has directions (Geant4 reads none below
 * one degree), so a reflectivity below one there is allowed.
 */
void validate_transmission(std::vector<DirectionBin> const& trans,
                           std::vector<double> const& reflectivity)
{
    for (size_type i = 1; i < trans.size(); ++i)
    {
        CELER_VALIDATE(reflectivity[i] >= 1 || !trans[i].empty(),
                       << "Davis transmission block " << i
                       << " has no transmitted direction but reflectivity "
                       << reflectivity[i]);
    }
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Build the per-degree Davis tables from raw RealSurface data.
 */
auto DavisTableBuilder::operator()(Span<float const> lut,
                                   Span<float const> refl,
                                   size_type pairs_per_block) const -> Result
{
    size_type const num_bins = refl.size();
    CELER_VALIDATE(num_bins > 0, << "empty Davis reflectivity table");
    CELER_VALIDATE(pairs_per_block > 0, << "invalid Davis block size");
    size_type const block_size = 2 * pairs_per_block;
    CELER_VALIDATE(lut.size() > 0 && lut.size() % (2 * block_size) == 0,
                   << "invalid size " << lut.size()
                   << " of Davis angular distribution table: expected a "
                      "multiple of "
                   << 2 * block_size);
    size_type const num_section_blocks = lut.size() / (2 * block_size);
    CELER_VALIDATE(num_section_blocks >= num_bins,
                   << "Davis angular distribution table has "
                   << num_section_blocks << " blocks per section but "
                   << num_bins << " reflectivities");
    auto get_block = [&](size_type block) {
        return lut.subspan(block * block_size, block_size);
    };

    Result result;
    // Uniform bins from zero to a quarter turn, for both input structs
    using Turn = Turn_t<double>;
    result.reflectivity.incident_polar_grid
        = {Turn{0}, Turn{0.25}, num_bins + 1};
    result.reflectivity.reflectivity.reserve(num_bins);
    auto& table = result.table;
    table.incident_polar_grid = result.reflectivity.incident_polar_grid;
    table.reflection.resize(num_bins);
    std::vector<DirectionBin> trans(num_bins);

    for (size_type i = 0; i < num_bins; ++i)
    {
        CELER_VALIDATE(refl[i] >= 0 && refl[i] <= 1,
                       << "Davis reflectivity " << refl[i] << " at index " << i
                       << " is outside [0, 1]");
        result.reflectivity.reflectivity.push_back(to_nearest_decimal(refl[i]));
        if (i == 0)
        {
            // Bin zero keeps its reflectivity (Geant4 reads it) but has no
            // directions: Geant4 uses none below one degree
            continue;
        }
        table.reflection[i] = reflection_block(get_block(i - 1), i - 1);
        trans[i]
            = extract_transmission_block(get_block(num_section_blocks + i));
    }

    bool const any_trans
        = std::any_of(trans.begin(), trans.end(), [](auto const& bin) {
              return !bin.empty();
          });
    if (any_trans)
    {
        validate_transmission(trans, result.reflectivity.reflectivity);
        table.transmission = std::move(trans);
    }

    CELER_ENSURE(result.reflectivity && result.table);
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
