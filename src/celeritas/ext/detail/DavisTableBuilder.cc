//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/DavisTableBuilder.cc
//---------------------------------------------------------------------------//
#include "DavisTableBuilder.hh"

#include <algorithm>
#include <utility>
#include <vector>

#include "corecel/Assert.hh"
#include "corecel/io/Logger.hh"
#include "corecel/math/Turn.hh"

namespace celeritas
{
namespace detail
{
namespace
{
using Direction = inp::LookupTableDirection;
using MultisetDirection = inp::SurfaceLookupTable::MultisetDirection;

//---------------------------------------------------------------------------//
/*!
 * Transmitted directions must have a polar angle (in turns) above this to be
 * kept.
 *
 * Placeholder pairs have polar angle pi/2 stored as a float, which is a
 * quarter turn plus about 1e-8: the margin (about 1e-6 radians) excludes them.
 */
constexpr Turn_t<float> min_trans_polar{0.25f + 2e-7f};

/*!
 * A transmitted direction must have a polar angle (in turns) at most this.
 *
 * A half turn is a direction opposite to the normal; the margin allows for
 * pi stored as a float.
 */
constexpr Turn_t<float> max_trans_polar{0.5f + 2e-7f};

//! A quarter turn: the polar angle of a direction tangent to the surface
constexpr Turn_t<float> quarter_turn{0.25f};

//---------------------------------------------------------------------------//
/*!
 * Convert a (azimuth, polar angle) pair in radians to a stored direction.
 */
Direction to_direction(float azimuth, float polar)
{
    Direction result;
    result.azimuth = native_value_to<Turn_t<float>>(azimuth);
    result.polar = native_value_to<Turn_t<float>>(polar);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Extract the directions from a block, dropping (0, 0) padding.
 *
 * Every block has the same number of pairs, so a block with fewer distinct
 * directions holds (0, 0) pairs in the rest; the files do not document this.
 */
MultisetDirection extract_block(Span<float const> block)
{
    CELER_EXPECT(block.size() % 2 == 0);
    MultisetDirection result;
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
 * A polar angle above half a turn is an error. Pairs that do not point
 * below the surface are placeholders (e.g. polar
 * angle pi/2, which is at the surface plane, so the photon cannot cross it)
 * and are dropped.
 */
MultisetDirection extract_transmission_block(Span<float const> block)
{
    auto result = extract_block(block);
    for (auto const& dir : result)
    {
        CELER_VALIDATE(
            dir.polar >= zero_quantity() && dir.polar <= max_trans_polar,
            << "Davis transmission block has a polar angle "
            << dir.polar.value() << " turns, outside [0, 0.5]");
    }
    result.erase(std::remove_if(result.begin(),
                                result.end(),
                                [](Direction const& dir) {
                                    return !(dir.polar > min_trans_polar);
                                }),
                 result.end());
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Extract the directions of a reflection block, or raise a validation error.
 */
MultisetDirection extract_reflection_block(Span<float const> block)
{
    auto result = extract_block(block);
    CELER_VALIDATE(!result.empty(), << "Davis reflection block is empty");
    for (auto const& dir : result)
    {
        CELER_VALIDATE(
            dir.polar >= zero_quantity() && dir.polar < quarter_turn,
            << "Davis reflection block has a direction below the surface");
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Fill the transmission of bins that can transmit but have no direction.
 *
 * Some files have an empty transmission block paired with a reflectivity just
 * below one. Such a bin takes the directions of the nearest lower bin that
 * has some: the bin lies just below the critical angle, so the bins above it
 * transmit nothing and the nearest lower bin is the closest incidence angle
 * with transmitted directions. This is a known property of four
 * RealSurface 2.2 files (one bin each; the largest transmission is 0.6
 * percent, a reflectivity of 0.994072 in \c PolishedESR ), not a user error,
 * so each filled bin is logged at debug level; a bin with no lower bin to take
 * from is an error.
 */
void fill_transmission(std::vector<MultisetDirection>& trans,
                       std::vector<double> const& reflectivity)
{
    // Highest bin so far with directions (the size if there is none)
    size_type last_valid = trans.size();
    for (size_type i = 0; i < trans.size(); ++i)
    {
        if (reflectivity[i] == 1 || !trans[i].empty())
        {
            if (!trans[i].empty())
            {
                last_valid = i;
            }
            continue;
        }
        CELER_VALIDATE(last_valid != trans.size(),
                       << "Davis incidence bin " << i
                       << " has no transmitted direction but reflectivity "
                       << reflectivity[i] << ", and no lower bin has one");
        CELER_LOG(debug)
            << "Davis incidence bin " << i << " has reflectivity "
            << reflectivity[i]
            << " but no transmitted direction: using those of bin "
            << last_valid;
        trans[i] = trans[last_valid];
        last_valid = i;
    }
}

//---------------------------------------------------------------------------//
/*!
 * Check the input sizes and return the number of blocks per section.
 */
size_type validate_sizes(
    size_type lut_size, size_type num_bins, size_type num_pairs)
{
    CELER_VALIDATE(num_bins > 0, << "empty Davis reflectivity table");
    CELER_VALIDATE(num_pairs > 0, << "invalid Davis block size");
    size_type const block_size = 2 * num_pairs;
    CELER_VALIDATE(lut_size > 0 && lut_size % (2 * block_size) == 0,
                   << "invalid size " << lut_size
                   << " of Davis angular distribution table: expected a "
                      "multiple of "
                   << 2 * block_size);
    return lut_size / (2 * block_size);
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Get the offset from reflectivity entry to angular data block.
 *
 * The offset is a fixed table, not estimated from the data on load, because
 * the reflected directions show it for only five of the nine files (the rough
 * finishes reflect diffusely). See the class documentation for the evidence.
 */
size_type DavisTableBuilder::block_shift(G4OpticalSurfaceFinish finish)
{
    using G4OSF = G4OpticalSurfaceFinish;
    switch (finish)
    {
        case G4OSF::Polished_LUT:
        case G4OSF::PolishedTeflon_LUT:
        case G4OSF::PolishedESR_LUT:
        case G4OSF::PolishedESRGrease_LUT:
        case G4OSF::RoughESR_LUT:
        case G4OSF::RoughESRGrease_LUT:
            return 1;
        case G4OSF::Rough_LUT:
        case G4OSF::RoughTeflon_LUT:
        case G4OSF::Detector_LUT:
            return 0;
        default:
            CELER_VALIDATE(false,
                           << "invalid surface finish "
                           << static_cast<int>(finish) << " for Davis model");
    }
    CELER_ASSERT_UNREACHABLE();
}

//---------------------------------------------------------------------------//
/*!
 * Build the Davis tables, in one-degree incidence bins, from raw data.
 */
auto DavisTableBuilder::operator()(G4OpticalSurfaceFinish finish,
                                   Span<float const> lut,
                                   Span<float const> refl,
                                   size_type num_pairs) const
    -> inp::SurfaceLookupTable
{
    size_type const num_bins = refl.size();
    size_type const block_size = 2 * num_pairs;
    size_type const num_section_blocks
        = validate_sizes(lut.size(), num_bins, num_pairs);
    size_type const shift = DavisTableBuilder::block_shift(finish);
    CELER_VALIDATE(num_section_blocks >= num_bins + shift,
                   << "Davis angular distribution table has "
                   << num_section_blocks << " blocks per section but "
                   << num_bins << " reflectivities need " << num_bins + shift);
    auto get_block = [&](size_type block) {
        return lut.subspan(block * block_size, block_size);
    };

    // One-degree bins from zero to a quarter turn
    using Turn = Turn_t<double>;
    inp::SurfaceLookupTable table;
    table.reflectivity.reserve(num_bins);
    table.incident_polar_grid = {Turn{0}, Turn{0.25}, num_bins + 1};
    table.reflection.resize(num_bins);
    std::vector<MultisetDirection> trans(num_bins);

    for (size_type i = 0; i < num_bins; ++i)
    {
        CELER_VALIDATE(refl[i] >= 0 && refl[i] <= 1,
                       << "Davis reflectivity " << refl[i] << " at index " << i
                       << " is outside [0, 1]");
        table.reflectivity.push_back(double{refl[i]});
        size_type const block = i + shift;
        table.reflection[i] = extract_reflection_block(get_block(block));
        trans[i] = extract_transmission_block(
            get_block(num_section_blocks + block));
    }

    bool const any_trans
        = std::any_of(trans.begin(), trans.end(), [](auto const& bin) {
              return !bin.empty();
          });
    if (any_trans)
    {
        fill_transmission(trans, table.reflectivity);
        table.transmission = std::move(trans);
    }

    CELER_ENSURE(table);
    return table;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
