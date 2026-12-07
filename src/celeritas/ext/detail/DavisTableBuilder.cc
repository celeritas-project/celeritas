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
#include <vector>

#include "corecel/Assert.hh"

namespace celeritas
{
namespace detail
{
namespace
{
//---------------------------------------------------------------------------//
//! Transmitted directions must point into the far medium by more than this
constexpr double max_trans_cos = -1e-6;

//---------------------------------------------------------------------------//
/*!
 * Data block that repeats its predecessor in the RealSurface 2.2 files.
 *
 * In all nine files, block 88 of each section is byte-identical to block 87
 * and block 90 to block 89. In the files with a block shift of one, blocks 87
 * and 88 hold 86.13 deg and blocks 89 and 90 hold 87.13 deg, so reflectivity
 * entry 87 (87.13 deg) takes block 89, and entries 88 and 89 (no data above
 * 87.13 deg) take blocks 89 and 90.
 */
constexpr size_type davis_repeated_block = 88;

//---------------------------------------------------------------------------//
//! Section of a Davis table
enum class Section
{
    reflection,
    transmission
};

//---------------------------------------------------------------------------//
/*!
 * Convert a float to the double nearest its shortest decimal representation.
 *
 * This avoids values such as 0.123456999999999 from a naive float-to-double
 * cast: the result converts back to exactly the original float.
 */
double to_nearest_decimal(float value)
{
    if (!std::isfinite(value) || value == 0)
    {
        return static_cast<double>(value);
    }

    // Fast path: round to an increasing number of significant digits with
    // exact integer arithmetic in double precision. Powers of ten up to
    // 1e22 are exact, so the quotient is the double nearest to the decimal.
    static double const pow10[] = {
        1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
        1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    double const exact = static_cast<double>(value);
    int const exponent
        = static_cast<int>(std::floor(std::log10(std::fabs(exact))));
    for (int digits = 1; digits <= 9; ++digits)
    {
        int const shift = digits - 1 - exponent;
        if (shift < 0 || shift > 22)
        {
            break;
        }
        double const result = std::nearbyint(exact * pow10[shift])
                              / pow10[shift];
        if (static_cast<float>(result) == value)
        {
            return result;
        }
    }

    // General path for magnitudes outside the exact powers of ten
    char buf[32];
    for (int digits = 1; digits <= 9; ++digits)
    {
        std::snprintf(
            buf, sizeof(buf), "%.*g", digits, static_cast<double>(value));
        if (std::strtof(buf, nullptr) == value)
        {
            break;
        }
    }
    double const result = std::strtod(buf, nullptr);
    CELER_ENSURE(static_cast<float>(result) == value);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Extract the valid pairs from a block, dropping (0, 0) padding.
 *
 * For transmission blocks, also drop any pair that does not point below the
 * surface: such pairs are placeholders (e.g. elevation pi/2).
 */
inp::SurfaceLookupTable::AngleBin extract_block(Span<float const> block,
                                                Section section)
{
    CELER_EXPECT(block.size() % 2 == 0);
    inp::SurfaceLookupTable::AngleBin result;
    result.reserve(block.size() / 2);
    for (size_type i = 0; i < block.size(); i += 2)
    {
        float const azimuth = block[i];
        float const elevation = block[i + 1];
        if (azimuth == 0 && elevation == 0)
        {
            continue;
        }
        if (section == Section::transmission
            && !(std::cos(elevation) < max_trans_cos))
        {
            continue;
        }
        result.push_back(
            {to_nearest_decimal(azimuth), to_nearest_decimal(elevation)});
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Check a reflection block and return it, or raise a validation error.
 */
inp::SurfaceLookupTable::AngleBin reflection_block(
    Span<float const> block_data, size_type block)
{
    auto bin = extract_block(block_data, Section::reflection);
    CELER_VALIDATE(!bin.empty(),
                   << "Davis reflection block " << block << " is empty");
    for (auto const& angles : bin)
    {
        CELER_VALIDATE(std::cos(angles[1]) > 0,
                       << "Davis reflection block " << block
                       << " has a direction below the surface");
    }
    return bin;
}

//---------------------------------------------------------------------------//
/*!
 * Fill empty transmission bins with the nearest lower angle.
 *
 * Return false (leaving the input unchanged) if no bin has data, i.e. the
 * finish does not transmit.
 */
bool fill_transmission(std::vector<inp::SurfaceLookupTable::AngleBin>& trans)
{
    bool const any_trans
        = std::any_of(trans.begin(), trans.end(), [](auto const& bin) {
              return !bin.empty();
          });
    if (!any_trans)
    {
        return false;
    }
    for (size_type i = 0; i < trans.size(); ++i)
    {
        if (trans[i].empty())
        {
            CELER_VALIDATE(i > 0 && !trans[i - 1].empty(),
                           << "Davis transmission data are missing at "
                              "low incidence angle "
                           << i << " deg");
            trans[i] = trans[i - 1];
        }
    }
    return true;
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Get the offset from reflectivity entry to angular data block.
 *
 * Reflectivity entry \em i belongs with data block \em i + shift of each
 * section. The offset is a per-finish property of the RealSurface 2.2 data:
 * the conversion of Geant4's tables assumes the layout of those data files.
 */
int DavisTableBuilder::block_shift(G4OpticalSurfaceFinish finish)
{
    using G4OSF = G4OpticalSurfaceFinish;
    switch (finish)
    {
        case G4OSF::PolishedTeflon_LUT:
        case G4OSF::Polished_LUT:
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
 * Construct with the data file layout.
 */
DavisTableBuilder::DavisTableBuilder(size_type num_angles,
                                     size_type num_section_blocks,
                                     size_type pairs_per_block)
    : num_angles_{num_angles}
    , num_section_blocks_{num_section_blocks}
    , pairs_per_block_{pairs_per_block}
{
    CELER_VALIDATE(num_angles_ > 0, << "invalid number of Davis angles");
    CELER_VALIDATE(num_section_blocks_ > num_angles_,
                   << "invalid number of Davis data blocks");
    CELER_VALIDATE(pairs_per_block_ > 0, << "invalid Davis block size");
}

//---------------------------------------------------------------------------//
/*!
 * Build the per-degree Davis tables from raw RealSurface data.
 */
inp::SurfaceLookupTable DavisTableBuilder::operator()(
    G4OpticalSurfaceFinish finish,
    Span<float const> lut,
    Span<float const> refl) const
{
    CELER_VALIDATE(lut.size() == this->lut_size(),
                   << "invalid size " << lut.size()
                   << " of Davis angular distribution table: expected "
                   << this->lut_size());
    CELER_VALIDATE(refl.size() >= num_angles_,
                   << "invalid size " << refl.size()
                   << " of Davis reflectivity table: expected at least "
                   << num_angles_);

    int const shift = DavisTableBuilder::block_shift(finish);
    size_type const block_size = 2 * pairs_per_block_;
    auto get_block = [&](size_type block) {
        return lut.subspan(block * block_size, block_size);
    };

    inp::SurfaceLookupTable result;
    // Uniform bins from zero to a quarter turn
    result.incident_polar_grid.bounds[Bound::lo] = inp::AngleGrid::Turn{0};
    result.incident_polar_grid.bounds[Bound::hi] = inp::AngleGrid::Turn{0.25};
    result.incident_polar_grid.size = num_angles_ + 1;
    result.reflectivity.reserve(num_angles_);
    result.reflection.reserve(num_angles_);
    std::vector<inp::SurfaceLookupTable::AngleBin> trans;
    trans.reserve(num_angles_);

    for (size_type i = 0; i < num_angles_; ++i)
    {
        CELER_VALIDATE(refl[i] >= 0 && refl[i] <= 1,
                       << "Davis reflectivity " << refl[i] << " at index " << i
                       << " is outside [0, 1]");
        result.reflectivity.push_back(to_nearest_decimal(refl[i]));

        // Skip the block that repeats its predecessor
        size_type block = i + shift;
        if (shift == 1 && block == davis_repeated_block)
        {
            ++block;
        }
        CELER_ASSERT(block < num_section_blocks_);

        result.reflection.push_back(reflection_block(get_block(block), block));
        trans.push_back(extract_block(get_block(num_section_blocks_ + block),
                                      Section::transmission));
    }

    if (fill_transmission(trans))
    {
        result.transmission = std::move(trans);
    }

    CELER_ENSURE(result);
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
