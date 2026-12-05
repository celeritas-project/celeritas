//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/DavisTableBuilder.cc
//---------------------------------------------------------------------------//
#include "DavisTableBuilder.hh"

#include <algorithm>
#include <cmath>
#include <vector>

#include "corecel/Assert.hh"

namespace celeritas
{
namespace optical
{
namespace
{
//---------------------------------------------------------------------------//
//! Number of whole-degree incidence angles in the tables
constexpr size_type num_angles = 90;
//! Number of data blocks in each of the reflection and transmission sections
constexpr size_type num_section_blocks = 91;
//! Transmitted directions must point into the far medium by more than this
constexpr double max_trans_cos = -1e-6;

//---------------------------------------------------------------------------//
/*!
 * Extract the valid pairs from a block, dropping (0, 0) padding.
 *
 * For transmission blocks, also drop any pair that does not point below the
 * surface: such pairs are placeholders (e.g. elevation pi/2).
 */
inp::DavisLookupTable::AngleBin extract_block(Span<float const> block,
                                              bool is_transmission)
{
    CELER_EXPECT(block.size() % 2 == 0);
    inp::DavisLookupTable::AngleBin result;
    result.reserve(block.size() / 2);
    for (size_type i = 0; i < block.size(); i += 2)
    {
        float const azimuth = block[i];
        float const elevation = block[i + 1];
        if (azimuth == 0 && elevation == 0)
        {
            continue;
        }
        if (is_transmission && !(std::cos(elevation) < max_trans_cos))
        {
            continue;
        }
        result.push_back({azimuth, elevation});
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Check a reflection block and return it, or raise a validation error.
 */
inp::DavisLookupTable::AngleBin reflection_block(Span<float const> block_data,
                                                 size_type block)
{
    auto bin = extract_block(block_data, false);
    CELER_VALIDATE(!bin.empty(),
                   << "DAVIS reflection block " << block << " is empty");
    for (auto const& angles : bin)
    {
        CELER_VALIDATE(std::cos(angles[1]) > 0,
                       << "DAVIS reflection block " << block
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
bool fill_transmission(std::vector<inp::DavisLookupTable::AngleBin>& trans)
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
                           << "DAVIS transmission data are missing at "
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
 * section. The offset is a per-finish property of the RealSurface 2.2 data.
 */
int davis_block_shift(DavisFinish finish)
{
    switch (finish)
    {
        case DavisFinish::polished:
        case DavisFinish::polished_teflon:
        case DavisFinish::polished_esr:
        case DavisFinish::polished_esr_grease:
        case DavisFinish::rough_esr:
        case DavisFinish::rough_esr_grease:
            return 1;
        case DavisFinish::rough:
        case DavisFinish::rough_teflon:
        case DavisFinish::detector:
            return 0;
        case DavisFinish::size_:
            break;
    }
    CELER_ASSERT_UNREACHABLE();
}

//---------------------------------------------------------------------------//
/*!
 * Build the per-degree DAVIS tables from raw RealSurface data.
 *
 * The \c lut input has 182 blocks of \c pairs_per_block (azimuth, elevation)
 * pairs in radians: blocks 0..90 are reflection and 91..181 transmission. The
 * \c refl input has at least 90 reflectivities. Padding and placeholder
 * pairs are removed; empty transmission blocks take the data of the nearest
 * lower angle, and a finish with no transmission data at all gets an empty
 * \c transmission table.
 */
inp::DavisLookupTable build_davis_table(DavisFinish finish,
                                        Span<float const> lut,
                                        Span<float const> refl,
                                        size_type pairs_per_block)
{
    CELER_VALIDATE(pairs_per_block > 0, << "invalid DAVIS block size");
    CELER_VALIDATE(lut.size() == 2 * pairs_per_block * 2 * num_section_blocks,
                   << "invalid size " << lut.size()
                   << " of DAVIS angular distribution table: expected "
                   << 2 * pairs_per_block * 2 * num_section_blocks);
    CELER_VALIDATE(refl.size() >= num_angles,
                   << "invalid size " << refl.size()
                   << " of DAVIS reflectivity table: expected at least "
                   << num_angles);

    int const shift = davis_block_shift(finish);
    size_type const block_size = 2 * pairs_per_block;
    auto get_block = [&](size_type block) {
        return lut.subspan(block * block_size, block_size);
    };

    inp::DavisLookupTable result;
    result.reflectivity.reserve(num_angles);
    result.reflection.reserve(num_angles);
    std::vector<inp::DavisLookupTable::AngleBin> trans;
    trans.reserve(num_angles);

    for (size_type i = 0; i < num_angles; ++i)
    {
        double const r = refl[i];
        CELER_VALIDATE(r >= 0 && r <= 1,
                       << "DAVIS reflectivity " << r << " at index " << i
                       << " is outside [0, 1]");
        result.reflectivity.push_back(r);

        // The last block of the polished-like data duplicates its neighbor
        size_type block = i + shift;
        if (shift == 1 && i == 87)
        {
            block = 89;
        }
        CELER_ASSERT(block < num_section_blocks);

        result.reflection.push_back(reflection_block(get_block(block), block));
        trans.push_back(
            extract_block(get_block(num_section_blocks + block), true));
    }

    if (fill_transmission(trans))
    {
        result.transmission = std::move(trans);
    }

    CELER_ENSURE(result);
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
