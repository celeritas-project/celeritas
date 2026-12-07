//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/DavisTableBuilder.hh
//---------------------------------------------------------------------------//
#pragma once

#include <G4OpticalSurface.hh>

#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"
#include "celeritas/inp/OpticalPhysics.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Build the per-degree Davis tables from raw RealSurface data.
 *
 * The constructor arguments describe the layout of the data files, and the
 * defaults are the values hardcoded into Geant4. The \c lut input to
 * \c operator() has two sections (reflection and transmission) of
 * \c num_section_blocks blocks of \c pairs_per_block (azimuth, elevation)
 * pairs in radians: with the default layout, blocks 0..90 are reflection and
 * 91..181 transmission. The \c refl input has at least \c num_angles
 * reflectivities. Padding and placeholder pairs are removed; empty
 * transmission blocks take the data of the nearest lower angle, and a finish
 * with no transmission data at all gets an empty \c transmission table. The
 * result has \c num_angles uniform bins from zero to a quarter turn. The
 * single-precision file values are stored as the double nearest to their
 * shortest round-trip decimal representation.
 *
 * In all nine RealSurface 2.2 files, block 88 of each section is
 * byte-identical to block 87 and block 90 to block 89. For a block shift of
 * one, reflectivity entry 87 (87.13 deg) takes block 89, and entries 88 and
 * 89 (no data above 87.13 deg) take blocks 89 and 90.
 */
class DavisTableBuilder
{
  public:
    //!@{
    //! \name Geant4 data file layout
    static constexpr size_type default_num_angles = 90;
    static constexpr size_type default_num_section_blocks = 91;
    static constexpr size_type default_pairs_per_block = 20000;
    //!@}

  public:
    // Offset between reflectivity entry and angular data block for a finish
    static int block_shift(G4OpticalSurfaceFinish finish);

    // Construct with the data layout
    explicit DavisTableBuilder(
        size_type num_angles = default_num_angles,
        size_type num_section_blocks = default_num_section_blocks,
        size_type pairs_per_block = default_pairs_per_block);

    //! Number of whole-degree incidence angles (bins) in the tables
    size_type num_angles() const { return num_angles_; }

    //! Number of floats in the angular distribution table
    size_type lut_size() const
    {
        // Two sections of two floats per pair
        return 2 * num_section_blocks_ * 2 * pairs_per_block_;
    }

    // Build the table
    inp::SurfaceLookupTable operator()(G4OpticalSurfaceFinish finish,
                                       Span<float const> lut,
                                       Span<float const> refl) const;

  private:
    size_type num_angles_;
    size_type num_section_blocks_;
    size_type pairs_per_block_;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
