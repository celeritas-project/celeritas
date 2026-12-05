//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/DavisTableBuilder.hh
//! \sa celeritas/ext/detail/DavisTableBuilder.test.cc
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
//! Number of whole-degree incidence angles (bins) in the tables
constexpr size_type davis_num_angles = 90;
//! Number of data blocks in each of the reflection and transmission sections
constexpr size_type davis_num_section_blocks = 91;
//! Number of (azimuth, elevation) pairs in each data block
constexpr size_type davis_pairs_per_block = 20000;

//! Size of the angular distribution table: two sections of two floats/pair
constexpr size_type
davis_lut_size(size_type pairs_per_block = davis_pairs_per_block)
{
    return 2 * davis_num_section_blocks * 2 * pairs_per_block;
}

// Offset between reflectivity entry and angular data block for a finish
int davis_block_shift(G4OpticalSurfaceFinish finish);

// Build the per-degree DAVIS tables from raw RealSurface data
inp::SurfaceLookupTable build_davis_table(G4OpticalSurfaceFinish finish,
                                          Span<float const> lut,
                                          Span<float const> refl,
                                          size_type pairs_per_block
                                          = davis_pairs_per_block);

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
