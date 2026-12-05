//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/DavisTableBuilder.hh
//! \sa celeritas/optical/DavisTableBuilder.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"
#include "celeritas/inp/OpticalPhysics.hh"
#include "celeritas/optical/Types.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
// Offset between reflectivity entry and angular data block for a finish
int davis_block_shift(DavisFinish finish);

// Build the per-degree DAVIS tables from raw RealSurface data
inp::DavisLookupTable build_davis_table(DavisFinish finish,
                                        Span<float const> lut,
                                        Span<float const> refl,
                                        size_type pairs_per_block = 20000);

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
