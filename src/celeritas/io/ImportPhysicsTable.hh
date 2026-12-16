//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/io/ImportPhysicsTable.hh
//---------------------------------------------------------------------------//
#pragma once

#include <vector>

#include "corecel/inp/Grid.hh"

#include "ImportUnits.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Imported physics table. Each table stores physics vectors for all materials.
 *
 * Each grid is uniform in log energy: its \c x bounds are the logarithm of the
 * energy in units of \c x_units, which is always MeV.
 */
struct ImportPhysicsTable
{
    ImportUnits x_units{ImportUnits::unitless};
    ImportUnits y_units{ImportUnits::unitless};
    std::vector<inp::UniformGrid> grids;

    explicit operator bool() const { return !grids.empty(); }
};

//---------------------------------------------------------------------------//
}  // namespace celeritas
