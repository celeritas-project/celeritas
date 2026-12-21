//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantModelImporter.hh
//---------------------------------------------------------------------------//
#pragma once

#include <vector>

#include "celeritas/Types.hh"
#include "celeritas/io/ImportMaterial.hh"
#include "celeritas/io/ImportModel.hh"
#include "celeritas/phys/PDGNumber.hh"

class G4VEmModel;
class G4Material;
class G4ParticleDefinition;

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Convert models for a single process.
 *
 * - Model energy limits are set based on model, particle, and cutoff values
 * - If the model class requires elemental cross sections, a reduced-resolution
 *   energy grid (see \c GeantPhysicsOptions::micro_xs_bin_coarseness or the
 *   original magic constant in \c G4EmUtility::InitialiseElementSelectors )
 *   is calculated and cross sections are evaluated for those grid points.
 */
class GeantModelImporter
{
  public:
    //!@{
    //! \name Type aliases
    using VecMaterial = std::vector<ImportPhysMaterial>;
    //!@}

  public:
    // Construct with materials, primary, and secondary
    GeantModelImporter(
        VecMaterial const& materials, PDGNumber particle, PDGNumber secondary);

    ImportModel operator()(G4VEmModel const& model) const;

  private:
    //// DATA ////
    VecMaterial const& materials_;
    PDGNumber particle_{};
    PDGNumber secondary_{};
    G4ParticleDefinition const* g4particle_{nullptr};
    double micro_bins_per_decade_{};

    //// FUNCTIONS ////
    double get_cutoff(size_type mat_idx) const;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
