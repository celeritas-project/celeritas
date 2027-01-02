//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/LookupTableInteractionModel.hh
//---------------------------------------------------------------------------//
#pragma once

#include <map>
#include <vector>

#include "corecel/data/ParamsDataStore.hh"
#include "celeritas/inp/OpticalPhysics.hh"
#include "celeritas/optical/surface/SurfaceModel.hh"

#include "LookupTableInteractionData.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Look-up-table interaction model for optical surface physics.
 *
 * Each surface refers to a table (\c inp::SurfaceLookupTable) with the
 * reflectivity and the exiting directions of each incident angular bin.
 * Surfaces may share a table, and only the tables used by a surface are
 * copied to the model data. The model chooses between reflection and
 * transmission with the reflectivity of the table and samples the direction
 * (see \c LookupTableInteractor). See \c inp::LookupTableInteraction for the
 * reflectivity and roughness that such a surface needs.
 *
 * The constructor validates the user-provided input: each surface must refer
 * to an existing table, and each referenced table must be complete (see
 * \c inp::SurfaceLookupTable), with incident angular bins from 0 to
 * \f$ \pi/2 \f$ and values in range. A transmission bin may be empty only
 * where the reflectivity is one.
 */
class LookupTableInteractionModel : public SurfaceModel
{
  public:
    //!@{
    //! \name Type aliases
    using InputT = inp::LookupTableInteraction;
    using VecTable = std::vector<inp::SurfaceLookupTable>;
    //!@}

  public:
    // Construct the model from an ID, layer map, and tables
    LookupTableInteractionModel(SurfaceModelId,
                                std::map<PhysSurfaceId, InputT> const&,
                                VecTable const&);

    //! Get the list of physical surfaces this model applies to
    VecSurfaceLayer const& get_surfaces() const final { return surfaces_; }

    // Execute the model with host data
    void step(CoreParams const&, CoreStateHost&) const final;

    // Execute the model with device data
    void step(CoreParams const&, CoreStateDevice&) const final;

    //! Access the host data
    HostCRef<LookupTableInteractionData> const& host_ref() const
    {
        return data_.host_ref();
    }

  private:
    VecSurfaceLayer surfaces_;
    ParamsDataStore<LookupTableInteractionData> data_;
};

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
