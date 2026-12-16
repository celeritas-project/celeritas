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
 * Each surface refers to a table of reflectivities and outgoing directions by
 * incidence angle. Surfaces may share a table, and only the tables used by a
 * surface are copied to the model data. The photon is reflected,
 * transmitted, absorbed, or detected by sampling the table (see \c
 * LookupTableInteractor).
 *
 * The constructor validates the user-provided tables: each referenced table
 * must have a uniform incidence-angle grid of at least one bin
 * covering 0 to \f$ \pi/2 \f$ (the first bound not above zero), reflectivities
 * in [0, 1], and as many reflection bins (and transmission bins, if any) as
 * reflectivities. A bin may have no directions. All directions must be finite,
 * with a polar cosine in (0, 1] for reflection and in [-1, 0) for
 * transmission, and a positive finite weight. A bin whose weights are not all
 * equal gets a cumulative distribution for sampling.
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
