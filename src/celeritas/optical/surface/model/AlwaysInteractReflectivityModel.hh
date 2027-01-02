//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/AlwaysInteractReflectivityModel.hh
//---------------------------------------------------------------------------//
#pragma once

#include "celeritas/inp/OpticalPhysics.hh"
#include "celeritas/optical/surface/SurfaceModel.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Send every photon to the surface interaction model.
 *
 * This is for surfaces whose interaction model alone decides what happens to a
 * photon, such as a look-up table.
 */
class AlwaysInteractReflectivityModel : public SurfaceModel
{
  public:
    //!@{
    //! \name Type aliases
    using InputT = inp::AlwaysInteract;
    //!@}

  public:
    //! Construct the model from an ID and layer map
    AlwaysInteractReflectivityModel(SurfaceModelId,
                                    std::map<PhysSurfaceId, InputT> const&);

    //! Get the list of physical surfaces this model applies to
    VecSurfaceLayer const& get_surfaces() const final { return surfaces_; }

    // Execute the model with host data
    void step(CoreParams const&, CoreStateHost&) const final;

    // Execute the model with device data
    void step(CoreParams const&, CoreStateDevice&) const final;

  private:
    VecSurfaceLayer surfaces_;
};

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
