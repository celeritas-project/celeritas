//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/DavisGridReflectivityModel.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/data/ParamsDataStore.hh"
#include "celeritas/inp/OpticalPhysics.hh"
#include "celeritas/optical/surface/SurfaceModel.hh"

#include "DavisGridReflectivityData.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Reflectivity of a Davis surface as a function of incidence angle.
 *
 * The reflectivity is a probability \f$ R_i \f$ that is constant in each
 * uniform incidence angle bin \f$ [\theta_i, \theta_{i+1}) \f$ and does not
 * depend on the photon energy, as in Geant4's Davis model
 * (\c G4OpBoundaryProcess::DielectricLUTDAVIS ). A photon is reflected with
 * probability \f$ R_i \f$ ; the model then sets the reflectivity action to
 * \c interact. Otherwise the action is \c refract. This step only selects
 * the action; a later interaction model uses the choice (reflect after
 * \c interact, transmit after \c refract). Unlike \c transmit, which
 * crosses the surface unchanged, \c refract continues to the interaction
 * model. No photon is absorbed by this step.
 *
 * Surfaces with the same reflectivity values share storage.
 */
class DavisGridReflectivityModel : public SurfaceModel
{
  public:
    //!@{
    //! \name Type aliases
    using InputT = inp::DavisGridReflection;
    //!@}

  public:
    // Construct the model from an ID and layer map
    DavisGridReflectivityModel(SurfaceModelId,
                               std::map<PhysSurfaceId, InputT> const&);

    //! Get the list of physical surfaces this model applies to
    VecSurfaceLayer const& get_surfaces() const final { return surfaces_; }

    // Execute the model with host data
    void step(CoreParams const&, CoreStateHost&) const final;

    // Execute the model with device data
    void step(CoreParams const&, CoreStateDevice&) const final;

  private:
    VecSurfaceLayer surfaces_;
    ParamsDataStore<DavisGridReflectivityData> data_;
};

//---------------------------------------------------------------------------//
// Validate inputs and build the data of the model (exported because tests read
// the built data; the model has no public accessor)
HostVal<DavisGridReflectivityData> build_davis_grid_reflectivity_data(
    std::map<PhysSurfaceId, inp::DavisGridReflection> const&);

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
