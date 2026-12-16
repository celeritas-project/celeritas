//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantSurfacePhysicsLoader.hh
//---------------------------------------------------------------------------//
#pragma once

#include <map>
#include <G4OpticalSurface.hh>

#include "celeritas/inp/OpticalPhysics.hh"
#include "celeritas/io/ImportOpticalMaterial.hh"

namespace celeritas
{
namespace detail
{
class GeantSurfacePhysicsHelper;
//---------------------------------------------------------------------------//
/*!
 * Populate \c inp::OpticalSurfacePhysics data from Geant4 by looping over
 * \c SurfaceIds .
 */
class GeantSurfacePhysicsLoader
{
  public:
    //! Construct with \c SurfacePhysics input
    GeantSurfacePhysicsLoader(inp::OpticalSurfacePhysics& surface_phys,
                              std::vector<ImportOpticalMaterial>& materials);

    //! Populate surface physics data
    void operator()(SurfaceId sid);

  private:
    //// DATA ////
    inp::OpticalSurfacePhysics& models_;  // Populated by operator()
    std::vector<ImportOpticalMaterial>& materials_;  // Populated by operator()

    // Physics surface ID that the next inserted data is assigned to. Each
    // geometric surface uses one ID, plus one more for each back-painted gap
    // material; operator() leaves it at the next unused ID even on failure.
    PhysSurfaceId current_surface_{0};

    // Look-up table built for each LBNL finish
    std::map<G4OpticalSurfaceFinish, optical::LookupTableId> lut_tables_;

    //! Table and reflectivity built for a Davis finish
    struct DavisFinish
    {
        optical::LookupTableId table;
        inp::DavisGridReflection reflectivity;
    };

    // Davis data built for each finish
    std::map<G4OpticalSurfaceFinish, DavisFinish> davis_finishes_;

    //// HELPER FUNCTIONS ////

    // Insert a value for the current surface into a model map in place
    template<class T>
    void emplace(std::map<PhysSurfaceId, T>& m, T&& value);

    // Check that unimplemented properties are not present
    void check_unimplemented_properties(
        GeantSurfacePhysicsHelper const& helper) const;

    // Insert GLISUR model surface
    void insert_glisur(GeantSurfacePhysicsHelper const& helper);

    // Insert Unified model surface
    void insert_unified(GeantSurfacePhysicsHelper const& helper);

    // Insert Davis look-up-table model surface
    void insert_davis(GeantSurfacePhysicsHelper const& helper);

    // Insert LBNL look-up-table model surface
    void insert_lbnl(GeantSurfacePhysicsHelper const& helper);

    // Get the table of the surface's finish, reading it on first use
    optical::LookupTableId find_table(
        G4OpticalSurface const& surf,
        inp::SurfaceLookupTable (*load)(G4OpticalSurface const&));

    // Insert grid or analytic reflectivity into models_
    void insert_reflectivity(GeantSurfacePhysicsHelper const& helper);

    // Insert reflection form for di/di or di/met
    void insert_interaction(GeantSurfacePhysicsHelper const& helper,
                            inp::ReflectionForm&& rf);

    // Insert gap material and surface for back-painted surfaces
    void insert_gap_material(GeantSurfacePhysicsHelper const& helper);

    // Insert painted surface (reflection only)
    void insert_painted_surface(optical::ReflectionMode mode);
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
