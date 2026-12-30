//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/setup/StandaloneInput.hh
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <vector>

#include "celeritas/ext/ScopedGeantRun.hh"
#include "celeritas/phys/Primary.hh"

#include "Problem.hh"

namespace celeritas
{
class CoreParams;
class GeantGeoParams;

namespace inp
{
struct OpticalStandaloneInput;
struct StandaloneInput;
}  // namespace inp
namespace setup
{
//---------------------------------------------------------------------------//
/*!
 * Result from loaded standalone input to be used in front-end apps.
 *
 * The members are ordered by dependency so that they are destroyed in the
 * reverse order: events, problem data, retained Geant4 geometry, then the run
 * manager that owns the geometry's referenced Geant4 state.
 */
struct StandaloneLoaded
{
    using VecPrimary = std::vector<Primary>;
    using VecEvent = std::vector<VecPrimary>;

    //! Run manager used to construct the problem, destroyed after problem data
    ScopedGeantRun geant_run;
    //! Loaded Geant4 geometry
    std::shared_ptr<GeantGeoParams> geant_geo;
    //! Problem setup
    ProblemLoaded problem;
    //! Events to be run
    VecEvent events;
};

//---------------------------------------------------------------------------//
/*!
 * Result from loaded optical-only standalone input for front-end apps.
 *
 * Reverse destruction of the dependent problem, retained Geant4 geometry, and
 * owning run manager preserves all referenced Geant4 state until the problem
 * is completely destroyed.
 */
struct OpticalStandaloneLoaded
{
    //! Run manager used to construct the problem, destroyed after problem data
    ScopedGeantRun geant_run;
    //! Loaded Geant4 geometry
    std::shared_ptr<GeantGeoParams> geant_geo;
    //! Problem setup
    OpticalProblemLoaded problem;
};

//---------------------------------------------------------------------------//
// Completely set up a Celeritas problem from a standalone input
StandaloneLoaded standalone_input(inp::StandaloneInput& si);

// Completely set up a Celeritas optical-only problem from a standalone input
OpticalStandaloneLoaded standalone_input(inp::OpticalStandaloneInput& si);

//---------------------------------------------------------------------------//
}  // namespace setup
}  // namespace celeritas
