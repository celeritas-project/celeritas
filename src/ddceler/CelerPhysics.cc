//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file ddceler/CelerPhysics.cc
//---------------------------------------------------------------------------//
#include "CelerPhysics.hh"

#include <utility>
#include <DD4hep/Detector.h>
#include <DD4hep/FieldTypes.h>
#include <DD4hep/Version.h>
#include <DDG4/Factories.h>
#include <DDG4/Geant4ActionPhase.h>
#include <DDG4/Geant4DetectorConstruction.h>
#include <DDG4/Geant4Kernel.h>

#include "corecel/Config.hh"

#include "corecel/Assert.hh"
#include "corecel/io/Logger.hh"
#include "corecel/math/Algorithms.hh"
#include "celeritas/field/FieldDriverOptions.hh"
#include "celeritas/field/LoadCovfieField.hh"
#include "celeritas/inp/Field.hh"
#include "accel/AlongStepFactory.hh"
#include "accel/TrackingManagerIntegration.hh"

using TMI = celeritas::TrackingManagerIntegration;
using Geant4Context = dd4hep::sim::Geant4Context;
using Geant4PhysicsList = dd4hep::sim::Geant4PhysicsList;
using OverlayedField = dd4hep::OverlayedField;
using CartesianField = dd4hep::CartesianField;
using ConstantField = dd4hep::ConstantField;
using Direction = dd4hep::Direction;

namespace celeritas
{
namespace dd
{
namespace
{
//---------------------------------------------------------------------------//
/*!
 * Find the DD4hep action that holds the magnetic field tracking parameters.
 *
 * DDSim 1.38 moved the field setup from the "configure" phase to a detector
 * construction action. DD4hep throws an exception if that phase (before 1.38)
 * or action (1.38 and later) is missing.
 */
dd4hep::sim::Geant4Action* find_field_action(dd4hep::sim::Geant4Kernel& kernel)
{
    static char const field_name[] = "MagFieldTrackingSetup";

    if constexpr (DD4HEP_VERSION_GE(1, 38))
    {
        return kernel.detectorConstruction().get(field_name);
    }
    else
    {
        for (auto const& [action, callback] :
             kernel.getPhase("configure")->members())
        {
            if (action->name() == field_name)
            {
                return action;
            }
        }
        return nullptr;
    }
}

//---------------------------------------------------------------------------//
/*!
 * Load field driver options from the properties of the DD4hep field action.
 *
 * Properties that are not positive are unset in DD4hep, so the Celeritas
 * default is kept.
 *
 * The \c min_chord_step property is the minimum step of the Geant4 chord
 * finder. Celeritas also uses the minimum step as the length below which the
 * propagator ignores the end of a step, so the DDSim default is too large. It
 * is limited to the Celeritas default and to a tenth of the intersection
 * accuracy, which is the propagator's boundary "bump" distance. The
 * \c delta_one_step property is an integration accuracy that has no direct
 * Celeritas equivalent.
 */
FieldDriverOptions load_driver_options(dd4hep::sim::Geant4Action* field_action)
{
    constexpr auto celer_mm = units::millimeter;

    // Replace a default with a DDG4 property (in mm)
    auto load_positive = [&](char const* name, real_type& dst) {
        auto value = field_action->property(name).value<double>();
        if (value > 0)
        {
            dst = value * celer_mm;
        }
    };

    FieldDriverOptions driver_options;
    load_positive("delta_chord", driver_options.delta_chord);
    load_positive("delta_intersection", driver_options.delta_intersection);

    real_type const max_minimum_step = celeritas::min(
        driver_options.minimum_step, driver_options.delta_intersection / 10);
    load_positive("min_chord_step", driver_options.minimum_step);
    if (driver_options.minimum_step > max_minimum_step)
    {
        CELER_LOG(info) << "Reducing field minimum step from "
                        << driver_options.minimum_step / celer_mm << " to "
                        << max_minimum_step / celer_mm << " mm";
        driver_options.minimum_step = max_minimum_step;
    }

    return driver_options;
}

//---------------------------------------------------------------------------//
/*!
 * Create an along-step factory from a covfie field map file.
 */
SetupOptions::AlongStepFactory make_covfie_along_step(
    std::string const& filename,
    std::string const& map_type,
    FieldDriverOptions const& driver_options)
{
    CELER_VALIDATE(CELERITAS_USE_COVFIE,
                   << "FieldMapFile='" << filename
                   << "' was set but Celeritas was built without covfie "
                      "support");

    if (map_type == "cartesian")
    {
        CELER_LOG(info) << "Using Cartesian covfie field map '" << filename
                        << "'";
        auto make_field_input = [filename, driver_options] {
            auto input = load_covfie_cart_field(filename);
            input.driver_options = driver_options;
            return input;
        };
        return CartMapFieldAlongStepFactory(std::move(make_field_input));
    }
    else if (map_type == "rz")
    {
        CELER_LOG(info) << "Using RZ covfie field map '" << filename << "'";
        auto make_field_input = [filename, driver_options] {
            auto input = load_covfie_rz_field(filename);
            input.driver_options = driver_options;
            return input;
        };
        return RZMapFieldAlongStepFactory(std::move(make_field_input));
    }

    CELER_VALIDATE(false,
                   << "invalid FieldMapType='" << map_type
                   << "' (expected 'cartesian' or 'rz')");
    CELER_ASSERT_UNREACHABLE();
}

//---------------------------------------------------------------------------//
/*!
 * Create a uniform-field along-step factory from the DD4hep detector
 * description.
 */
SetupOptions::AlongStepFactory make_uniform_along_step(
    dd4hep::Detector& detector, FieldDriverOptions const& driver_options)
{
    // Get the field from DD4hep detector description and validate its type
    auto&& field = detector.field();
    auto* overlaid_obj = field.data<OverlayedField::Object>();

    // Validate field configuration: no electric components
    CELER_VALIDATE(overlaid_obj->electric_components.empty(),
                   << "Celeritas does not support electric field "
                      "components. Found "
                   << overlaid_obj->electric_components.size()
                   << " electric component(s).");

    CELER_VALIDATE(!overlaid_obj->magnetic_components.empty(),
                   << "No magnetic field components found in DD4hep field "
                      "description.");

    // Check that all magnetic components are ConstantField and sum them
    Direction field_direction(0, 0, 0);
    for (auto const& mag_component : overlaid_obj->magnetic_components)
    {
        auto* cartesian_obj = mag_component.data<CartesianField::Object>();
        auto* const_field = dynamic_cast<ConstantField const*>(cartesian_obj);

        CELER_VALIDATE(const_field,
                       << "Celeritas uniform field mode only supports "
                          "ConstantField magnetic fields. Found "
                          "non-constant field component in DD4hep "
                          "description. Set FieldMapFile to use a covfie "
                          "field map instead.");
        field_direction += const_field->direction;
    }

    // Print field strength
    // Note: field_direction is already in DD4hep internal units (parsed
    // from XML). DD4hep supports tesla, gauss, kilogauss, etc. in XML and
    // converts to internal units.
    constexpr double dd4hep_tesla = dd4hep::tesla;
    CELER_LOG(debug) << "Field strength: ("
                     << field_direction.X() / dd4hep_tesla << ", "
                     << field_direction.Y() / dd4hep_tesla << ", "
                     << field_direction.Z() / dd4hep_tesla << ") T";

    // Use a uniform magnetic field based on DD4hep ConstantField
    auto make_field_input = [field_direction, driver_options] {
        inp::UniformField input;

        // Convert from DD4hep (tesla) to Celeritas field units
        input.strength = {field_direction.X() / dd4hep_tesla,
                          field_direction.Y() / dd4hep_tesla,
                          field_direction.Z() / dd4hep_tesla};
        input.driver_options = driver_options;
        return input;
    };
    return UniformAlongStepFactory(make_field_input);
}

}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Standard constructor
 */
CelerPhysics::CelerPhysics(Geant4Context* ctxt, std::string const& name)
    : Geant4PhysicsList(ctxt, name)
{
    declareProperty("MaxNumTracks", max_num_tracks_);
    declareProperty("InitCapacity", init_capacity_);
    declareProperty("IgnoreProcesses", ignore_processes_);
    declareProperty("FieldMapFile", field_map_file_);
    declareProperty("FieldMapType", field_map_type_);
}

//---------------------------------------------------------------------------//
SetupOptions CelerPhysics::make_options()
{
    SetupOptions opts;

    // Validate configuration parameters
    CELER_VALIDATE(max_num_tracks_ > 0,
                   << "invalid MaxNumTracks=" << max_num_tracks_
                   << "(should be positive)");
    CELER_VALIDATE(init_capacity_ > 0,
                   << "invalid InitCapacity=" << init_capacity_
                   << " (should be positive)");

    opts.max_num_tracks = max_num_tracks_;
    opts.initializer_capacity = init_capacity_;

    // Set ignored processes from configuration
    for (auto const& proc : ignore_processes_)
    {
        opts.ignore_processes.push_back(proc);
    }

    // Get field tracking parameters from DD4hep FieldSetup action
    // These parameters are set in the steering file (runner.field.*)
    FieldDriverOptions driver_options;
    if (auto* field_action = find_field_action(this->context()->kernel()))
    {
        driver_options = load_driver_options(field_action);
        CELER_LOG(debug)
            << "Loaded field driver options from DD4hep FieldSetup action";
    }
    else
    {
        CELER_LOG(warning) << "MagFieldTrackingSetup action not found, using "
                              "default field parameters";
    }

    // Print field driver options
    constexpr auto celer_mm = units::millimeter;
    CELER_LOG(debug)
        << "Field driver options: min_step="
        << driver_options.minimum_step / celer_mm
        << " mm, delta_chord=" << driver_options.delta_chord / celer_mm
        << " mm, delta_intersection="
        << driver_options.delta_intersection / celer_mm << " mm";

    if (!field_map_file_.empty())
    {
        opts.make_along_step = make_covfie_along_step(
            field_map_file_, field_map_type_, driver_options);
    }
    else
    {
        CELER_LOG(info)
            << "No FieldMapFile given: loading from DD4hep field overlays";
        opts.make_along_step = make_uniform_along_step(
            context()->detectorDescription(), driver_options);
    }
    opts.sd.ignore_zero_deposition = false;

    // Save diagnostic file to a unique name
    opts.output_file = "ddceler.out.json";
    opts.geometry_output_file = "ddceler.out.gdml";
    return opts;
}

//---------------------------------------------------------------------------//

void CelerPhysics::constructPhysics(G4VModularPhysicsList* physics)
{
    // Register Celeritas tracking manager
    auto& tmi = TMI::Instance();
    physics->RegisterPhysics(new TrackingManagerConstructor(&tmi));

    // Configure Celeritas options
    tmi.SetOptions(this->make_options());
}

//---------------------------------------------------------------------------//
}  // namespace dd
}  // namespace celeritas

DECLARE_GEANT4ACTION_NS(celeritas::dd, CelerPhysics)
