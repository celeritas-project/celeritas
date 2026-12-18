//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/SurfacePhysicsParams.cc
//---------------------------------------------------------------------------//
#include "SurfacePhysicsParams.hh"

#include "corecel/data/CollectionBuilder.hh"
#include "corecel/sys/ActionRegistry.hh"
#include "celeritas/inp/OpticalPhysics.hh"
#include "celeritas/phys/SurfacePhysicsMapBuilder.hh"

#include "model/DavisGridReflectivityModel.hh"
#include "model/DielectricInteractionModel.hh"
#include "model/FresnelReflectivityModel.hh"
#include "model/GaussianRoughnessModel.hh"
#include "model/GridReflectivityModel.hh"
#include "model/LookupTableInteractionModel.hh"
#include "model/OnlyReflectionModel.hh"
#include "model/PolishedRoughnessModel.hh"
#include "model/SmearRoughnessModel.hh"
#include "model/TrivialInteractionModel.hh"

#include "detail/BuiltinSurfaceModelBuilder.hh"

namespace celeritas
{
namespace optical
{
namespace
{
//---------------------------------------------------------------------------//
/*!
 * Calculate number of physics surfaces as defined by interstitial materials.
 */
PhysSurfaceId::size_type num_phys_surfaces(
    std::vector<std::vector<OptMatId>> const& materials)
{
    PhysSurfaceId::size_type num = 0;
    for (auto const& mats : materials)
    {
        num += mats.size() + 1;
    }
    return num;
}

//---------------------------------------------------------------------------//
/*!
 * Check that interactions can follow a reflectivity that refracts.
 *
 * Interaction models that do not use the reflectivity action cannot transmit
 * a refracted photon, so only the look-up-table model and the trivial
 * interactions that transmit or absorb can be combined with the Davis grid
 * reflectivity. The look-up-table model reads the reflectivity action. The
 * transmit mode ignores the reflectivity action and passes a refracted photon
 * through. The absorb mode ignores the reflectivity action and absorbs a
 * refracted photon. Backscatter is rejected because it would reflect a
 * refracted photon.
 */
void validate_refract(inp::OpticalSurfacePhysics const& input)
{
    for (auto const& [surface, refl] : input.reflectivity.davis_grid)
    {
        auto iter = input.interaction.trivial.find(surface);
        CELER_VALIDATE(
            input.interaction.lookup_table.count(surface) > 0
                || (iter != input.interaction.trivial.end()
                    && iter->second != TrivialInteractionMode::backscatter),
            << "physics surface " << surface.get()
            << " uses a Davis grid reflectivity, which is only supported "
               "with a look-up-table interaction or a trivial interaction "
               "that transmits or absorbs");
    }
}

//---------------------------------------------------------------------------//
/*!
 * Check the tables of the look-up-table interactions and their reflectivity.
 *
 * Each surface must refer to an existing table. The Fresnel reflectivity is
 * rejected: the table replaces the directions that Fresnel's law gives, so
 * the reflectivity would pass through without a message. A smear or Gaussian
 * roughness is rejected because the table ignores it. A table with
 * transmission data also needs the Davis grid reflectivity, the only one that
 * returns \c refract in the
 * models of this input, with an incidence grid of exactly 0 to a quarter turn
 * and as many bins as the reflectivity, and the reflectivity must be one
 * wherever a transmission list is empty. A table without transmission data is
 * valid with the grid reflectivity, which transmits (without change) or
 * absorbs, and the table gives the direction of reflected photons only.
 */
void validate_lookup_table_reflectivity(inp::OpticalSurfacePhysics const& input)
{
    for (auto const& [surface, lut] : input.interaction.lookup_table)
    {
        CELER_VALIDATE(lut.table,
                       << "physics surface " << surface.get()
                       << " has a look-up-table interaction without a table");
        CELER_VALIDATE(
            lut.table.get() < input.interaction.lookup_tables.size(),
            << "physics surface " << surface.get()
            << " has a look-up-table interaction with table "
            << lut.table.get() << ", but only "
            << input.interaction.lookup_tables.size() << " tables are given");
        auto const& table = input.interaction.lookup_tables[lut.table.get()];
        CELER_VALIDATE(input.reflectivity.fresnel.count(surface) == 0,
                       << "physics surface " << surface.get()
                       << " has a look-up table (\"" << table.label
                       << "\") and a Fresnel reflectivity: use a grid "
                          "reflectivity");
        CELER_VALIDATE(input.roughness.smear.count(surface) == 0
                           && input.roughness.gaussian.count(surface) == 0,
                       << "physics surface " << surface.get()
                       << " has a look-up table (\"" << table.label
                       << "\") and a smear or Gaussian roughness, which the "
                          "table would ignore");
        if (table.transmission.empty())
        {
            continue;
        }
        auto const refl_iter = input.reflectivity.davis_grid.find(surface);
        CELER_VALIDATE(refl_iter != input.reflectivity.davis_grid.end(),
                       << "physics surface " << surface.get()
                       << " has a look-up table with transmission data (\""
                       << table.label
                       << "\") but no Davis grid reflectivity, so the "
                          "transmission data would never be used");

        // The interactor takes the table bin with the function of the
        // reflectivity (davis_incident_bin), which is the bin of the table
        // only if the table has the same number of bins from 0 to pi/2
        auto const& refl = refl_iter->second.reflectivity;
        auto const& grid = table.incident_polar_grid;
        CELER_VALIDATE(
            grid.min.value() == 0 && grid.max.value() == 0.25
                && grid.num == refl.size() + 1,
            << "physics surface " << surface.get()
            << " has a look-up table with transmission data (\"" << table.label
            << "\") whose incidence angle grid must span exactly 0 to a "
               "quarter turn with the same number of bins as the Davis grid "
               "reflectivity ("
            << refl.size() << " bins)");

        // A photon that is not reflected needs a transmission direction in
        // its bin
        for (size_type i = 0; i < refl.size(); ++i)
        {
            // (a bin count that differs from the reflection's is reported
            // when the model is built)
            if (i >= table.transmission.size()
                || !table.transmission[i].empty())
            {
                continue;
            }
            CELER_VALIDATE(refl[i] >= 1,
                           << "physics surface " << surface.get()
                           << " has a look-up table (\"" << table.label
                           << "\") with an empty transmission list in bin "
                           << i << " but a Davis grid reflectivity of "
                           << refl[i] << " in bin " << i
                           << ": a photon that is not reflected "
                              "would have no direction");
        }
    }
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Construct surface physics parameters from input.
 */
SurfacePhysicsParams::SurfacePhysicsParams(
    ActionRegistry* action_reg, inp::OpticalSurfacePhysics const& input)
{
    CELER_VALIDATE(!input.materials.empty(),
                   << "cannot build optical surface physics when no optical "
                      "material data is present");
    CELER_EXPECT(action_reg);

    // Build actions

    // Init boundary action
    {
        init_boundary_action_
            = std::make_shared<InitBoundaryAction>(action_reg->next_id());
        CELER_ASSERT(init_boundary_action_);
        action_reg->insert(init_boundary_action_);
    }
    // Surface stepping action
    {
        surface_stepping_action_
            = std::make_shared<SurfaceSteppingAction>(action_reg->next_id());
        CELER_ASSERT(surface_stepping_action_);
        action_reg->insert(surface_stepping_action_);
    }
    // Post boundary action
    {
        post_boundary_action_
            = std::make_shared<PostBoundaryAction>(action_reg->next_id());
        CELER_ASSERT(post_boundary_action_);
        action_reg->insert(post_boundary_action_);
    }

    // Construct data
    HostVal<SurfacePhysicsParamsData> data;

    data.scalars.init_boundary_action = init_boundary_action_->action_id();
    data.scalars.post_boundary_action = post_boundary_action_->action_id();
    data.scalars.surface_stepping_action
        = surface_stepping_action_->action_id();

    this->build_surfaces(input.materials, data);
    models_ = this->build_models(input, data);

    // Finalize data
    CELER_ENSURE(data);

    data_ = ParamsDataStore<SurfacePhysicsParamsData>{std::move(data)};
}

//---------------------------------------------------------------------------//
/*!
 * Build surface data from inputs.
 */
void SurfacePhysicsParams::build_surfaces(
    std::vector<std::vector<OptMatId>> const& interstitial_materials,
    HostVal<SurfacePhysicsParamsData>& data) const
{
    CELER_EXPECT(!interstitial_materials.empty());

    auto build_surface = make_builder(&data.surfaces);
    auto build_material = make_builder(&data.opt_mat_ids);

    PhysSurfaceId next_phys_surface{0};
    for (auto const& materials : interstitial_materials)
    {
        // Number of physics surfaces is equal to number of interstitial
        // materials plus one
        PhysSurfaceId phys_surface_start = next_phys_surface;
        next_phys_surface
            = PhysSurfaceId(phys_surface_start.get() + materials.size() + 1);

        build_surface.push_back(SurfacePhysicsRecord{
            build_material.insert_back(materials.begin(), materials.end()),
            range(phys_surface_start, next_phys_surface)});
    }

    // Default surface is last geometric surface ID
    data.scalars.default_surface = SurfaceId(interstitial_materials.size() - 1);
}

//---------------------------------------------------------------------------//
/*!
 * Build sub-step surface physics models.
 */
auto SurfacePhysicsParams::build_models(
    inp::OpticalSurfacePhysics const& input,
    HostVal<SurfacePhysicsParamsData>& data) const -> SurfaceStepModels
{
    SurfaceStepModels step_models;

    validate_refract(input);
    validate_lookup_table_reflectivity(input);

    for (auto step : range(SurfacePhysicsOrder::size_))
    {
        // Build models
        detail::BuiltinSurfaceModelBuilder build_model{step_models[step]};
        switch (step)
        {
            case SurfacePhysicsOrder::roughness:
                build_model.build<PolishedRoughnessModel>(
                    input.roughness.polished);
                build_model.build<SmearRoughnessModel>(input.roughness.smear);
                build_model.build<GaussianRoughnessModel>(
                    input.roughness.gaussian);
                break;
            case SurfacePhysicsOrder::reflectivity:
                build_model.build<GridReflectivityModel>(
                    input.reflectivity.grid);
                build_model.build<DavisGridReflectivityModel>(
                    input.reflectivity.davis_grid);
                build_model.build<FresnelReflectivityModel>(
                    input.reflectivity.fresnel);
                break;
            case SurfacePhysicsOrder::interaction:
                build_model.build<DielectricInteractionModel>(
                    input.interaction.dielectric);
                build_model.build<TrivialInteractionModel>(
                    input.interaction.trivial);
                build_model.build<OnlyReflectionModel>(
                    input.interaction.only_reflection);
                build_model.build<LookupTableInteractionModel>(
                    input.interaction.lookup_table,
                    input.interaction.lookup_tables);
                break;
            default:
                CELER_ASSERT_UNREACHABLE();
        }

        CELER_VALIDATE(
            build_model.num_surfaces() == num_phys_surfaces(input.materials),
            << "same number of physics surfaces required for each surface "
               "physics step ("
            << num_phys_surfaces(input.materials) << " expected surfaces, "
            << build_model.num_surfaces() << " surfaces from "
            << to_cstring(step) << " step)");

        // Build surface physics maps
        SurfacePhysicsMapBuilder build_step(build_model.num_surfaces(),
                                            data.model_maps[step]);
        for (auto const& model : step_models[step])
        {
            build_step(*model);
        }
        CELER_ENSURE(data.model_maps[step]);
    }

    return step_models;
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
