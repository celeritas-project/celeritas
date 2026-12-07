//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/em/params/detail/MscParamsHelper.cc
//---------------------------------------------------------------------------//
#include "MscParamsHelper.hh"

#include "corecel/Assert.hh"
#include "corecel/cont/Range.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/io/Logger.hh"
#include "corecel/io/StreamUtils.hh"
#include "celeritas/grid/UniformGridInserter.hh"
#include "celeritas/io/ImportModel.hh"
#include "celeritas/phys/PDGNumber.hh"
#include "celeritas/phys/ParticleParams.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Construct from cross section data and particle and material properties.
 */
MscParamsHelper::MscParamsHelper(ParticleParams const& particles,
                                 VecImportMscModel const& mdata,
                                 ImportModelClass model_class)
    : particles_(particles)
    , model_class_(model_class)
    , pid_to_xs_(particles_.size())
{
    // Filter MSC data by model and particle type
    for (ImportMscModel const& imm : mdata)
    {
        // Filter out other MSC models
        if (imm.model_class != model_class_)
            continue;

        // Filter out unused particles
        PDGNumber pdg{imm.particle_pdg};
        ParticleId pid = pdg ? particles_.find(pdg) : ParticleId{};
        if (!pid)
            continue;

        if (!pid_to_xs_[pid.get()])
        {
            // Save mapping of particle ID to index in cross section table
            pid_to_xs_[pid.get()] = MscParticleId(xs_tables_.size());
        }
        else
        {
            // Warn: possibly multiple physics lists or different models in
            // different regions
            CELER_LOG(warning)
                << "duplicate " << imm.model_class
                << " physics data for particle " << particles_.id_to_label(pid)
                << ": ignoring all but the first encountered model";
        }

        // Save particle ID and scaled cross section table
        par_ids_.push_back(pid);
        CELER_ASSERT(imm.xs_table.x_units == ImportUnits::mev);
        CELER_ASSERT(imm.xs_table.y_units == ImportUnits::mev_sq_per_len);
        xs_tables_.push_back(&imm.xs_table);
    }
    CELER_VALIDATE(!xs_tables_.empty(),
                   << "missing physics data for " << model_class);
}

//---------------------------------------------------------------------------//
/*!
 * Validate and save MSC IDs.
 */
void MscParamsHelper::build_ids(CoulombIds* ids, IndexValues* pid_to_xs) const
{
    ids->electron = particles_.find(pdg::electron());
    ids->positron = particles_.find(pdg::positron());
    CELER_VALIDATE(ids->electron && ids->positron,
                   << "missing e-/e+ (required for MSC)");

    make_builder(pid_to_xs).insert_back(pid_to_xs_.begin(), pid_to_xs_.end());
}

//---------------------------------------------------------------------------//
/*!
 * Build the macroscopic cross section scaled by energy squared.
 */
void MscParamsHelper::build_xs(XsValues* scaled_xs, Values* reals) const
{
    // Scaled cross section builder
    CollectionBuilder xs(scaled_xs);
    size_type num_materials = xs_tables_[0]->grids.size();
    xs.reserve(par_ids_.size() * num_materials);

    // TODO: simplify when refactoring GridInserter, etc
    UniformGridInserter::GridValues grids;
    UniformGridInserter insert{reals, &grids};

    for (size_type mat_idx : range(num_materials))
    {
        for (size_type par_idx : range(par_ids_.size()))
        {
            CELER_ASSERT(pid_to_xs_[par_ids_[par_idx].get()].get() == par_idx);
            CELER_ASSERT(mat_idx < xs_tables_[par_idx]->grids.size());

            // Get the cross section data for this particle and material
            auto const& grid = xs_tables_[par_idx]->grids[mat_idx];
            CELER_ASSERT(grid && std::exp(grid.x[Bound::lo]) > 0);

            auto grid_id = insert(grid);
            CELER_ASSERT(grid_id.get() == xs.size());

            xs.push_back(grids[grid_id]);
        }
    }
}

//---------------------------------------------------------------------------//
/*!
 * Build the energy limits of the model for each particle.
 *
 * The limits are the cross section table energy grid bounds, which may differ
 * between particles but must be the same across materials.
 */
void MscParamsHelper::build_energy_limits(EnergyLimitValues& limits) const
{
    using Energy = units::MevEnergy;

    CollectionBuilder build(&limits);
    build.reserve(par_ids_.size());
    for (size_type par_idx : range(par_ids_.size()))
    {
        // One cross section grid per material for this particle
        std::vector<inp::UniformGrid> const& mat_grids
            = xs_tables_[par_idx]->grids;
        CELER_ASSERT(!mat_grids.empty());

        // Bounds are log(MeV); use the first material as the reference
        inp::UniformGrid::GridBound const& log_bounds = mat_grids.front().x;

        for (auto const& grid : mat_grids)
        {
            // The MSC is_applicable methods look up limits by particle only,
            // so they must be the same for all materials
            CELER_VALIDATE(
                log_bounds[Bound::lo] == grid.x[Bound::lo]
                    && log_bounds[Bound::hi] == grid.x[Bound::hi],
                << "multiple scattering cross section energy limits for "
                << particles_.id_to_label(par_ids_[par_idx])
                << " are inconsistent across materials");
        }
        MscEnergyLimits par_limits;
        par_limits[Bound::lo] = Energy(std::exp(log_bounds[Bound::lo]));
        par_limits[Bound::hi] = Energy(std::exp(log_bounds[Bound::hi]));
        build.push_back(par_limits);
    }
    CELER_ENSURE(limits.size() == par_ids_.size());
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
