//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/track/SimParams.cc
//---------------------------------------------------------------------------//
#include "SimParams.hh"

#include <limits>
#include <vector>

#include "corecel/Assert.hh"
#include "corecel/cont/Range.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/math/Algorithms.hh"
#include "celeritas/field/FieldDriverOptions.hh"
#include "celeritas/phys/ParticleParams.hh"

#include "SimData.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct from looping options and tracking limits.
 */
SimParams::SimParams(inp::LoopingOptions const& looping_options,
                     inp::CoreTrackingLimits const& limits,
                     ParticleParams const& particles)
{
    CELER_EXPECT(looping_options);

    using MaxSubstepsInt = decltype(FieldDriverOptions{}.max_substeps);
    CELER_VALIDATE(limits.field_substeps > 0
                       && limits.field_substeps
                              <= std::numeric_limits<MaxSubstepsInt>::max(),
                   << "maximum field substep limit " << limits.field_substeps
                   << " is out of range (should be in (0, "
                   << std::numeric_limits<MaxSubstepsInt>::max() << "])");
    CELER_VALIDATE(limits.steps > 0, << "maximum step limit must be positive");
    CELER_VALIDATE(looping_options.max_field_substeps
                       >= static_cast<int>(limits.field_substeps),
                   << "Celeritas field substep limit " << limits.field_substeps
                   << " exceeds the Geant4 limit "
                   << looping_options.max_field_substeps);

    // Maximum number of steps a track below the threshold energy can take
    // while looping (ceil(max Geant4 field propagator substeps / max
    // Celeritas field propagator substeps))
    auto max_subthreshold_steps = ceil_div<size_type>(
        looping_options.max_field_substeps, limits.field_substeps);

    std::vector<LoopingThreshold> looping(particles.size());
    for (auto pid : range(ParticleId{particles.size()}))
    {
        inp::LoopingThreshold src;
        if (auto iter
            = looping_options.thresholds.find(particles.id_to_pdg(pid));
            iter != looping_options.thresholds.end())
        {
            src = iter->second;
        }

        auto& dst = looping[pid.get()];
        dst.max_subthreshold_steps = max_subthreshold_steps;
        dst.max_steps = src.max_trials * max_subthreshold_steps;
        dst.threshold_energy
            = LoopingThreshold::Energy(src.threshold_energy.value());
        CELER_ASSERT(dst);
    }

    HostVal<SimParamsData> host_data;
    make_builder(&host_data.looping).insert_back(looping.begin(), looping.end());
    host_data.max_steps = limits.steps;

    data_ = ParamsDataStore<SimParamsData>{std::move(host_data)};
    CELER_ENSURE(data_);
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
