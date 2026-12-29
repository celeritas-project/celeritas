//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/em/params/WentzelVIMscParams.cc
//---------------------------------------------------------------------------//
#include "WentzelVIMscParams.hh"

#include <algorithm>
#include <utility>

#include "celeritas/io/ImportData.hh"
#include "celeritas/phys/ParticleParams.hh"

#include "detail/MscParamsHelper.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct if Wentzel VI model is present, or else return nullptr.
 */
std::shared_ptr<WentzelVIMscParams> WentzelVIMscParams::from_import(
    ParticleParams const& particles, ImportData const& data)
{
    if (!has_msc_model(data, ImportModelClass::wentzel_vi_uni))
    {
        // No WentzelVI MSC present
        return nullptr;
    }
    return std::make_shared<WentzelVIMscParams>(particles, data.msc_models);
}

//---------------------------------------------------------------------------//
/*!
 * Construct from cross section data and material properties.
 */
WentzelVIMscParams::WentzelVIMscParams(ParticleParams const& particles,
                                       VecImportMscModel const& mdata_vec)
{
    using units::MevEnergy;

    HostVal<WentzelVIMscData> host_data;

    detail::MscParamsHelper helper(
        particles, mdata_vec, ImportModelClass::wentzel_vi_uni);
    helper.build_ids(&host_data.ids, &host_data.pid_to_xs);
    helper.build_xs(&host_data.xs, &host_data.reals);
    host_data.num_particles = helper.particle_ids().size();

    // Save electron mass
    host_data.electron_mass = particles.get(host_data.ids.electron).mass();

    // Number of applicable particles
    host_data.num_particles = helper.particle_ids().size();

    // Save the energy limits for each particle
    helper.build_energy_limits(host_data.energy_limits);

    CELER_ASSERT(host_data);

    // Move to mirrored data, copying to device
    data_ = ParamsDataStore<WentzelVIMscData>{std::move(host_data)};
    CELER_ENSURE(data_);
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
