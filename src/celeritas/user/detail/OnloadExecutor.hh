//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/detail/OnloadExecutor.hh
//! \sa test/celeritas/ext/GeantOnloadAction.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "celeritas/global/ActionInterface.hh"
#include "celeritas/global/CoreTrackView.hh"
#include "celeritas/user/OnloadData.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
class CoreParams;
template<MemSpace M>
class CoreState;

namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Gather post-step data of onloaded tracks for transfer to the host.
 *
 * Only tracks with an onload status (see \c is_onloaded : the final state is
 * sampled on the host by Geant4, or transport continues on the host) are
 * gathered. Unlike \c StepGatherExecutor , there is no detector or energy
 * deposition filter: every onloaded track is gathered, whether or not its
 * step is in a sensitive detector. The track ID of every other slot is
 * cleared so that stale data from a previous step is never selected for
 * transfer.
 */
struct OnloadExecutor
{
    NativeRef<OnloadStateData> const state;

    inline CELER_FUNCTION void operator()(
        celeritas::CoreTrackView const& track);
};

//---------------------------------------------------------------------------//

// Gather onloaded steps on host
void gather_onload_steps(CoreStepActionInterface const& action,
                         CoreParams const& params,
                         CoreState<MemSpace::host>& state,
                         HostRef<OnloadStateData>& steps);

// Gather onloaded steps on device
void gather_onload_steps(CoreStepActionInterface const& action,
                         CoreParams const& params,
                         CoreState<MemSpace::device>& state,
                         DeviceRef<OnloadStateData>& steps);

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Fill data for onloaded tracks and clear the slot for all others.
 */
CELER_FUNCTION void OnloadExecutor::operator()(
    celeritas::CoreTrackView const& track)
{
    CELER_EXPECT(state);

    auto const tsid = track.track_slot_id();
    auto& data = this->state.data;
    auto const sim = track.sim();

    if (!is_onloaded(sim.status()))
    {
        // Always clear the track ID so the slot is not selected
        data.track_id[tsid] = {};
        return;
    }

    data.track_id[tsid] = sim.track_id();
    data.time[tsid] = sim.time();
    data.weight[tsid] = sim.weight();

    auto const par = track.particle();
    data.particle_id[tsid] = par.particle_id();
    data.energy[tsid] = par.energy();

    auto const geo = track.geometry();
    data.pos[tsid] = geo.pos();
    data.dir[tsid] = geo.dir();
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
