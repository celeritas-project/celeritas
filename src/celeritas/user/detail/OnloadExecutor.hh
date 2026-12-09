//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/detail/OnloadExecutor.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "celeritas/global/CoreTrackView.hh"
#include "celeritas/user/OnloadData.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Gather post-step data of onloaded tracks for transfer to the host.
 *
 * Only tracks whose status is \c TrackStatus::onloaded (i.e., tracks that
 * selected a process whose final state is sampled on the host by Geant4) are
 * gathered. The track ID of every other slot is cleared so that stale data
 * from a previous step is never selected for transfer.
 */
struct OnloadExecutor
{
    NativeCRef<OnloadParamsData> const params;
    NativeRef<OnloadStateData> const state;

    inline CELER_FUNCTION void operator()(
        celeritas::CoreTrackView const& track);

    inline CELER_FUNCTION void fill(celeritas::CoreTrackView const& track);
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Fill data for onloaded tracks and clear the slot for all others.
 */
CELER_FUNCTION void OnloadExecutor::operator()(
    celeritas::CoreTrackView const& track)
{
    CELER_EXPECT(params && state);

    if (track.sim().status() != TrackStatus::onloaded)
    {
        // Always clear the track ID so the slot is not selected
        this->state.data.track_id[track.track_slot_id()] = {};
        return;
    }

    this->fill(track);
}

//---------------------------------------------------------------------------//
/*!
 * Gather the post-step state of an onloaded track.
 */
CELER_FUNCTION void OnloadExecutor::fill(celeritas::CoreTrackView const& track)
{
    auto const tsid = track.track_slot_id();
    auto& data = this->state.data;

    auto const sim = track.sim();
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
