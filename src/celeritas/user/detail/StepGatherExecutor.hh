//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/detail/StepGatherExecutor.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "celeritas/global/CoreTrackView.hh"
#include "celeritas/user/StepData.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Gather step data for transfer to user hits.
 */
template<StepPoint P>
struct StepGatherExecutor
{
    NativeCRef<StepParamsData> const params;
    NativeRef<StepStateData> const state;

    inline CELER_FUNCTION void operator()(
        celeritas::CoreTrackView const& track);

    inline CELER_FUNCTION void fill(celeritas::CoreTrackView const& track);
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Decide whether to fill data and fill key attributes if inactive.
 */
template<StepPoint P>
CELER_FUNCTION void StepGatherExecutor<P>::operator()(
    celeritas::CoreTrackView const& track)
{
    CELER_EXPECT(params && state);

    {
        auto const sim = track.sim();
        bool inactive = (sim.status() == TrackStatus::inactive
                         || sim.status() == TrackStatus::errored);

        if (P == StepPoint::post)
        {
            // Always save track ID to clear output from inactive slots
            this->state.data.track_id[track.track_slot_id()]
                = inactive ? TrackId{} : sim.track_id();
        }

        if (inactive)
        {
            if (P == StepPoint::pre && !this->params.detector.empty())
            {
                // Clear detector ID for inactive threads
                this->state.data.detector_id[track.track_slot_id()] = {};
            }

            // No more data to be written
            return;
        }
    }

    if (!this->params.detector.empty())
    {
        // Apply detector filter at beginning of step (volume in which we're
        // stepping)
        if (P == StepPoint::pre)
        {
            auto const geo = track.geometry();
            CELER_ASSERT(!geo.is_outside());
            ImplVolumeId vol = geo.impl_volume_id();
            CELER_ASSERT(vol);

            // Map volume ID to detector ID
            this->state.data.detector_id[track.track_slot_id()]
                = this->params.detector[vol];
        }

        if (!this->state.data.detector_id[track.track_slot_id()])
        {
            // We're not in a sensitive detector: don't save any further data
            return;
        }

        if (P == StepPoint::post && this->params.nonzero_energy_deposition)
        {
            // Filter out tracks that didn't deposit energy over the step
            auto const pstep = track.physics_step();
            if (pstep.energy_deposition() == zero_quantity())
            {
                // Clear detector ID and stop recording
                this->state.data.detector_id[track.track_slot_id()] = {};
                return;
            }
        }
    }

    this->fill(track);
}

//---------------------------------------------------------------------------//
/*!
 * Gather step data on device based on the user selection.
 */
template<StepPoint P>
CELER_FUNCTION void StepGatherExecutor<P>::fill(
    celeritas::CoreTrackView const& track)
{
#define SGL_SET_IF_SELECTED(ATTR, VALUE) \
    do \
    { \
        if (this->params.selection.ATTR) \
        { \
            this->state.data.ATTR[track.track_slot_id()] = VALUE; \
        } \
    } while (0)

    {
        auto const sim = track.sim();

        SGL_SET_IF_SELECTED(points[P].time, sim.time());
        if constexpr (P == StepPoint::post)
        {
            SGL_SET_IF_SELECTED(event_id, sim.event_id());
            SGL_SET_IF_SELECTED(parent_id, sim.parent_id());
            SGL_SET_IF_SELECTED(generation, sim.generation());
            SGL_SET_IF_SELECTED(primary_id, sim.primary_id());
            SGL_SET_IF_SELECTED(post_step_action_id, sim.post_step_action());
            SGL_SET_IF_SELECTED(track_step_count, sim.num_steps());
            SGL_SET_IF_SELECTED(step_length, sim.step_length());
            SGL_SET_IF_SELECTED(weight, sim.weight());
        }
    }

    {
        auto const geo = track.geometry();

        SGL_SET_IF_SELECTED(points[P].pos, geo.pos());
        SGL_SET_IF_SELECTED(points[P].dir, geo.dir());
        SGL_SET_IF_SELECTED(points[P].volume_id,
                            geo.is_outside() ? ImplVolumeId{}
                                             : geo.impl_volume_id());

        if (this->params.selection.points[P].volume_unique_instance)
        {
            // Accumulate the unique instance ID along the volume path
            VolumeUniqueInstanceId uid;
            if (!geo.is_outside())
            {
                auto accum = track.volumes().path_accumulator();
                geo.foreach_volume_path(
                    [&uid, accum](VolumeLevelId, VolumeInstanceId vi) {
                        uid = accum(uid, vi);
                    });
            }
            this->state.data.points[P].volume_unique_instance
                [track.track_slot_id()] = uid;
        }
    }

    {
        auto const par = track.particle();

        if constexpr (P == StepPoint::post)
        {
            auto const pstep = track.physics_step();
            SGL_SET_IF_SELECTED(energy_deposition, pstep.energy_deposition());
            SGL_SET_IF_SELECTED(particle_id, par.particle_id());
        }
        SGL_SET_IF_SELECTED(points[P].energy, par.energy());
    }
#undef SGL_SET_IF_SELECTED
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
