//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/action/ActionTimer.cc
//---------------------------------------------------------------------------//
#include "ActionTimer.hh"

#include <algorithm>

#include "corecel/sys/Device.hh"
#include "corecel/sys/Stream.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
// ACTION TIMES STATE
//---------------------------------------------------------------------------//
/*!
 * Construct with the number of actions.
 */
ActionTimesStateBase::ActionTimesStateBase(size_type num_actions)
    : accum_time(num_actions, 0.0)
{
}

//---------------------------------------------------------------------------//
/*!
 * Get the accumulated times, waiting for pending times.
 *
 * This includes the pending device times from the final step, synchronizing
 * with its last recorded event, without changing the state.
 */
auto ActionTimesStateBase::get_times() const -> VecDbl
{
    VecDbl result = accum_time;
    this->add_pending(make_span(result));
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Get the accumulated times, waiting for pending times, and reset.
 */
auto ActionTimesStateBase::exchange_times() -> VecDbl
{
    this->flush_pending();
    VecDbl result = accum_time;
    std::fill(accum_time.begin(), accum_time.end(), 0.0);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Construct with the number of actions.
 */
ActionTimesState<MemSpace::host>::ActionTimesState(size_type num_actions)
    : ActionTimesStateBase{num_actions}
{
}

//---------------------------------------------------------------------------//
/*!
 * Construct with the number of actions and the stream to time.
 */
ActionTimesState<MemSpace::device>::ActionTimesState(size_type num_actions,
                                                     StreamId sid)
    : ActionTimesStateBase{num_actions}
    , timer{celeritas::device()}
    , stream_id{sid}
{
}

//---------------------------------------------------------------------------//
/*!
 * Add pending times, waiting for the last recorded marker.
 */
void ActionTimesState<MemSpace::device>::add_pending(SpanDbl accum) const
{
    this->timer.add_elapsed(accum);
}

//---------------------------------------------------------------------------//
/*!
 * Move pending times into the accumulated times.
 */
void ActionTimesState<MemSpace::device>::flush_pending()
{
    this->timer.flush(make_span(this->accum_time));
}

//---------------------------------------------------------------------------//
// ACTION TIMER
//---------------------------------------------------------------------------//
/*!
 * Flush the previous step's intervals and start timing.
 */
ActionTimer<MemSpace::device>::ActionTimer(StateT& state)
    : state_{&state}, stream_{&celeritas::device().stream(state.stream_id)}
{
    CELER_EXPECT(state.stream_id);
    state.flush_pending();
    this->start();
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
