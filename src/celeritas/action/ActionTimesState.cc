//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/action/ActionTimesState.cc
//---------------------------------------------------------------------------//
#include "ActionTimesState.hh"

#include <algorithm>

#include "corecel/Assert.hh"
#include "corecel/sys/Device.hh"
#include "corecel/sys/Stream.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
// ACTION TIMES STATE BASE
//---------------------------------------------------------------------------//
/*!
 * Construct with the number of actions.
 */
ActionTimesStateBase::ActionTimesStateBase(size_type num_actions)
    : accum_time_(num_actions, 0.0)
{
}

//---------------------------------------------------------------------------//
/*!
 * Flush pending times and get the accumulated times.
 *
 * On device this synchronizes with the last recorded event of the final step.
 * The accumulated times are not reset.
 */
auto ActionTimesStateBase::get_times() -> VecDbl const&
{
    this->flush_pending();
    return accum_time_;
}

//---------------------------------------------------------------------------//
/*!
 * Flush pending times, get the accumulated times, and reset them.
 */
auto ActionTimesStateBase::exchange_times() -> VecDbl
{
    this->flush_pending();
    VecDbl result(accum_time_.size(), 0.0);
    std::swap(result, accum_time_);
    return result;
}

//---------------------------------------------------------------------------//
// HOST STATE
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
 * End the interval and attribute it to an action.
 */
void ActionTimesState<MemSpace::host>::stop(ActionId id)
{
    auto accum = this->accum_time();
    CELER_EXPECT(id < accum.size());
    accum[id.unchecked_get()] += std::move(get_time_)();
}

//---------------------------------------------------------------------------//
// DEVICE STATE
//---------------------------------------------------------------------------//
/*!
 * Construct with the number of actions and the stream to time.
 */
ActionTimesState<MemSpace::device>::ActionTimesState(size_type num_actions,
                                                     StreamId sid)
    : ActionTimesStateBase{num_actions}
    , timer_{celeritas::device()}
    , stream_id_{sid}
{
    CELER_EXPECT(stream_id_);
}

//---------------------------------------------------------------------------//
/*!
 * Flush the previous step's intervals and start timing.
 */
void ActionTimesState<MemSpace::device>::begin_step()
{
    this->flush_pending();
    this->start();
}

//---------------------------------------------------------------------------//
/*!
 * Begin a new interval, excluding work since the last marker.
 */
void ActionTimesState<MemSpace::device>::start()
{
    this->timer_.start(celeritas::device().stream(stream_id_));
}

//---------------------------------------------------------------------------//
/*!
 * End the interval and attribute it to an action.
 */
void ActionTimesState<MemSpace::device>::stop(ActionId id)
{
    CELER_EXPECT(id < this->accum_time().size());
    this->timer_.stop(celeritas::device().stream(stream_id_),
                      TimerId{id.unchecked_get()});
}

//---------------------------------------------------------------------------//
/*!
 * Move pending times into the accumulated times.
 */
void ActionTimesState<MemSpace::device>::flush_pending()
{
    this->timer_.flush(this->accum_time());
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
