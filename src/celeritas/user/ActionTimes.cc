//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/ActionTimes.cc
//---------------------------------------------------------------------------//
#include "ActionTimes.hh"

#include "corecel/cont/Range.hh"
#include "corecel/data/AuxParamsRegistry.hh"
#include "corecel/sys/ActionRegistry.hh"
#include "corecel/sys/Device.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct and add to the aux registry.
 */
std::shared_ptr<ActionTimes> ActionTimes::make_and_insert(
    SPActionRegistry const& actions,
    SPAuxParamsRegistry const& aux,
    std::string label)
{
    auto result = std::make_shared<ActionTimes>(
        aux->next_id(), actions, std::move(label));
    aux->insert(result);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Construct from ID, actions and label.
 */
ActionTimes::ActionTimes(
    AuxId aux_id, SPActionRegistry const& action_reg, std::string label)
    : aux_id_(aux_id), action_reg_(action_reg), label_(std::move(label))
{
    CELER_EXPECT(aux_id_);
    CELER_EXPECT(action_reg);
}

//---------------------------------------------------------------------------//
/*!
 * Build core state data for a stream.
 *
 * Device states time actions asynchronously using events on the given stream.
 */
auto ActionTimes::create_state(MemSpace m, StreamId sid, size_type) const
    -> UPState
{
    auto result = std::make_unique<ActionTimesState>();
    auto reg = action_reg_.lock();
    result->accum_time.resize(reg->num_actions());
    if (m == MemSpace::device)
    {
        CELER_VALIDATE(celeritas::device(),
                       << "cannot create device action timers: device is "
                          "disabled");
        result->device_timer = StreamTimer{celeritas::device()};
        result->stream_id = sid;
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Access the state.
 */
ActionTimesState const& ActionTimes::state(AuxStateVec const& aux) const
{
    return get<ActionTimesState>(aux, aux_id_);
}

//---------------------------------------------------------------------------//
/*!
 * Access the state (mutable).
 */
ActionTimesState& ActionTimes::state(AuxStateVec& aux) const
{
    return get<ActionTimesState>(aux, aux_id_);
}

//---------------------------------------------------------------------------//
/*!
 * Create a map of action label to accumulated time.
 */
auto ActionTimes::get_action_times(AuxStateVec const& aux) const -> MapStrDbl
{
    MapStrDbl result;
    auto reg = action_reg_.lock();
    auto const& state = this->state(aux);

    // Add pending device times (synchronizing with the last recorded event)
    auto times = state.accum_time;
    state.device_timer.add_elapsed(make_span(times));

    for (auto i : range(times.size()))
    {
        if (times[i] > 0)
        {
            result[std::string{reg->id_to_label(ActionId(i))}] = times[i];
        }
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Reset accumulated times.
 *
 * Pending device times are discarded, so this should only be called after
 * reading the times with \c get_action_times .
 */
void ActionTimes::clear_action_times(AuxStateVec& aux) const
{
    auto& state = this->state(aux);
    std::fill(state.accum_time.begin(), state.accum_time.end(), 0);
    state.device_timer.clear();
}

//---------------------------------------------------------------------------//
// ACTION TIMER
//---------------------------------------------------------------------------//
/*!
 * Flush previous device intervals and start timing.
 */
ActionTimer::ActionTimer(ActionTimesState& state) : state_{&state}
{
    if (state.device_timer)
    {
        CELER_ASSERT(state.stream_id);
        stream_ = &celeritas::device().stream(state.stream_id);
        state.device_timer.flush(make_span(state.accum_time));
    }
    this->start();
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
