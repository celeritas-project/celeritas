//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/global/ActionSequence.cc
//---------------------------------------------------------------------------//
#include "ActionSequence.hh"

#include <algorithm>
#include <type_traits>
#include <utility>
#include <vector>

#include "corecel/DeviceRuntimeApi.hh"

#include "corecel/Types.hh"
#include "corecel/cont/EnumArray.hh"
#include "corecel/cont/Range.hh"
#include "corecel/io/Logger.hh"
#include "corecel/sys/ActionRegistry.hh"
#include "corecel/sys/Device.hh"
#include "corecel/sys/ScopedProfiling.hh"
#include "corecel/sys/Stopwatch.hh"
#include "corecel/sys/Stream.hh"
#include "celeritas/action/ActionLoop.hh"
#include "celeritas/track/StatusChecker.hh"
#include "celeritas/user/ActionTimes.hh"

#include "ActionInterface.hh"
#include "CoreParams.hh"
#include "CoreState.hh"
#include "Debug.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct from an action registry and sequence options.
 */
ActionSequence::ActionSequence(ActionRegistry const& reg, Options options)
    : actions_{reg}
    , options_{std::move(options)}
    , num_actions_(reg.num_actions())
{
    // Get status checker if available
    for (auto const& brun_sp : actions_.begin_run())
    {
        if (auto sc = std::dynamic_pointer_cast<StatusChecker>(brun_sp))
        {
            // Add status checker
            status_checker_ = std::move(sc);
            CELER_LOG(info)
                << "Executing actions with additional debug checking";
            break;
        }
    }
}

//---------------------------------------------------------------------------//
/*!
 * Initialize actions and states.
 */
template<MemSpace M>
void ActionSequence::begin_run(CoreParams const& params, CoreState<M>& state)
{
    CELER_VALIDATE(params.action_reg()->num_actions() == num_actions_,
                   << "Number of actions changed since setup completed");

    for (auto const& sp_action : actions_.begin_run())
    {
        ScopedProfiling profile_this{sp_action->label()};
        sp_action->begin_run(params, state);
    }
}

//---------------------------------------------------------------------------//
/*!
 * Call all explicit actions with host or device data.
 *
 * If action timers are enabled (and the state is not warming up), each
 * action's time is accumulated into the state's \c ActionTimesState . On
 * device, the actions are timed asynchronously with CUDA/HIP events, so the
 * stream is not synchronized: see \c ActionTimesState . The \c sync_stream
 * debugging option synchronizes after every action.
 *
 * \todo Step times still use a host \c Stopwatch and synchronize the stream
 * at the end of each device step. Time them asynchronously instead by
 * reusing \c StreamTimer with one timer ID per step, flushed lazily like the
 * action timers.
 */
template<MemSpace M>
void ActionSequence::step(CoreParams const& params, CoreState<M>& state)
{
    Stopwatch get_step_time;

    // Time each action if requested
    ActionTimesStatePtr<M> times;
    if (options_.action_times && !state.warming_up())
    {
        times = ActionTimesStatePtr<M>{
            &options_.action_times->state<M>(state.aux())};
        times->begin_step();
    }

    // When running a single track slot on host, we can preemptively skip
    // inapplicable post-step actions
    auto const skip_post_action = [&state](auto const& action) {
        if constexpr (M != MemSpace::host)
        {
            return false;
        }
        return state.size() == 1 && action.order() == StepActionOrder::post
               && action.action_id()
                      != state.ref().sim.post_step_action[TrackSlotId{0}];
    };

    // Synchronize and check the state after each action if debugging
    bool const sync_stream = M == MemSpace::device && options_.sync_stream;
    auto const debug_action = [&](auto const& action) {
        if (CELER_UNLIKELY(sync_stream))
        {
            device().stream(state.stream_id()).sync();
        }
        if (CELER_UNLIKELY(status_checker_))
        {
            status_checker_->step(action.action_id(), params, state);
            if (times)
            {
                // Exclude the checker from the next action's time
                times->start();
            }
        }
    };

    execute_step_actions(
        actions_, params, state, times, skip_post_action, debug_action);

    // Record the step time
    if (options_.step_times && !state.warming_up())
    {
        if (M == MemSpace::device)
        {
            device().stream(state.stream_id()).sync();
        }
        auto& step_times = options_.step_times->state(state.aux()).time;
        step_times.push_back(get_step_time());
    }
}

//---------------------------------------------------------------------------//
/*!
 * Complete buffered work once all tracks have been transported.
 */
template<MemSpace M>
void ActionSequence::end_transport(CoreParams const& params,
                                   CoreState<M>& state)
{
    execute_end_transport_actions(actions_, params, state);
}

//---------------------------------------------------------------------------//
/*!
 * Get the accumulated action times.
 */
auto ActionSequence::get_action_times(AuxStateVec& aux) const -> MapStrDbl
{
    if (options_.action_times)
    {
        return options_.action_times->get_action_times(aux);
    }
    return {};
}

//---------------------------------------------------------------------------//
/*!
 * Get the step times.
 */
auto ActionSequence::get_step_times(AuxStateVec const& aux) const -> VecDbl
{
    if (options_.step_times)
    {
        return options_.step_times->state(aux).time;
    }
    return {};
}

//---------------------------------------------------------------------------//

template void ActionSequence::begin_run(CoreParams const&,
                                        CoreState<MemSpace::host>&);
template void ActionSequence::begin_run(CoreParams const&,
                                        CoreState<MemSpace::device>&);

template void ActionSequence::step(CoreParams const&,
                                   CoreState<MemSpace::host>&);
template void ActionSequence::step(CoreParams const&,
                                   CoreState<MemSpace::device>&);

template void ActionSequence::end_transport(CoreParams const&,
                                            CoreState<MemSpace::host>&);
template void ActionSequence::end_transport(CoreParams const&,
                                            CoreState<MemSpace::device>&);

//---------------------------------------------------------------------------//
}  // namespace celeritas
