//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/Transporter.cc
//---------------------------------------------------------------------------//
#include "Transporter.hh"

#include <utility>

#include "corecel/io/Logger.hh"
#include "corecel/sys/Device.hh"
#include "corecel/sys/ScopedProfiling.hh"
#include "corecel/sys/Stopwatch.hh"
#include "corecel/sys/Stream.hh"
#include "celeritas/action/ActionLoop.hh"
#include "celeritas/phys/GeneratorRegistry.hh"  // IWYU pragma: keep
#include "celeritas/user/ActionTimes.hh"

#include "CoreParams.hh"
#include "CoreState.hh"
#include "SimParams.hh"  // IWYU pragma: keep

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Construct with problem parameters.
 */
Transporter::Transporter(Input&& inp) : input_(std::move(inp))
{
    CELER_EXPECT(input_.params);

    actions_ = std::make_shared<ActionGroupsT>(*this->params()->action_reg());
}

//---------------------------------------------------------------------------//
/*!
 * Transport all pending optical tracks on the host.
 */
void Transporter::operator()(CoreStateBase& state) const
{
    if (auto* s = dynamic_cast<CoreStateHost*>(&state))
    {
        return this->transport_impl(*s);
    }
    else if (auto* s = dynamic_cast<CoreStateDevice*>(&state))
    {
        return this->transport_impl(*s);
    }
    CELER_ASSERT_UNREACHABLE();
}

//---------------------------------------------------------------------------//
/*!
 * Transport all pending optical tracks.
 *
 * As in the core \c Stepper , the counters at the end of each step are loaded
 * asynchronously into the state's host snapshot, which the host waits on to
 * decide whether to start the next step. The actions within a step do not
 * synchronize, even when action timers are enabled: on device, timing events
 * are recorded asynchronously and read at the start of the next step (see
 * \c ActionTimesState ). The \c sync_stream debugging option synchronizes
 * after every action. When this returns, the snapshot matches the state's
 * counters.
 */
template<MemSpace M>
void Transporter::transport_impl(CoreState<M>& state) const
{
    CELER_EXPECT(state.aux());

    CELER_LOG_LOCAL(status) << "Transporting on " << to_cstring(M);

    size_type const max_step_iters = this->params()->sim()->max_step_iters();

    size_type num_step_iters{0};
    size_type num_steps{0};

    auto& aux = *state.aux();
    auto const& gen_reg = *this->params()->gen_reg();

    // Synchronize after each action if debugging
    bool const sync_stream = M == MemSpace::device && input_.sync_stream;
    auto const sync = [&](auto const&) {
        if (CELER_UNLIKELY(sync_stream))
        {
            device().stream(state.stream_id()).sync();
        }
    };

    // Reset the counts that are accumulated during the loop
    state.clear_tallies();
    gen_reg.foreach_generator([&aux](GeneratorInterface const& gen) {
        gen.counters(aux).clear_generated();
    });
    state.async_copy_counters();
    CoreStateCounters counters = state.host_counters().wait();
    auto is_complete = [&counters] {
        return counters.num_pending == 0 && counters.num_alive == 0;
    };

    // Loop while photons are yet to be tracked
    while (!is_complete() && num_step_iters < max_step_iters)
    {
        ScopedProfiling profile_this{"step"};
        Stopwatch get_step_time;

        // Loop through actions, timing them asynchronously if requested
        ActionTimesStatePtr<M> times;
        if (input_.action_times)
        {
            times = ActionTimesStatePtr<M>{&input_.action_times->state<M>(aux)};
            times->begin_step();
        }
        execute_step_actions(
            *actions_, *this->params(), state, times, NeverSkipAction{}, sync);

        // Copy the counters at the end of the step and wait for them
        state.async_copy_counters();
        counters = state.host_counters().wait();
        num_steps += counters.num_active;
        ++num_step_iters;

        // Record the step time
        if (input_.step_times)
        {
            auto& step_times = input_.step_times->state(*state.aux()).time;
            step_times.push_back(get_step_time());
        }
    }

    // Complete deferred work such as processing detector hits
    execute_end_transport_actions(*actions_, *this->params(), state);

    if (CELER_UNLIKELY(!is_complete()))
    {
        CELER_LOG_LOCAL(error)
            << "Exceeded step count of " << max_step_iters
            << ": aborting optical transport loop with "
            << counters.num_generated << " generated tracks, "
            << counters.num_active << " active tracks, " << counters.num_alive
            << " alive tracks, " << counters.num_vacancies << " vacancies, "
            << counters.num_pending << " queued, " << counters.num_cut
            << " cut, and " << counters.num_errored << " errored";
        // Add all untransported tracks to 'cut' counter
        counters.num_cut += counters.num_alive + counters.num_pending;

        gen_reg.foreach_generator([&aux](GeneratorInterface const& gen) {
            gen.counters(aux).reset_counters();
        });
        state.reset();
    }

    // Update the host copy of the generator counters and statistics
    gen_reg.foreach_generator([&aux](GeneratorInterface const& gen) {
        gen.counters(aux).sync_counters();
    });

    if (counters.num_cut > 0)
    {
        CELER_LOG_LOCAL(warning) << "Terminated " << counters.num_cut
                                 << " optical tracks due to cutoff/limits";
    }
    if (counters.num_errored > 0)
    {
        CELER_LOG_LOCAL(error) << "Terminated " << counters.num_errored
                               << " optical tracks that errored";
    }

    // Update statistics
    state.accum().steps += num_steps;
    state.accum().step_iters += num_step_iters;
    ++state.accum().flushes;

    // Accumulate cut/error counters from the last retrieved counters
    state.accum().num_cut += counters.num_cut;
    state.accum().num_errored += counters.num_errored;
}

//---------------------------------------------------------------------------//
/*!
 * Get the accumulated action times.
 */
auto Transporter::get_action_times(AuxStateVec& aux) const -> MapStrDbl
{
    if (input_.action_times)
    {
        return input_.action_times->get_action_times(aux);
    }
    return {};
}

//---------------------------------------------------------------------------//
/*!
 * Get the accumulated action times and reset them.
 */
auto Transporter::exchange_action_times(AuxStateVec& aux) const -> MapStrDbl
{
    if (input_.action_times)
    {
        return input_.action_times->exchange_action_times(aux);
    }
    return {};
}

//---------------------------------------------------------------------------//
/*!
 * Get the recorded step times.
 */
auto Transporter::get_step_times(AuxStateVec const& aux) const -> VecDbl
{
    if (input_.step_times)
    {
        return input_.step_times->state(aux).time;
    }
    return {};
}

//---------------------------------------------------------------------------//
/*!
 * Clear the recorded step times.
 */
auto Transporter::exchange_step_times(AuxStateVec& aux) const -> VecDbl
{
    VecDbl result;
    if (input_.step_times)
    {
        result = std::exchange(input_.step_times->state(aux).time, {});
    }
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
