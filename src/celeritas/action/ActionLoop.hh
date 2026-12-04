//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/action/ActionLoop.hh
//! \sa test/celeritas/global/Stepper.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"
#include "corecel/data/ObserverPtr.hh"
#include "corecel/sys/ActionGroups.hh"
#include "corecel/sys/ScopedProfiling.hh"

#include "ActionTimesState.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
//! Nullable pointer to the action times of a state
template<MemSpace M>
using ActionTimesStatePtr = ObserverPtr<ActionTimesState<M>, MemSpace::host>;

//---------------------------------------------------------------------------//
//! Default predicate: never skip an action
struct NeverSkipAction
{
    template<class A>
    constexpr bool operator()(A const&) const
    {
        return false;
    }
};

//---------------------------------------------------------------------------//
//! Default post-action callback: do nothing
struct NoPostAction
{
    template<class A>
    constexpr void operator()(A const&) const
    {
    }
};

//---------------------------------------------------------------------------//
/*!
 * Execute all step actions in order, with profiling and optional timing.
 *
 * This is the common inner loop of the core \c ActionSequence and the
 * \c optical::Transporter , which operate on different track types (core and
 * optical) and so are templated on the params/state classes.
 *
 * Each action is wrapped in a profiling range and, if \c times is not null,
 * its time is recorded: see \c ActionTimesStateBase for how the caller
 * records times and \c ActionTimesState for the host/device timing
 * semantics.
 *
 * \param actions Action groups whose step actions are executed in order
 * \param params Shared problem data passed to each action
 * \param state Stream-local state passed to each action
 * \param times Action times for the memory space of the state, on which
 *   \c begin_step has been called (null if timing is disabled)
 * \param skip Predicate: return \c true to skip the given action
 * \param post Callback after each executed action (outside the timed
 *   interval if it calls \c times->start() before returning)
 */
template<class P,
         template<MemSpace> class S,
         MemSpace M,
         class SkipF = NeverSkipAction,
         class PostF = NoPostAction>
void execute_step_actions(ActionGroups<P, S> const& actions,
                          P const& params,
                          S<M>& state,
                          ActionTimesStatePtr<M> times,
                          SkipF skip = {},
                          PostF post = {})
{
    for (auto const& sp_action : actions.step())
    {
        auto const& action = *sp_action;
        if (skip(action))
        {
            continue;
        }
        ScopedProfiling profile_this{action.label()};
        action.step(params, state);
        if (times)
        {
            times->stop(action.action_id());
        }
        post(action);
    }
}

//---------------------------------------------------------------------------//
/*!
 * Execute all end-of-transport actions in order with profiling.
 *
 * \param actions Action groups whose end-of-transport actions are executed
 * \param params Shared problem data passed to each action
 * \param state Stream-local state passed to each action
 */
template<class P, template<MemSpace> class S, MemSpace M>
void execute_end_transport_actions(
    ActionGroups<P, S> const& actions, P const& params, S<M>& state)
{
    for (auto const& sp_action : actions.end_transport())
    {
        ScopedProfiling profile_this{sp_action->label()};
        sp_action->end_transport(params, state);
    }
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
