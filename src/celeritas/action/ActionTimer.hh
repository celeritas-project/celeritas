//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/action/ActionTimer.hh
//! \sa test/celeritas/global/Stepper.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Assert.hh"
#include "corecel/Types.hh"

#include "ActionTimesState.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Temporary handle for timing a sequence of step actions.
 *
 * This is constructed at the beginning of each step by the class that loops
 * over step actions (\c ActionSequence , \c optical::Transporter ) and passed
 * to \c execute_step_actions . It holds a non-owning pointer to the
 * memory-space-specific \c ActionTimesState aux data, so it must not outlive
 * the step (or the state). A default-constructed timer is a null-op.
 *
 * The timer provides the same interface for both memory spaces by forwarding
 * to the state, which implements the timing: a CPU stopwatch on host, and
 * asynchronous stream events on device. Only this class can record times in
 * the state.
 *
 * Call \c stop with the action ID after launching each action. If untimed
 * work (e.g., debug checking) is done between actions, call \c start before
 * the next action to exclude it.
 */
template<MemSpace M>
class ActionTimer
{
  public:
    //!@{
    //! \name Type aliases
    using StateT = ActionTimesState<M>;
    //!@}

  public:
    //! Construct a null timer
    ActionTimer() = default;

    // Begin timing a step
    explicit inline ActionTimer(StateT& state);

    // Begin a new interval, excluding work since the last stop
    inline void start();

    // End the interval and attribute it to an action
    inline void stop(ActionId id);

    //! Whether timing is enabled
    explicit operator bool() const { return state_ != nullptr; }

  private:
    StateT* state_{nullptr};
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Begin timing a step.
 *
 * On device, this flushes the previous step's intervals (see
 * \c ActionTimesState<MemSpace::device> ).
 */
template<MemSpace M>
ActionTimer<M>::ActionTimer(StateT& state) : state_{&state}
{
    state_->begin_step();
}

//---------------------------------------------------------------------------//
/*!
 * Begin a new interval, excluding work since the last stop.
 */
template<MemSpace M>
void ActionTimer<M>::start()
{
    if (state_)
    {
        state_->start();
    }
}

//---------------------------------------------------------------------------//
/*!
 * End the interval and attribute it to an action.
 */
template<MemSpace M>
void ActionTimer<M>::stop(ActionId id)
{
    CELER_EXPECT(id);
    if (state_)
    {
        state_->stop(id);
    }
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
