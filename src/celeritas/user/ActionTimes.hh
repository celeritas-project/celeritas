//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/ActionTimes.hh
//---------------------------------------------------------------------------//
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "corecel/Types.hh"
#include "corecel/data/AuxInterface.hh"
#include "corecel/data/AuxStateVec.hh"
#include "corecel/sys/Stopwatch.hh"
#include "corecel/sys/StreamTimer.hh"
#include "corecel/sys/ThreadId.hh"

namespace celeritas
{
class ActionRegistry;
struct ActionTimesState;
class AuxParamsRegistry;
class Stream;

//---------------------------------------------------------------------------//
/*!
 * Manage state data for accumulating action times.
 *
 * This class allocates thread-local state data that can be used to accumulate
 * the time of each step action on each stream over the run. Because the class
 * that invokes the sequence of step actions should be shared across threads,
 * the action times are stored as auxiliary data rather than locally in that
 * class.
 *
 * \todo Add an end-gather action to merge across states?
 */
class ActionTimes : public AuxParamsInterface
{
  public:
    //!@{
    //! \name Type aliases
    using SPActionRegistry = std::shared_ptr<ActionRegistry>;
    using SPAuxParamsRegistry = std::shared_ptr<AuxParamsRegistry>;
    using MapStrDbl = std::unordered_map<std::string, double>;
    //!@}

  public:
    // Construct and add to the aux registry
    static std::shared_ptr<ActionTimes> make_and_insert(
        SPActionRegistry const&, SPAuxParamsRegistry const&, std::string label);

    // Construct from ID, actions and label
    ActionTimes(AuxId, SPActionRegistry const&, std::string label);

    //!@{
    //! \name Aux interface

    //! Short name for the aux data
    std::string_view label() const final { return label_; }
    //! Index of this class instance in its registry
    AuxId aux_id() const final { return aux_id_; }
    // Build core state data for a stream
    UPState create_state(MemSpace, StreamId, size_type) const final;
    //!@}

    // Access the state
    ActionTimesState const& state(AuxStateVec const&) const;

    // Access the state (mutable)
    ActionTimesState& state(AuxStateVec&) const;

    // Create a map of action label to accumulated time
    MapStrDbl get_action_times(AuxStateVec const&) const;

    // Clear accumulated times
    void clear_action_times(AuxStateVec&) const;

  private:
    AuxId aux_id_;
    std::weak_ptr<ActionRegistry> action_reg_;
    std::string label_;
};

//---------------------------------------------------------------------------//
/*!
 * Accumulated action times on each thread.
 *
 * For a device state, \c device_timer records asynchronous event markers on
 * the state's stream; the elapsed times of completed intervals are moved into
 * \c accum_time by \c ActionTimer (at the start of each step) and included
 * by \c ActionTimes::get_action_times .
 */
struct ActionTimesState : public AuxStateInterface
{
    std::vector<double> accum_time;  //!< Flushed times [s]
    StreamTimer device_timer{nullptr};  //!< Null for host states
    StreamId stream_id;  //!< Stream for device timing
};

//---------------------------------------------------------------------------//
/*!
 * Time a sequence of step actions on host or device.
 *
 * This is constructed at the beginning of each step by the class that loops
 * over step actions (\c ActionSequence , \c optical::Transporter ). A
 * default-constructed timer is a null-op.
 *
 * - For a host state, a CPU stopwatch measures the wall time between \c start
 *   (or the previous \c stop ) and \c stop , and the result is added
 *   immediately.
 * - For a device state, \c StreamTimer records events on the state's stream
 *   without synchronizing. Construction flushes the intervals from the
 *   previous step, which synchronizes with the last event of that step:
 *   callers wait for the step's counters before starting the next step, so
 *   in practice this does not block.
 *
 * Call \c stop with the action ID after launching each action. If untimed
 * work (e.g., debug checking) is done between actions, call \c start before
 * the next action to exclude it.
 */
class ActionTimer
{
  public:
    // Construct a null timer
    ActionTimer() = default;

    // Flush previous device intervals and start timing
    explicit ActionTimer(ActionTimesState& state);

    // Begin a new interval, excluding work since the last marker
    inline void start();

    // End the interval and attribute it to an action
    inline void stop(ActionId id);

    //! Whether timing is enabled
    explicit operator bool() const { return state_ != nullptr; }

  private:
    ActionTimesState* state_{nullptr};
    Stream const* stream_{nullptr};
    Stopwatch get_time_;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Begin a new interval, excluding work since the last marker.
 */
void ActionTimer::start()
{
    if (!state_)
        return;

    if (stream_)
    {
        state_->device_timer.start(*stream_);
    }
    else
    {
        get_time_ = {};
    }
}

//---------------------------------------------------------------------------//
/*!
 * End the interval and attribute it to an action.
 */
void ActionTimer::stop(ActionId id)
{
    CELER_EXPECT(id);
    if (!state_)
        return;

    if (stream_)
    {
        state_->device_timer.stop(*stream_, id.unchecked_get());
    }
    else
    {
        CELER_ASSERT(id < state_->accum_time.size());
        state_->accum_time[id.unchecked_get()] += std::move(get_time_)();
    }
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
