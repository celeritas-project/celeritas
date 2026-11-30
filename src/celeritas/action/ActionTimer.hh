//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/action/ActionTimer.hh
//! \sa test/celeritas/global/Stepper.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <vector>

#include "corecel/Assert.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"
#include "corecel/data/AuxInterface.hh"
#include "corecel/sys/Stopwatch.hh"
#include "corecel/sys/StreamTimer.hh"
#include "corecel/sys/ThreadId.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
class Stream;

//---------------------------------------------------------------------------//
/*!
 * Accumulated action times on a stream, independent of memory space.
 *
 * Times that have already been accumulated are stored in \c accum_time ,
 * indexed by action ID. Derived classes may also have \em pending times (from
 * asynchronous device intervals) that are included when the times are read.
 */
class ActionTimesStateBase : public AuxStateInterface
{
  public:
    //!@{
    //! \name Type aliases
    using VecDbl = std::vector<double>;
    using SpanDbl = Span<double>;
    //!@}

  public:
    //! Accumulated times [s]
    VecDbl accum_time;

    // Get the accumulated times, waiting for pending times
    VecDbl get_times() const;

    // Get the accumulated times, waiting for pending times, and reset
    VecDbl exchange_times();

    // Add pending times [s] to the given array
    virtual void add_pending(SpanDbl accum) const = 0;

    // Move pending times into the accumulated times
    virtual void flush_pending() = 0;

  protected:
    // Construct with the number of actions
    explicit ActionTimesStateBase(size_type num_actions);
};

//---------------------------------------------------------------------------//
/*!
 * Accumulated action times for a memory space.
 */
template<MemSpace M>
class ActionTimesState;

//---------------------------------------------------------------------------//
/*!
 * Accumulated host action times.
 *
 * Host times are accumulated immediately, so there are never pending times.
 */
template<>
class ActionTimesState<MemSpace::host> final : public ActionTimesStateBase
{
  public:
    // Construct with the number of actions
    explicit ActionTimesState(size_type num_actions);

    //! No times are pending on host
    void add_pending(SpanDbl) const final {}
    //! No times are pending on host
    void flush_pending() final {}
};

//---------------------------------------------------------------------------//
/*!
 * Accumulated device action times.
 *
 * The \c timer records asynchronous event markers on the state's stream.
 * Pending times are moved into \c accum_time at the start of each step (by
 * \c ActionTimer ) and when the times are read.
 */
template<>
class ActionTimesState<MemSpace::device> final : public ActionTimesStateBase
{
  public:
    // Construct with the number of actions and the stream to time
    ActionTimesState(size_type num_actions, StreamId sid);

    // Add pending times, waiting for the last recorded marker
    void add_pending(SpanDbl accum) const final;
    // Move pending times into the accumulated times
    void flush_pending() final;

    //! Event timer for the stream
    StreamTimer timer;
    //! Stream on which actions are launched
    StreamId stream_id;
};

//---------------------------------------------------------------------------//
/*!
 * Time a sequence of step actions.
 *
 * This is constructed at the beginning of each step by the class that loops
 * over step actions (\c ActionSequence , \c optical::Transporter ) and is
 * specialized on the memory space of the state. A default-constructed timer
 * is a null-op.
 *
 * Call \c stop with the action ID after launching each action. If untimed
 * work (e.g., debug checking) is done between actions, call \c start before
 * the next action to exclude it.
 */
template<MemSpace M>
class ActionTimer;

//---------------------------------------------------------------------------//
/*!
 * Time a sequence of step actions on host.
 *
 * A CPU stopwatch measures the wall time between \c start (or the previous
 * \c stop ) and \c stop , and the result is added immediately.
 */
template<>
class ActionTimer<MemSpace::host>
{
  public:
    //!@{
    //! \name Type aliases
    using StateT = ActionTimesState<MemSpace::host>;
    //!@}

  public:
    //! Construct a null timer
    ActionTimer() = default;

    //! Start timing
    explicit ActionTimer(StateT& state) : state_{&state} {}

    // Begin a new interval, excluding work since the last stop
    inline void start();

    // End the interval and attribute it to an action
    inline void stop(ActionId id);

    //! Whether timing is enabled
    explicit operator bool() const { return state_ != nullptr; }

  private:
    StateT* state_{nullptr};
    Stopwatch get_time_;
};

//---------------------------------------------------------------------------//
/*!
 * Time a sequence of step actions on device.
 *
 * The state's \c StreamTimer records events on the state's stream without
 * synchronizing. Construction flushes the intervals from the previous step,
 * which synchronizes with the last event of that step: callers wait for the
 * step's counters before starting the next step, so in practice this does
 * not block. The intervals from the final step are read when the accumulated
 * times are requested (see \c ActionTimesStateBase::get_times ).
 *
 * The stream is looked up from the state's stream ID at construction rather
 * than stored in the state, since the device streams may be recreated (e.g.,
 * between tests) during the lifetime of the state.
 */
template<>
class ActionTimer<MemSpace::device>
{
  public:
    //!@{
    //! \name Type aliases
    using StateT = ActionTimesState<MemSpace::device>;
    //!@}

  public:
    //! Construct a null timer
    ActionTimer() = default;

    // Flush the previous step's intervals and start timing
    explicit ActionTimer(StateT& state);

    // Begin a new interval, excluding work since the last marker
    inline void start();

    // End the interval and attribute it to an action
    inline void stop(ActionId id);

    //! Whether timing is enabled
    explicit operator bool() const { return state_ != nullptr; }

  private:
    StateT* state_{nullptr};
    Stream const* stream_{nullptr};
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Begin a new interval, excluding work since the last stop.
 */
void ActionTimer<MemSpace::host>::start()
{
    if (state_)
    {
        get_time_ = {};
    }
}

//---------------------------------------------------------------------------//
/*!
 * End the interval and attribute it to an action.
 */
void ActionTimer<MemSpace::host>::stop(ActionId id)
{
    CELER_EXPECT(id);
    if (state_)
    {
        CELER_ASSERT(id < state_->accum_time.size());
        state_->accum_time[id.unchecked_get()] += std::move(get_time_)();
    }
}

//---------------------------------------------------------------------------//
/*!
 * Begin a new interval, excluding work since the last marker.
 */
void ActionTimer<MemSpace::device>::start()
{
    if (state_)
    {
        state_->timer.start(*stream_);
    }
}

//---------------------------------------------------------------------------//
/*!
 * End the interval and attribute it to an action.
 */
void ActionTimer<MemSpace::device>::stop(ActionId id)
{
    CELER_EXPECT(id);
    if (state_)
    {
        state_->timer.stop(*stream_, TimerId{id.unchecked_get()});
    }
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
