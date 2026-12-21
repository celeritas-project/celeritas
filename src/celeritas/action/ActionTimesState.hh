//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/action/ActionTimesState.hh
//! \sa test/celeritas/global/Stepper.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <vector>

#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"
#include "corecel/data/AuxInterface.hh"
#include "corecel/sys/Stopwatch.hh"
#include "corecel/sys/StreamTimer.hh"
#include "corecel/sys/ThreadId.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Accumulated action times on a stream, independent of memory space.
 *
 * The accumulated times [s] are indexed by action ID. Times are recorded by
 * the class that loops over the step actions (\c ActionSequence ,
 * \c optical::Transporter ): it calls \c begin_step at the start of each
 * step, then passes a pointer to the state (null if timing is disabled) to
 * \c execute_step_actions , which calls \c stop with the action ID after
 * launching each action. If untimed work (e.g., debug checking) is done
 * between actions, \c start begins a new interval that excludes it.
 *
 * The recording functions are virtual so that the interface is the same for
 * both memory spaces, but the memory-space-specific classes are \c final :
 * callers hold the derived type, so the calls are not dispatched virtually.
 * Derived classes may also hold \em pending times (from asynchronous device
 * intervals) that are flushed into the accumulated times before they are
 * read.
 *
 * There are two ways to read the times, through \c ActionTimes :
 * - \c get_times (via \c ActionTimes::get_action_times ) flushes the pending
 *   times and returns the times accumulated over the lifetime of the state.
 *   Core transport uses it: \c ActionSequence::get_action_times is called by
 *   celer-sim (\c Transporter::accum_action_times , at the end of each event
 *   or run) and by accel (\c LocalTransporter::GetActionTime ); optical
 *   transport uses it through \c optical::Transporter::get_action_times and
 *   \c OpticalCollector::get_action_times (celer-sim, accel's
 *   \c LocalOpticalGenOffload and \c LocalOpticalTrackOffload ). These callers
 *   report run totals and may read them more than once, so reading must not
 *   reset the times.
 * - \c exchange_times (via \c ActionTimes::exchange_action_times ) flushes,
 *   returns, and resets the times. The standalone \c optical::Runner uses it
 *   (through \c optical::Transporter::exchange_action_times ) so that each
 *   call reports only the time spent in that call, even though the state is
 *   reused across calls.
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
    //!@{
    //! \name Recording

    //! Start timing a step
    virtual void begin_step() = 0;
    //! Begin a new interval, excluding work since the last stop
    virtual void start() = 0;
    //! End the interval and attribute it to an action
    virtual void stop(ActionId id) = 0;
    //!@}

    // Flush pending times and get the accumulated times [s]
    VecDbl const& get_times();

    // Flush pending times, get the accumulated times [s], and reset them
    VecDbl exchange_times();

  protected:
    // Construct with the number of actions
    explicit ActionTimesStateBase(size_type num_actions);

    //! Access accumulated times for derived classes
    SpanDbl accum_time() { return make_span(accum_time_); }

  private:
    VecDbl accum_time_;

    // Move pending times into the accumulated times
    virtual void flush_pending() = 0;
};

//---------------------------------------------------------------------------//
/*!
 * Accumulated action times for a memory space.
 *
 * Each specialization implements the recording functions of
 * \c ActionTimesStateBase for its memory space.
 */
template<MemSpace M>
class ActionTimesState;

//---------------------------------------------------------------------------//
/*!
 * Accumulated host action times.
 *
 * A CPU stopwatch measures the wall time between \c start (or the previous
 * \c stop ) and \c stop , and the result is added immediately, so there are
 * never pending times.
 */
template<>
class ActionTimesState<MemSpace::host> final : public ActionTimesStateBase
{
  public:
    // Construct with the number of actions
    explicit ActionTimesState(size_type num_actions);

    //! Start timing a step
    void begin_step() final { this->start(); }
    //! Begin a new interval
    void start() final { get_time_ = {}; }
    // End the interval and attribute it to an action
    void stop(ActionId id) final;

  private:
    Stopwatch get_time_;

    //! No times are pending on host
    void flush_pending() final {}
};

//---------------------------------------------------------------------------//
/*!
 * Accumulated device action times.
 *
 * A \c StreamTimer records asynchronous event markers on the state's stream
 * without synchronizing. Beginning a step flushes the intervals of the
 * previous step, which synchronizes with the last event of that step: callers
 * wait for the step's counters before starting the next step, so in practice
 * this does not block. The intervals of the final step are flushed when the
 * times are read (see \c ActionTimesStateBase ).
 */
template<>
class ActionTimesState<MemSpace::device> final : public ActionTimesStateBase
{
  public:
    // Construct with the number of actions and the stream to time
    ActionTimesState(size_type num_actions, StreamId sid);

    // Flush the previous step's intervals and start timing
    void begin_step() final;
    // Begin a new interval, excluding work since the last marker
    void start() final;
    // End the interval and attribute it to an action
    void stop(ActionId id) final;

  private:
    StreamTimer timer_;

    // Move pending times into the accumulated times
    void flush_pending() final;
};

//---------------------------------------------------------------------------//
}  // namespace celeritas
