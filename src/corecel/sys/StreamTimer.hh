//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/sys/StreamTimer.hh
//---------------------------------------------------------------------------//
#pragma once

#include <vector>

#include "corecel/Macros.hh"
#include "corecel/OpaqueId.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"

#include "DeviceEvent.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
class Device;
class Stream;

//! Index of an accumulated time in a \c StreamTimer
using TimerId = OpaqueId<struct Timer_>;

//---------------------------------------------------------------------------//
/*!
 * Asynchronously accumulate the device time of labeled intervals on a stream.
 *
 * The timer records a chain of timing-enabled \c DeviceEvent markers on a
 * stream without synchronizing. Each \c stop marker ends an interval that
 * began at the previous marker and attributes the elapsed device time between
 * them to a \c TimerId (e.g., corresponding to an action ID). A \c start
 * marker begins a new interval without attributing time, which excludes any
 * work enqueued since the previous marker. Consecutive \c stop calls share
 * markers, so timing \em N back-to-back intervals takes \em N + 1 events.
 *
 * Elapsed times are only read in \c flush , which blocks until the last
 * recorded marker is complete, adds the pending times, and clears them. The
 * timer never reads them on its own: the owner must call \c flush after the
 * last interval (e.g., when the accumulated times are requested at the end of
 * a run). Intervals that are pending when the timer is cleared or destroyed
 * are discarded.
 *
 * The backing \c DeviceEvent objects have the lifetime of the timer and are
 * reused after \c flush or \c clear , since they may be expensive to create
 * and destroy. A single timer should therefore be used across sequential
 * iterations (e.g., steps) so that recording does not allocate in a steady
 * state.
 *
 * The measured time of an interval is the elapsed \em device time between
 * the two markers: it includes kernel execution and any device idle time
 * between them (e.g., if the host was slow to launch the next kernel) but
 * excludes host time that overlaps with earlier device work.
 *
 * \par Example
 * \code
  StreamTimer timer{device()};
  std::vector<double> accum(num_actions);
  for (auto step : range(num_steps))
  {
      timer.flush(make_span(accum));  // Previous step is already complete
      timer.start(stream);
      for (auto const& action : actions)
      {
          action.launch_async(stream);
          timer.stop(stream, TimerId{action.id()});
      }
      wait_for_step_results();
  }
  timer.flush(make_span(accum));  // Final step
 * \endcode
 *
 * The device must be active to construct a timer.
 *
 * \todo Accumulate into a \c Quantity -like time type rather than raw
 * seconds (see \c query_elapsed_time ).
 *
 * \internal
 * The timer ID of each marker recorded since the last flush is stored in
 * \c ids_ (a null ID for a \c start marker), and the corresponding event is
 * the same index of \c events_ . The time between events \em i - 1 and \em i
 * is attributed to \c ids_[i] unless that is null. The event pool may be
 * longer than \c ids_ if an earlier flushed sequence had more markers, so
 * the most recent marker is \c events_[ids_.size() - 1] rather than
 * \c events_.back() . For example, with action IDs \em a , \em b , \em c :
 *
 * - \c start ; \c stop(a) ; \c stop(b) :
 *   \code
     ids_    = {null, a, b}
     events_ = {e0, e1, e2}
     a += e1 - e0;  b += e2 - e1
 *   \endcode
 * - \c start ; \c stop(a) ; (untimed work) \c start ; \c stop(c) ;
 *   \c stop(a) :
 *   \code
     ids_    = {null, a, null, c, a}
     events_ = {e0, e1, e2, e3, e4}
     a += e1 - e0;  (e2 - e1 is discarded);  c += e3 - e2;  a += e4 - e3
 *   \endcode
 * - After flushing the previous example, \c start ; \c stop(b) :
 *   \code
     ids_    = {null, b}
     events_ = {e0, e1, e2, e3, e4}  // e2..e4 are idle until reused
     b += e1 - e0
 *   \endcode
 * \endinternal
 */
class StreamTimer
{
  public:
    //!@{
    //! \name Type aliases
    using SpanDbl = Span<double>;
    //!@}

  public:
    // Construct with an active device
    explicit StreamTimer(Device const& d);

    // Begin a new interval at the current point in the stream
    void start(Stream const& s);

    // End the interval since the last marker and attribute it to an ID
    void stop(Stream const& s, TimerId id);

    // Number of stop markers whose time has not been flushed
    inline size_type num_pending() const;

    // Block until complete, add pending elapsed times [s], and clear them
    void flush(SpanDbl accum);

    // Discard pending intervals
    void clear();

  private:
    Device const* device_;
    std::vector<DeviceEvent> events_;
    //! Timer ID of each recorded marker (null for a start marker)
    std::vector<TimerId> ids_;
    size_type num_pending_{0};
    //! One past the largest pending timer ID
    size_type end_id_{0};

    void record(Stream const& s, TimerId id);
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Number of stop markers whose time has not been flushed.
 */
size_type StreamTimer::num_pending() const
{
    return num_pending_;
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
