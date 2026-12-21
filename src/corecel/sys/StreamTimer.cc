//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/sys/StreamTimer.cc
//---------------------------------------------------------------------------//
// NOTE: runtime API must be included before DeviceEvent.hh for unity builds
#include "corecel/DeviceRuntimeApi.hh"  // IWYU pragma: keep
//------------------------------------//
#include <algorithm>

#include "corecel/Assert.hh"
#include "corecel/cont/Range.hh"

#include "Device.hh"
#include "StreamTimer.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct with an active device and one of its streams.
 *
 * All markers are recorded on \c d.stream(sid) .
 */
StreamTimer::StreamTimer(Device const& d, StreamId sid)
    : device_{&d}, stream_id_{sid}
{
    CELER_EXPECT(d);
    CELER_EXPECT(sid < d.num_streams());
}

//---------------------------------------------------------------------------//
/*!
 * Begin a new interval at the current point in the stream.
 *
 * Any work enqueued on the stream between the previous marker and this one
 * is not attributed to any timer ID.
 */
void StreamTimer::start()
{
    this->record(TimerId{});
}

//---------------------------------------------------------------------------//
/*!
 * End the interval since the last marker and attribute it to an ID.
 *
 * \pre \c start must have been called since the last \c flush or \c clear .
 */
void StreamTimer::stop(TimerId id)
{
    CELER_EXPECT(!ids_.empty());
    CELER_EXPECT(id);
    this->record(id);
    ++num_pending_;
    end_id_ = std::max(end_id_, id.unchecked_get() + 1);
}

//---------------------------------------------------------------------------//
/*!
 * Block until complete, add pending elapsed times, and clear them.
 *
 * The time of each pending interval is added to the element of \c accum
 * indexed by its timer ID, which must be large enough for every pending ID.
 * This synchronizes with the \em last recorded marker only. Flushing a timer
 * with no pending intervals (e.g., at the beginning of the first step) just
 * clears it.
 *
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
 */
void StreamTimer::flush(SpanDbl accum)
{
    CELER_EXPECT(!accum.empty());
    CELER_EXPECT(end_id_ <= accum.size());

    if (num_pending_ > 0)
    {
        CELER_ASSERT(ids_.size() >= 2 && ids_.size() <= events_.size());

        // Wait for the last recorded marker, after which all earlier ones are
        // complete. The pool may hold later (stale) events from an earlier,
        // longer sequence, so this is not necessarily events_.back().
        events_[ids_.size() - 1].sync();
        for (auto i : range(size_type{1}, size_type(ids_.size())))
        {
            if (TimerId id = ids_[i])
            {
                // This interval ends a measured section (not a start-only
                // sentinel)
                accum[id.unchecked_get()]
                    += query_elapsed_time(events_[i - 1], events_[i]);
            }
        }
    }
    this->clear();
}

//---------------------------------------------------------------------------//
/*!
 * Discard pending intervals.
 *
 * The event pool is kept for reuse.
 */
void StreamTimer::clear()
{
    ids_.clear();
    num_pending_ = 0;
    end_id_ = 0;
}

//---------------------------------------------------------------------------//
/*!
 * Record a marker on the timer's stream, creating a new event if needed.
 */
void StreamTimer::record(TimerId id)
{
    Stream const& s = device_->stream(stream_id_);
    auto i = ids_.size();
    if (i == events_.size())
    {
        events_.push_back(DeviceEvent::with_timing(*device_));
    }
    events_[i].record(s);
    ids_.push_back(id);
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
