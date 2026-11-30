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
 * Construct with an active device.
 */
StreamTimer::StreamTimer(Device const& d) : device_{&d}
{
    CELER_EXPECT(d);
}

//---------------------------------------------------------------------------//
/*!
 * Begin a new interval at the current point in the stream.
 *
 * Any work enqueued on the stream between the previous marker and this one
 * is not attributed to any timer ID.
 */
void StreamTimer::start(Stream const& s)
{
    this->record(s, TimerId{});
}

//---------------------------------------------------------------------------//
/*!
 * End the interval since the last marker and attribute it to an ID.
 *
 * \pre \c start must have been called since the last \c flush or \c clear .
 */
void StreamTimer::stop(Stream const& s, TimerId id)
{
    CELER_EXPECT(!ids_.empty());
    CELER_EXPECT(id);
    this->record(s, id);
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
                accum[id.unchecked_get()]
                    += query_elapsed_time(events_[i - 1], events_[i]);
            }
            // Otherwise this is a start marker: the preceding interval is
            // untimed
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
 * Record a marker on the stream, creating a new event if needed.
 */
void StreamTimer::record(Stream const& s, TimerId id)
{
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
