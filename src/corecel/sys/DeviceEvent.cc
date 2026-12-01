//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/sys/DeviceEvent.cc
//---------------------------------------------------------------------------//
// NOTE: runtime API *must* be included before header
#include "corecel/DeviceRuntimeApi.hh"
//------------------------------------//
#include "DeviceEvent.hh"
//------------------------------------//
#include <iostream>

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"

#include "Device.hh"
#include "Stream.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Internal implementation holding the native CUDA/HIP event handle.
 */
struct DeviceEvent::Impl
{
    EventT event{nullptr};
    bool use_timing{false};
};

//---------------------------------------------------------------------------//
//! Destroy the event.
void DeviceEvent::ImplDeleter::operator()(Impl* impl) noexcept
{
    if constexpr (CELER_USE_DEVICE)
    {
        try
        {
            CELER_DEVICE_API_CALL(EventDestroy(impl->event));
            delete impl;
        }
        catch (RuntimeError const& e)
        {
            std::clog << "Failed to destroy event: " << e.what() << std::endl;
        }
        catch (...)
        {
            std::clog << "Failed to destroy event" << std::endl;
        }
    }
    else
    {
        CELER_ASSERT_UNREACHABLE();
    }
}

//---------------------------------------------------------------------------//
/*!
 * Construct a device event, optionally enabling timing.
 *
 * Events with timing disabled have lower overhead and are preferable for
 * synchronization. Timing must be enabled for both events passed to
 * \c query_elapsed_time .
 */
DeviceEvent::DeviceEvent(Device const& d, bool use_timing)
{
    if (d)
    {
        EventT event;
        CELER_DEVICE_API_CALL(EventCreateWithFlags(
            &event,
            use_timing ? CELER_DEVICE_API_SYMBOL(EventDefault)
                       : CELER_DEVICE_API_SYMBOL(EventDisableTiming)));
        impl_.reset(new Impl{event, use_timing});
    }
#if !CELER_USE_DEVICE
    CELER_DISCARD(use_timing);
#endif
    CELER_ENSURE(static_cast<bool>(*this) == static_cast<bool>(d));
}

//---------------------------------------------------------------------------//
/*!
 * Construct a null device event.
 */
DeviceEvent::DeviceEvent(std::nullptr_t)
{
    CELER_ENSURE(!*this);
}

//---------------------------------------------------------------------------//
/*!
 * Whether the event was constructed with timing enabled.
 *
 * A null event never has timing enabled.
 */
bool DeviceEvent::use_timing() const
{
    return impl_ && impl_->use_timing;
}

//---------------------------------------------------------------------------//
/*!
 * Get the native CUDA/HIP event handle.
 *
 * This provides direct access to the underlying event for advanced use cases.
 */
auto DeviceEvent::get() const -> EventT
{
    if (!impl_)
        return nullptr;

    return impl_->event;
}

//---------------------------------------------------------------------------//
/*!
 * Record this event on the stream.
 *
 * This captures the state of the stream at the point the event is recorded.
 * All operations enqueued on the stream before this call must complete before
 * the event is considered complete.
 */
void DeviceEvent::record(Stream const& s)
{
    CELER_EXPECT(*this);
    CELER_DEVICE_API_CALL(EventRecord(impl_->event, s.get()));
#if !CELER_USE_DEVICE
    CELER_DISCARD(s);
#endif
}

//---------------------------------------------------------------------------//
/*!
 * Query event status without blocking.
 *
 * \return true if all operations recorded before this event have completed,
 *         false if the event is still pending
 *
 * This is a non-blocking query that returns immediately. If an error occurs
 * during the query, the function will throw an exception.
 */
bool DeviceEvent::ready() const
{
    if (!*this)
        return true;

#if CELER_USE_DEVICE
    auto result = CELER_DEVICE_API_SYMBOL(EventQuery)(impl_->event);
    if (result == CELER_DEVICE_API_SYMBOL(ErrorNotReady))
    {
        return false;
    }
    else if (result == CELER_DEVICE_API_SYMBOL(Success))
    {
        return true;
    }
    CELER_RUNTIME_FAIL(CELER_DEVICE_PLATFORM_UPPER_STR,
                       CELER_DEVICE_API_SYMBOL(GetErrorString)(result),
                       "EventQuery");
#else
    CELER_ASSERT_UNREACHABLE();
#endif
}

//---------------------------------------------------------------------------//
/*!
 * Wait for the event to complete.
 *
 * This blocks the calling thread until all operations recorded before this
 * event have finished executing on the device. Use this to synchronize the
 * host with device operations.
 *
 * If the event is null, this is a no-op.
 */
void DeviceEvent::sync() const
{
    if (!*this)
        return;

    CELER_DEVICE_API_CALL(EventSynchronize(impl_->event));
}

//---------------------------------------------------------------------------//
// FREE FUNCTIONS
//---------------------------------------------------------------------------//
/*!
 * Query the device runtime for the elapsed time [s] between two events.
 *
 * Both events must have been constructed with \c DeviceEvent::with_timing ,
 * recorded, and completed: this does \em not synchronize. If \c stop (or \c
 * start ) is still pending, the runtime returns a "not ready" error, which is
 * thrown as a \c RuntimeError . Sync the later event first (all earlier
 * events on the same stream are then complete). The resolution is about half
 * a microsecond.
 *
 * \todo Return a \c Quantity -like type with a time unit that is separate
 * from the physics unit system, and use it for the \c StreamTimer and
 * action/step timer results.
 */
double query_elapsed_time(DeviceEvent const& start, DeviceEvent const& stop)
{
    CELER_EXPECT(start.use_timing() && stop.use_timing());
    CELER_EXPECT(start.ready() && stop.ready());

    float milliseconds{0};
    CELER_DEVICE_API_CALL(
        EventElapsedTime(&milliseconds, start.get(), stop.get()));
    return static_cast<double>(milliseconds) * 1e-3;
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
