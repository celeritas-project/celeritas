//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/detail/StepTransfer.t.hh
//! \sa celeritas/user/StepProcessor.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include "StepTransfer.hh"

#include <exception>
#include <utility>

#include "corecel/Assert.hh"
#include "corecel/io/Logger.hh"
#include "corecel/sys/Device.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Create the event for copying steps if a device is active.
 */
template<class O, class H, class D>
StepTransfer<O, H, D>::StepTransfer()
{
    if (celeritas::device())
    {
        // Create the event for copying steps
        copied_ = DeviceEvent{celeritas::device()};
    }
}

//---------------------------------------------------------------------------//
/*!
 * Wait for any pending device compaction or copy before releasing buffers.
 *
 * The count of selected steps and the compacted steps are asynchronously
 * copied into pinned memory owned by this class, so pending copies must
 * complete before that memory is freed (e.g., when an exception unwinds the
 * transporter mid-step).
 */
template<class O, class H, class D>
StepTransfer<O, H, D>::~StepTransfer()
{
    try
    {
        if (this->has_pending())
        {
            num_selected_.sync();
            copied_.sync();
        }
    }
    catch (std::exception const& e)
    {
        CELER_LOG_LOCAL(error) << "Failed to wait for pending step compaction "
                                  "or copy while destroying step transfer: "
                               << e.what();
    }
    catch (...)
    {
        CELER_LOG_LOCAL(error) << "Failed to wait for pending step compaction "
                                  "or copy while destroying step transfer: "
                                  "unknown exception";
    }
}

//---------------------------------------------------------------------------//
/*!
 * Copy steps generated on the CPU.
 *
 * The returned output is the same as \c output and is valid until the next
 * copy.
 */
template<class O, class H, class D>
auto StepTransfer<O, H, D>::copy(StepStateHostRef const& states)
    -> StepOutput const&
{
    CELER_EXPECT(!this->has_pending());

    copy_steps(&steps_, states);
    return steps_;
}

//---------------------------------------------------------------------------//
/*!
 * Allocate pinned host output for the largest possible device step.
 *
 * This \b must be called during setup, once the device step state exists and
 * before any device steps are processed, so that no pinned memory is
 * allocated while stepping: growing the output later would call
 * \c cudaHostAlloc and \c cudaFreeHost , which serialize CUDA API calls from
 * all host threads.
 */
template<class O, class H, class D>
void StepTransfer<O, H, D>::reserve(StepStateDeviceRef const& states)
{
    CELER_EXPECT(states);
    CELER_EXPECT(!this->has_pending());

    reserve_compacted_steps(&steps_, states);
    steps_reserved_ = true;
}

//---------------------------------------------------------------------------//
/*!
 * Enqueue compaction of device step data without synchronizing.
 *
 * The selection and compaction into the state's scratch space are enqueued on
 * the state's stream, along with a copy of the selected count to pinned host
 * memory. Deferring the data copy keeps host-side reconstruction and its
 * stream synchronization out of the device action sequence.
 *
 * The compaction waits on the device for any previous copy of the scratch
 * space, so the step that produces this data can be launched before that copy
 * completes. The pinned host output must have been allocated with \c reserve .
 */
template<class O, class H, class D>
void StepTransfer<O, H, D>::compact_async(StepStateDeviceRef const& states)
{
    CELER_EXPECT(states);
    CELER_EXPECT(this->scratch_state() == ScratchState::free);
    CELER_EXPECT(copied_);
    CELER_EXPECT(steps_reserved_);

    auto& stream = celeritas::device().stream(states.stream_id);
    // Don't overwrite the scratch space while it is being copied
    stream.wait(copied_);
    compact_steps_async(states, num_selected_);
    pending_device_steps_ = states;
}

//---------------------------------------------------------------------------//
/*!
 * Enqueue the copy of compacted device steps after their step completes.
 *
 * This waits for the compaction enqueued by \c compact_async , which has
 * already completed if the caller established device step completion. The
 * copy is enqueued on the memcpy stream without synchronizing. This does
 * nothing if no compacted steps are pending.
 *
 * The copy overwrites the output, so any previously copied steps \b must have
 * been taken (and processed) before this call.
 */
template<class O, class H, class D>
void StepTransfer<O, H, D>::copy_pending_async()
{
    if (this->scratch_state() == ScratchState::free)
    {
        return;
    }

    CELER_EXPECT(output_ == OutputState::empty);

    // The count is loaded after the compaction, so the host-observed load
    // also orders the copy after the compaction. Keep the steps pending until
    // then so the destructor waits on failure.
    num_selected_.sync();
    auto states = std::exchange(pending_device_steps_, {});
    auto& stream = celeritas::device().memcpy_stream(states.stream_id);
    try
    {
        copy_compacted_steps_async(
            &steps_, states, num_selected_.value(), stream);
    }
    catch (...)
    {
        // Don't leave partially enqueued copies writing into host buffers
        CELER_LOG_LOCAL(critical)
            << "Failed to enqueue copy of compacted steps: waiting for "
               "already enqueued copies before propagating the error";
        stream.sync();
        throw;
    }
    copied_.record(stream);
    output_ = OutputState::copied;
}

//---------------------------------------------------------------------------//
/*!
 * Wait for copied device steps and mark them as taken.
 *
 * This returns false if no copy is pending. After a true return, \c output
 * holds the copied steps until the next copy.
 */
template<class O, class H, class D>
bool StepTransfer<O, H, D>::take()
{
    if (output_ == OutputState::empty)
    {
        return false;
    }

    copied_.sync();
    output_ = OutputState::empty;
    return true;
}

//---------------------------------------------------------------------------//
/*!
 * Mark copied device steps as taken only if the copy has completed.
 *
 * This returns false if no copy is pending or if the copy is still in flight.
 */
template<class O, class H, class D>
bool StepTransfer<O, H, D>::try_take()
{
    if (output_ != OutputState::copied || !copied_.ready())
    {
        return false;
    }
    return this->take();
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
