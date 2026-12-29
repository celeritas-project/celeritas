//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/StepProcessor.cc
//---------------------------------------------------------------------------//
#include "StepProcessor.hh"

#include <exception>
#include <optional>
#include <utility>

#include "corecel/Assert.hh"
#include "corecel/io/Logger.hh"
#include "corecel/sys/Device.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct without storage.
 *
 * If a device is active, this creates the event for copying device steps.
 */
template<class OutputT, template<Ownership, MemSpace> class StateT>
StepProcessor<OutputT, StateT>::StepProcessor()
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
 * transporter mid-step). Any steps that haven't been processed are lost, which
 * is reported as an error.
 */
template<class OutputT, template<Ownership, MemSpace> class StateT>
StepProcessor<OutputT, StateT>::~StepProcessor()
{
    try
    {
        if (this->has_pending_steps())
        {
            num_selected_.sync();
            copied_.sync();

            size_type num_lost{0};
            if (has_unprocessed_steps_)
            {
                num_lost += steps_.size();
            }
            if (pending_device_steps_)
            {
                num_lost += num_selected_.value();
            }
            if (num_lost > 0)
            {
                CELER_LOG_LOCAL(error)
                    << "Lost " << num_lost
                    << " unprocessed steps while destroying step processor";
            }
        }
    }
    catch (std::exception const& e)
    {
        CELER_LOG_LOCAL(error) << "Failed to wait for pending step compaction "
                                  "or copy while destroying step processor: "
                               << e.what();
    }
    catch (...)
    {
        CELER_LOG_LOCAL(error) << "Failed to wait for pending step compaction "
                                  "or copy while destroying step processor: "
                                  "unknown exception";
    }
}

//---------------------------------------------------------------------------//
/*!
 * Copy steps generated on the CPU for later processing.
 */
template<class OutputT, template<Ownership, MemSpace> class StateT>
void StepProcessor<OutputT, StateT>::copy_steps(StepStateHostRef const& states)
{
    CELER_EXPECT(!this->has_pending_steps());

    // The member function hides the free function
    celeritas::copy_steps(&steps_, states);
    has_unprocessed_steps_ = true;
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
template<class OutputT, template<Ownership, MemSpace> class StateT>
void StepProcessor<OutputT, StateT>::reserve(StepStateDeviceRef const& states)
{
    CELER_EXPECT(states);
    CELER_EXPECT(!this->has_pending_steps());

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
template<class OutputT, template<Ownership, MemSpace> class StateT>
void StepProcessor<OutputT, StateT>::compact_steps(
    StepStateDeviceRef const& states)
{
    CELER_EXPECT(states);
    CELER_EXPECT(!pending_device_steps_);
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
 * This waits for the compaction enqueued by \c compact_steps , which has
 * already completed if the caller established device step completion. The
 * copy is enqueued on the memcpy stream without synchronizing. This does
 * nothing if no compacted steps are pending.
 *
 * The copy overwrites the output, so any previously copied steps \b must have
 * been processed before this call.
 */
template<class OutputT, template<Ownership, MemSpace> class StateT>
void StepProcessor<OutputT, StateT>::copy_pending_steps()
{
    if (!pending_device_steps_)
    {
        return;
    }

    CELER_EXPECT(!has_unprocessed_steps_);

    // The count is loaded after the compaction, so the host-observed load
    // also orders the copy after the compaction. Keep the steps pending until
    // then so the destructor waits on failure.
    num_selected_.sync();
    auto states = *std::exchange(pending_device_steps_, std::nullopt);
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
    has_unprocessed_steps_ = true;
}

//---------------------------------------------------------------------------//
// EXPLICIT INSTANTIATION
//---------------------------------------------------------------------------//

template class StepProcessor<DetectorStepOutput, StepStateData>;
template class StepProcessor<OnloadStepOutput, OnloadStateData>;

//---------------------------------------------------------------------------//
}  // namespace celeritas
