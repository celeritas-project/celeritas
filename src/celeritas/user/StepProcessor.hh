//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/StepProcessor.hh
//---------------------------------------------------------------------------//
#pragma once

#include <utility>

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/data/AsyncSnapshot.hh"
#include "corecel/sys/DeviceEvent.hh"

#include "DetectorSteps.hh"
#include "OnloadData.hh"
#include "OnloadSteps.hh"
#include "StepData.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Transfer step-like data from the host or device and process it in batches.
 *
 * This holds the host-side output and the asynchronous device-to-host
 * pipeline. Steps are gathered during the step actions and processed later by
 * whoever completes the step, which passes the \em consumer of the steps: a
 * function-like object that is called with a nonempty batch
 * (<code>OutputT const&</code>) valid only for the duration of the call. The
 * consumer is called only inside \c process_copied_steps and
 * \c process_copied_steps_if_ready , which return the number of steps
 * processed.
 *
 * This class is instantiated in \c StepProcessor.cc for each combination of:
 * - \c OutputT : host-side output container (e.g. \c DetectorStepOutput )
 * - \c StateT : state data collection group (e.g. \c StepStateData )
 *
 * for which the free functions \c copy_steps , \c reserve_compacted_steps ,
 * \c compact_steps_async , and \c copy_compacted_steps_async are defined.
 *
 * Host step data is copied into the output immediately by \c copy_steps .
 * Device step data goes through three phases so that the device-to-host
 * transfer and the host processing can overlap with the next step:
 * 1. \b Compacted: \c compact_steps enqueues the selection and compaction of
 *    steps into the state's scratch space, along with an asynchronous copy of
 *    the number of selected steps to pinned host memory, without
 *    synchronizing. Because the enqueued kernels read the gathered step data,
 *    it may be overwritten only by work enqueued later on the same stream.
 * 2. \b Copied: once the producing step is complete, \c copy_pending_steps
 *    reads the number of selected steps and enqueues the copy of the
 *    compacted data to pinned host storage on the device's \c memcpy_stream ,
 *    without synchronizing. The next compaction makes the state's stream wait
 *    for this copy, so the next step can be launched immediately.
 * 3. \b Processed: \c process_copied_steps waits for the copy, or
 *    \c process_copied_steps_if_ready polls it, and then calls the consumer.
 *    This is the same for host steps, which are always ready.
 *
 * These phases move each step through two buffers, the device \em scratch
 * space and the pinned host \em output, which act as a two-stage pipeline:
 * step \em n+1 can be compacted in the scratch while step \em n is still
 * copied in the output, waiting to be processed.
 * \verbatim
                        compact_steps
   scratch:   free ------------------------> compacted
               ^                                 |
               +------ copy_pending_steps -------+
                                                 | (enqueues the copy)
                                                 v
   output:    empty <----------------------- copied
                  process_copied_steps[_if_ready]
   \endverbatim
 *
 * When the scratch is "free", the device may still be reading it for the
 * previous copy: the next compaction waits for that copy on the device. The
 * state is (scratch, output):
 * - \c copy_steps and \c reserve require (free, empty), i.e.,
 *   \c has_pending_steps is false;
 * - \c compact_steps requires that the scratch is free;
 * - \c copy_pending_steps does nothing if the scratch is free. Since the copy
 *   overwrites the output, it otherwise requires that the output is empty; and
 * - \c process_copied_steps and \c process_copied_steps_if_ready do nothing if
 *   the output is empty.
 *
 * \warning The next compaction waits only for this class's copy. Since all
 * callbacks of a \c StepCollector share the scratch space, no other callback
 * may compact into it with \c compact_steps_async while a copy is in flight,
 * or the copied data would be silently replaced with later step data.
 */
template<class OutputT, template<Ownership, MemSpace> class StateT>
class StepProcessor
{
  public:
    //!@{
    //! \name Type aliases
    using StepStateHostRef = StateT<Ownership::reference, MemSpace::host>;
    using StepStateDeviceRef = StateT<Ownership::reference, MemSpace::device>;
    //!@}

  public:
    // Construct without storage
    StepProcessor();

    // Wait for any pending device compaction or copy before releasing buffers
    ~StepProcessor();
    CELER_DELETE_COPY_MOVE(StepProcessor);

    // Copy host steps for later processing
    void copy_steps(StepStateHostRef const&);

    // Allocate pinned host output for the largest possible device step
    void reserve(StepStateDeviceRef const&);

    // Enqueue compaction of device steps without synchronizing
    void compact_steps(StepStateDeviceRef const&);

    // Enqueue the copy of compacted device steps after their step completes
    void copy_pending_steps();

    // Wait for and process copied steps
    template<class F>
    inline size_type process_copied_steps(F&& consume);

    // Process copied steps only if the copy has completed
    template<class F>
    inline size_type process_copied_steps_if_ready(F&& consume);

    //! Whether any step data is waiting to be copied or processed
    bool has_pending_steps() const noexcept
    {
        return this->scratch_state() != ScratchState::free
               || this->has_copied_steps();
    }

    //! Whether copied steps are waiting to be processed
    //! (the copy might still be in flight)
    bool has_copied_steps() const noexcept
    {
        return output_ != OutputState::empty;
    }

  private:
    //! State of the device scratch space (see the class documentation)
    enum class ScratchState
    {
        free,  //!< Available for the next compaction
        compacted,  //!< Holds compacted steps awaiting a copy
    };

    //! State of the pinned host output (see the class documentation)
    enum class OutputState
    {
        empty,  //!< Available for the next copy
        copied,  //!< Holds copied steps awaiting processing
    };

    //! Temporary CPU step information
    OutputT steps_;

    //! Device step data compacted in the scratch space, awaiting a copy
    StepStateDeviceRef pending_device_steps_;
    //! Number of compacted device steps, whose load completes the compaction
    AsyncSnapshot<size_type> num_selected_;
    //! Completion of the copy of compacted steps to \c steps_
    DeviceEvent copied_{nullptr};
    //! Whether \c steps_ holds copied steps awaiting processing
    OutputState output_{OutputState::empty};
    //! Whether \c steps_ is reserved for the largest possible device step
    bool steps_reserved_{false};

    //! State of the scratch space, derived from the pending step data
    ScratchState scratch_state() const noexcept
    {
        return pending_device_steps_ ? ScratchState::compacted
                                     : ScratchState::free;
    }
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Wait for and process copied steps.
 *
 * This does nothing if no copied steps are waiting. The consumer isn't called
 * if the batch is empty.
 *
 * \return Number of steps given to the consumer
 */
template<class OutputT, template<Ownership, MemSpace> class StateT>
template<class F>
size_type StepProcessor<OutputT, StateT>::process_copied_steps(F&& consume)
{
    if (!this->has_copied_steps())
    {
        return 0;
    }

    copied_.sync();
    output_ = OutputState::empty;
    if (!steps_)
    {
        return 0;
    }
    consume(std::as_const(steps_));
    return steps_.size();
}

//---------------------------------------------------------------------------//
/*!
 * Process copied steps only if the copy has completed.
 *
 * This does nothing if no copied steps are waiting or if the copy is still in
 * flight.
 *
 * \return Number of steps given to the consumer
 */
template<class OutputT, template<Ownership, MemSpace> class StateT>
template<class F>
size_type StepProcessor<OutputT, StateT>::process_copied_steps_if_ready(
    F&& consume)
{
    if (!this->has_copied_steps() || !copied_.ready())
    {
        return 0;
    }
    return this->process_copied_steps(std::forward<F>(consume));
}

//---------------------------------------------------------------------------//
// EXPLICIT INSTANTIATION
//---------------------------------------------------------------------------//

extern template class StepProcessor<DetectorStepOutput, StepStateData>;
extern template class StepProcessor<OnloadStepOutput, OnloadStateData>;

//---------------------------------------------------------------------------//
}  // namespace celeritas
