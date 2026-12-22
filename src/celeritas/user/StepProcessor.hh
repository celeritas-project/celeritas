//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/StepProcessor.hh
//---------------------------------------------------------------------------//
#pragma once

#include <memory>

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/data/AsyncSnapshot.hh"
#include "corecel/sys/DeviceEvent.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Interface for using batches of steps in host storage.
 *
 * The call operator is given a nonempty batch of steps that is valid only for
 * the duration of the call.
 *
 * \tparam OutputT Host-side output container (e.g. \c DetectorStepOutput )
 */
template<class OutputT>
class StepConsumerInterface
{
  public:
    virtual ~StepConsumerInterface() = default;

    //! Process a batch of steps
    virtual void operator()(OutputT const&) = 0;

  protected:
    StepConsumerInterface() = default;
    CELER_DEFAULT_COPY_MOVE(StepConsumerInterface);
};

//---------------------------------------------------------------------------//
/*!
 * Transfer step-like data from the host or device and process it in batches.
 *
 * This holds the host-side output and the asynchronous device-to-host
 * pipeline, passes each nonempty batch of steps to the consumer it owns, and
 * counts the steps. It is instantiated in \c StepProcessor.cc for each
 * combination of:
 * - \c OutputT : host-side output container (e.g. \c DetectorStepOutput )
 * - \c StateT : state data collection group (e.g. \c StepStateData )
 *
 * for which the free functions \c copy_steps , \c reserve_compacted_steps ,
 * \c compact_steps_async , and \c copy_compacted_steps_async are defined.
 *
 * Host step data is copied and processed immediately by \c process_steps .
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
 * - \c process_steps , \c reserve , and \c exchange_count require (free,
 *   empty), i.e., \c has_pending_steps is false;
 * - \c compact_steps requires that the scratch is free;
 * - \c copy_pending_steps does nothing if the scratch is free. Since the copy
 *   overwrites the output, it processes any previously copied steps first; and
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
    using Consumer = StepConsumerInterface<OutputT>;
    using UPConsumer = std::unique_ptr<Consumer>;
    using StepStateHostRef = StateT<Ownership::reference, MemSpace::host>;
    using StepStateDeviceRef = StateT<Ownership::reference, MemSpace::device>;
    //!@}

  public:
    // Construct with the consumer of the steps
    explicit StepProcessor(UPConsumer consume);

    // Wait for any pending device compaction or copy before releasing buffers
    ~StepProcessor();
    CELER_DELETE_COPY_MOVE(StepProcessor);

    // Copy and process host steps
    void process_steps(StepStateHostRef const&);

    // Allocate pinned host output for the largest possible device step
    void reserve(StepStateDeviceRef const&);

    // Enqueue compaction of device steps without synchronizing
    void compact_steps(StepStateDeviceRef const&);

    // Enqueue the copy of compacted device steps after their step completes
    void copy_pending_steps();

    // Wait for and process copied device steps
    void process_copied_steps();

    // Process copied device steps only if the copy has completed
    void process_copied_steps_if_ready();

    // Get and reset the number of processed steps
    size_type exchange_count();

    //! Whether device step data is pending
    bool has_pending_steps() const noexcept
    {
        return this->scratch_state() != ScratchState::free
               || this->has_copied_steps();
    }

    //! Whether copied device steps are waiting to be processed
    //! (the copy might still be in flight)
    bool has_copied_steps() const noexcept
    {
        return output_ != OutputState::empty;
    }

    //!@{
    //! Access the consumer of the steps
    Consumer& consumer() { return *consume_; }
    Consumer const& consumer() const { return *consume_; }
    //!@}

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

    //! Process each batch of steps
    UPConsumer consume_;
    //! Accumulated number of processed steps
    size_type count_{0};

    //! Temporary CPU step information
    OutputT steps_;

    //! Device step data compacted in the scratch space, awaiting a copy
    StepStateDeviceRef pending_device_steps_;
    //! Number of compacted device steps, whose load completes the compaction
    AsyncSnapshot<size_type> num_selected_;
    //! Completion of the copy of compacted steps to \c steps_
    DeviceEvent copied_{nullptr};
    //! Whether \c steps_ holds copied device steps awaiting processing
    OutputState output_{OutputState::empty};
    //! Whether \c steps_ is reserved for the largest possible device step
    bool steps_reserved_{false};

    //! State of the scratch space, derived from the pending step data
    ScratchState scratch_state() const noexcept
    {
        return pending_device_steps_ ? ScratchState::compacted
                                     : ScratchState::free;
    }

    // Count and consume the steps in temporary CPU storage
    void consume_output();
};

//---------------------------------------------------------------------------//
}  // namespace celeritas
