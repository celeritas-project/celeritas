//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/StepProcessor.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"

#include "detail/StepTransfer.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Transfer step-like data to the host and process it in batches.
 *
 * This base class owns the host-side output and drives the asynchronous
 * device-to-host pipeline, and it counts the steps it delivers. A daughter
 * class defines how to consume each batch of steps by implementing the call
 * operator that takes a \c StepOutput . The template parameters are:
 * - \c OutputT : host-side output container (e.g. \c DetectorStepOutput ). It
 *   must be default constructible, contextually convertible to \c bool (true
 *   if nonempty), and have a \c size method that returns the number of steps.
 * - \c HostRefT / \c DeviceRefT : host/device reference to the state data
 *   (e.g. \c HostRef<StepStateData> ). The free functions \c copy_steps ,
 *   \c reserve_compacted_steps , \c compact_steps_async and
 *   \c copy_compacted_steps_async must be findable by argument-dependent
 *   lookup for these types.
 *
 * Host step data is copied and processed immediately by the call operator.
 * Device step data goes through three phases so that the device-to-host
 * transfer and the host processing can overlap with the next step:
 * 1. \b Compacted: the call operator enqueues the selection and compaction of
 *    steps without synchronizing.
 * 2. \b Copied: once the producing step is complete, \c copy_pending_steps
 *    enqueues the copy of the compacted data to pinned host storage, without
 *    synchronizing.
 * 3. \b Processed: \c process_copied_steps waits for the copy, or
 *    \c process_copied_steps_if_ready polls it, and then processes the batch.
 *
 * One step can be compacted while the previous one is still copied and waiting
 * to be processed. Compacted steps must be copied before the next compaction,
 * and no device steps may be pending when processing host steps, reserving
 * storage, or exchanging the step count. Since the copy overwrites the
 * previous output, \c copy_pending_steps processes any previously copied steps
 * first, and does nothing if no compacted steps are pending.
 * \c has_pending_steps is true if any steps are compacted or copied but not
 * yet processed.
 *
 * The daughter's call operator is invoked only for nonempty batches, and the
 * output it is given is valid only for the duration of the call. Steps are
 * counted only if they are delivered by this class, not if the daughter's call
 * operator is invoked directly.
 *
 * The template is explicitly instantiated in the source file of each daughter
 * class, which includes \c StepProcessor.t.hh .
 *
 * \warning All callbacks of a \c StepCollector share the scratch space used
 * for compaction, so no other callback may call \c compact_steps_async on the
 * same states while a copy is in flight.
 *
 * \internal See \c detail::StepTransfer for the state machine that sequences
 * the device and pinned host buffers.
 */
template<class OutputT, class HostRefT, class DeviceRefT>
class StepProcessor
{
  public:
    //!@{
    //! \name Type aliases
    using StepStateHostRef = HostRefT;
    using StepStateDeviceRef = DeviceRefT;
    using StepOutput = OutputT;
    //!@}

  public:
    // Process CPU-generated steps
    void operator()(StepStateHostRef const&);

    // Allocate pinned host output for the largest possible device step
    void reserve(StepStateDeviceRef const&);

    // Enqueue compaction of device-generated steps for later processing
    void operator()(StepStateDeviceRef const&);

    // Enqueue the copy of compacted device steps after their step completes
    void copy_pending_steps();

    // Wait for and process copied device steps
    void process_copied_steps();

    // Process copied device steps if the copy has completed
    void process_copied_steps_if_ready();

    //! Whether device-generated step data is pending
    bool has_pending_steps() const noexcept { return transfer_.has_pending(); }

    //! Process a batch of steps in host storage
    virtual void operator()(StepOutput const&) const = 0;

    // Get and reset the steps counted (generally once per event)
    size_type exchange_steps();

  protected:
    // Construct without any pending steps
    StepProcessor();

    // Protected destructor prevents deletion of pointer-to-base
    ~StepProcessor();

    // Move but do not copy
    StepProcessor(StepProcessor&&);
    StepProcessor& operator=(StepProcessor&&);
    StepProcessor(StepProcessor const&) = delete;
    StepProcessor& operator=(StepProcessor const&) = delete;

  private:
    //! Copy of host or device steps to temporary CPU storage
    detail::StepTransfer<OutputT, HostRefT, DeviceRefT> transfer_;

    //! Accumulated number of steps
    size_type num_steps_{0};

    // Process steps already copied into temporary CPU storage
    void process_local_steps(StepOutput const&);
};

//---------------------------------------------------------------------------//
}  // namespace celeritas
