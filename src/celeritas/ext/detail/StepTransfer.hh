//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/StepTransfer.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/data/AsyncSnapshot.hh"
#include "corecel/sys/DeviceEvent.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Transfer Celeritas step-like data from the host or device to host storage.
 *
 * This holds the host-side output and the asynchronous device-to-host
 * pipeline that is shared by \c HitProcessor and \c OnloadProcessor . It
 * knows nothing about how the copied steps are consumed: a processor owns a
 * transfer, decides when to take the copied output, and processes the
 * result. The template parameters are:
 * - \c OutputT : host-side output container (e.g. \c DetectorStepOutput ). It
 *   must be default constructible, contextually convertible to \c bool (true
 *   if nonempty).
 * - \c HostRefT / \c DeviceRefT : host/device reference to the state data
 *   (e.g. \c HostRef<StepStateData> ). The free functions \c copy_steps ,
 *   \c reserve_compacted_steps , \c compact_steps_async and
 *   \c copy_compacted_steps_async must be findable by argument-dependent
 *   lookup for these types.
 *
 * The template is explicitly instantiated in the source file of each
 * processor, which includes \c StepTransfer.t.hh .
 *
 * Host step data is copied immediately by \c copy . Device step data goes
 * through three phases so that the device-to-host transfer and the Geant4
 * processing can overlap with the next step:
 * 1. \b Compacted: \c compact_async enqueues the selection and compaction of
 *    steps into the state's scratch space, along with an asynchronous copy of
 *    the number of selected steps to pinned host memory, without
 *    synchronizing. Because the enqueued kernels read the gathered step data,
 *    it may be overwritten only by work enqueued later on the same stream.
 * 2. \b Copied: once the producing step is complete, \c copy_pending_async
 *    reads the number of selected steps and enqueues the copy of the
 *    compacted data to pinned host storage on the device's \c memcpy_stream ,
 *    without synchronizing. The next compaction makes the state's stream wait
 *    for this copy, so the next step can be launched immediately.
 * 3. \b Taken: \c take waits for the copy, or \c try_take polls it, after
 *    which the caller may read \c output until the next copy.
 *
 * These phases move each step through two buffers, the device \em scratch
 * space and the pinned host \em output, which act as a two-stage pipeline:
 * step \em n+1 can be compacted in the scratch while step \em n is still
 * copied in the output, waiting to be taken.
 * \verbatim
                        compact_async
   scratch:   free ------------------------> compacted
               ^                                 |
               +------ copy_pending_async -------+
                                                 | (enqueues the copy)
                                                 v
   output:    empty <----------------------- copied
                       take / try_take
   \endverbatim
 *
 * When the scratch is "free", the device may still be reading it for the
 * previous copy: the next compaction waits for that copy on the device. The
 * calls allowed in each combined (scratch, output) state are:
 * - (free, empty): \c reserve , \c compact_async and \c copy ;
 * - (compacted, empty): \c copy_pending_async ;
 * - (free, copied): \c compact_async and \c take / \c try_take ;
 * - (compacted, copied): \c take / \c try_take . The output \b must be taken
 *   before \c copy_pending_async because the copy overwrites it.
 *
 * Copy and take calls in other states are no-ops that return false (or do
 * nothing), and \c has_pending is true in every state but (free, empty). The
 * output state is stored, while the scratch state is derived from whether
 * compacted step data is pending, so each buffer's state has a single
 * source.
 *
 * The output returned by \c copy or \c output is valid only until the next
 * copy into it: a consumer must finish with it (or take a copy of it) before
 * calling \c copy or \c copy_pending_async .
 *
 * \warning The next compaction waits only for this transfer's copy. Since
 * all callbacks of a \c StepCollector share the scratch space, no other
 * callback may compact into it with \c compact_steps_async while a copy is in
 * flight, or the copied data would be silently replaced with later step data.
 */
template<class OutputT, class HostRefT, class DeviceRefT>
class StepTransfer
{
  public:
    //!@{
    //! \name Type aliases
    using StepStateHostRef = HostRefT;
    using StepStateDeviceRef = DeviceRefT;
    using StepOutput = OutputT;
    //!@}

  public:
    // Create the event for copying steps if a device is active
    StepTransfer();

    // Wait for any pending device compaction or copy before releasing buffers
    ~StepTransfer();
    CELER_DEFAULT_MOVE_DELETE_COPY(StepTransfer);

    // Host: copy selected steps now
    StepOutput const& copy(StepStateHostRef const&);

    // Allocate pinned host output for the largest possible device step
    void reserve(StepStateDeviceRef const&);

    // Enqueue compaction of device steps without synchronizing
    void compact_async(StepStateDeviceRef const&);

    // Enqueue the copy of compacted device steps after their step completes
    void copy_pending_async();

    // Wait for copied device steps and mark them as taken
    bool take();

    // Mark copied device steps as taken only if the copy has completed
    bool try_take();

    //! Steps from the last copy or take, valid until the next copy
    StepOutput const& output() const { return steps_; }

    //! Whether compacted device steps are awaiting a copy
    bool has_compacted() const noexcept
    {
        return this->scratch_state() != ScratchState::free;
    }

    //! Whether device-generated step data is pending
    bool has_pending() const noexcept
    {
        return this->has_compacted() || output_ != OutputState::empty;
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
    StepOutput steps_;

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
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
