//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/StepProcessor.t.hh
//---------------------------------------------------------------------------//
#pragma once

#include "StepProcessor.hh"

#include <utility>

#include "corecel/Assert.hh"

#include "detail/StepTransfer.t.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct without any pending steps.
 *
 * If a device is active, this creates the event for copying device steps.
 *
 * The special member functions are defined here, rather than defaulted in the
 * class, so that the transfer is instantiated only alongside this class.
 */
template<class O, class H, class D>
StepProcessor<O, H, D>::StepProcessor() = default;

//---------------------------------------------------------------------------//
/*!
 * Wait for any pending device compaction or copy before releasing buffers.
 *
 * Steps that have not been processed are discarded.
 */
template<class O, class H, class D>
StepProcessor<O, H, D>::~StepProcessor() = default;

//---------------------------------------------------------------------------//
//! Move construct
template<class O, class H, class D>
StepProcessor<O, H, D>::StepProcessor(StepProcessor&&) = default;

//---------------------------------------------------------------------------//
//! Move assign
template<class O, class H, class D>
auto StepProcessor<O, H, D>::operator=(StepProcessor&&)
    -> StepProcessor& = default;

//---------------------------------------------------------------------------//
/*!
 * Process steps generated on the CPU.
 */
template<class O, class H, class D>
void StepProcessor<O, H, D>::operator()(StepStateHostRef const& states)
{
    this->process_local_steps(transfer_.copy(states));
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
void StepProcessor<O, H, D>::reserve(StepStateDeviceRef const& states)
{
    transfer_.reserve(states);
}

//---------------------------------------------------------------------------//
/*!
 * Enqueue compaction of device steps without synchronizing.
 *
 * The selection and compaction into the state's scratch space are enqueued on
 * the state's stream by the transfer, along with a copy of the selected count
 * to pinned host memory. Deferring the data copy keeps host-side
 * reconstruction and its stream synchronization out of the device action
 * sequence.
 *
 * The compaction waits on the device for any previous copy of the scratch
 * space, so the step that produces this data can be launched before that copy
 * completes. The pinned host output must have been allocated with \c reserve .
 */
template<class O, class H, class D>
void StepProcessor<O, H, D>::operator()(StepStateDeviceRef const& states)
{
    transfer_.compact_async(states);
}

//---------------------------------------------------------------------------//
/*!
 * Enqueue the copy of compacted device steps after their step completes.
 *
 * This waits for the compaction enqueued by the call operator, which has
 * already completed if the caller established device step completion. Any
 * previously copied steps are processed first since they share host storage.
 * The copy is enqueued on the memcpy stream without synchronizing. This does
 * nothing if no compacted steps are pending.
 */
template<class O, class H, class D>
void StepProcessor<O, H, D>::copy_pending_steps()
{
    if (!transfer_.has_compacted())
    {
        return;
    }

    // The copy overwrites the output, so finish processing it first
    this->process_copied_steps();
    transfer_.copy_pending_async();
}

//---------------------------------------------------------------------------//
/*!
 * Wait for and process copied device steps.
 */
template<class O, class H, class D>
void StepProcessor<O, H, D>::process_copied_steps()
{
    if (transfer_.take())
    {
        this->process_local_steps(transfer_.output());
    }
}

//---------------------------------------------------------------------------//
/*!
 * Process copied device steps only if the copy has completed.
 */
template<class O, class H, class D>
void StepProcessor<O, H, D>::process_copied_steps_if_ready()
{
    if (transfer_.try_take())
    {
        this->process_local_steps(transfer_.output());
    }
}

//---------------------------------------------------------------------------//
/*!
 * Get and reset number of steps counted (generally once per event).
 */
template<class O, class H, class D>
size_type StepProcessor<O, H, D>::exchange_steps()
{
    using namespace celeritas::literals;
    CELER_EXPECT(!this->has_pending_steps());
    return std::exchange(num_steps_, 0_sz);
}

//---------------------------------------------------------------------------//
/*!
 * Process steps already copied into temporary CPU storage.
 */
template<class O, class H, class D>
void StepProcessor<O, H, D>::process_local_steps(StepOutput const& steps)
{
    if (steps)
    {
        num_steps_ += steps.size();
        (*this)(steps);
    }
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
