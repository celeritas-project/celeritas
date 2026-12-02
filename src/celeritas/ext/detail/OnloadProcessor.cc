//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/OnloadProcessor.cc
//---------------------------------------------------------------------------//
#include "OnloadProcessor.hh"

#include <cstddef>
#include <iostream>
#include <utility>
#include <G4Step.hh>
#include <G4StepPoint.hh>
#include <G4Track.hh>

#include "corecel/Assert.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Range.hh"
#include "corecel/io/Logger.hh"
#include "corecel/sys/ScopedProfiling.hh"
#include "corecel/sys/TraceCounter.hh"
#include "celeritas/Types.hh"
#include "celeritas/ext/GeantTrackReconstruction.hh"
#include "celeritas/user/OnloadData.hh"
#include "celeritas/user/OnloadSteps.hh"

#include "StepTransfer.t.hh"
#include "../GeantStepPointView.hh"
#include "../GeantStepView.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Construct local navigator and step data.
 *
 * If a device is active, the transfer also creates the event for copying
 * device steps.
 */
OnloadProcessor::OnloadProcessor(VecParticle const& particles)
{
    step_ = GeantTrackReconstruction::make_g4step();
    CELER_ASSERT(step_);
    if (!particles.empty())
    {
        // Reconstruct track
        track_reconstruction_
            = std::make_shared<GeantTrackReconstruction>(particles, step_);
    }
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
void OnloadProcessor::reserve(StepStateDeviceRef const& states)
{
    transfer_.reserve(states);
}

//---------------------------------------------------------------------------//
/*!
 * Process onloaded steps (CPU).
 */
void OnloadProcessor::operator()(StepStateHostRef const& states)
{
    this->process_local_steps(transfer_.copy(states));
}

//---------------------------------------------------------------------------//
/*!
 * Enqueue compaction of device onloaded steps without synchronizing.
 *
 * The selection and compaction into the state's scratch space are enqueued on
 * the state's stream by the transfer, along with a copy of the selected count
 * to pinned host memory.
 */
void OnloadProcessor::operator()(StepStateDeviceRef const& states)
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
void OnloadProcessor::copy_pending_steps()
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
void OnloadProcessor::process_copied_steps()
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
void OnloadProcessor::process_copied_steps_if_ready()
{
    if (transfer_.try_take())
    {
        this->process_local_steps(transfer_.output());
    }
}

//---------------------------------------------------------------------------//
/*!
 * Generate and call onloaded steps from a onloaded output.
 *
 * In an application setting, this is always called with the output of our
 * local transfer as an argument. For tests, we can call this function
 * explicitly using local test data.
 */
void OnloadProcessor::operator()(OnloadStepOutput const& out) const
{
    ScopedProfiling profile_this{"process-onloaded-steps"};
    trace_counter("process-onloaded-steps", out.size());
    for (auto i : range(out.size()))
    {
        (*this)(out, i);
    }
}

//---------------------------------------------------------------------------//
/*!
 * Process steps already copied into temporary CPU storage.
 */
void OnloadProcessor::process_local_steps(OnloadStepOutput const& steps)
{
    if (steps)
    {
        num_hits_ += steps.size();
        (*this)(steps);
    }
}

//---------------------------------------------------------------------------//
/*!
 * Generate and call a single onloaded step.
 */
void OnloadProcessor::operator()(OnloadStepOutput const& out, size_type i) const
{
    CELER_EXPECT(i < out.size());

    // TODO: reconstruct tracks and IDs if particles were provided

    // TODO: invoke poststep processes
    std::cout << "Call PostStep" << std::endl;
}

//---------------------------------------------------------------------------//
// EXPLICIT INSTANTIATION
//---------------------------------------------------------------------------//
template class StepTransfer<OnloadStepOutput,
                            HostRef<OnloadStateData>,
                            DeviceRef<OnloadStateData>>;

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
