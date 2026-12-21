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
#include "celeritas/user/StepProcessor.t.hh"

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
 * If a device is active, the base class also creates the event for copying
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
 * Generate and call onloaded steps from a onloaded output.
 *
 * In an application setting, this is always called by the base class with the
 * output of its transfer. For tests, we can call this function explicitly
 * using local test data.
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
 * Generate and call a single onloaded step.
 */
void OnloadProcessor::operator()(OnloadStepOutput const& out, size_type i) const
{
    CELER_EXPECT(i < out.size());

    // TODO: reconstruct tracks and IDs if particles were provided and invoke
    // poststep processes
}

//---------------------------------------------------------------------------//
}  // namespace detail

//---------------------------------------------------------------------------//
// EXPLICIT INSTANTIATION
//---------------------------------------------------------------------------//
template class StepProcessor<OnloadStepOutput,
                             HostRef<OnloadStateData>,
                             DeviceRef<OnloadStateData>>;

//---------------------------------------------------------------------------//
}  // namespace celeritas
