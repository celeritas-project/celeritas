//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/OnloadProcessor.cc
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
#include "corecel/math/ArrayUtils.hh"
#include "corecel/sys/ScopedProfiling.hh"
#include "corecel/sys/TraceCounter.hh"
#include "celeritas/Types.hh"
#include "celeritas/user/OnloadData.hh"
#include "celeritas/user/OnloadSteps.hh"

#include "GeantStepPointView.hh"
#include "GeantStepView.hh"
#include "GeantTrackReconstruction.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct local navigator and step data.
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
 * In an application setting, this is called by a \c StepProcessor with its
 * copied steps. For tests, we can call this function explicitly using local
 * test data.
 */
void OnloadProcessor::operator()(OnloadStepOutput const& out) const
{
    CELER_EXPECT(
        out.particle_id.size() == out.size() && out.energy.size() == out.size()
        && out.time.size() == out.size() && out.weight.size() == out.size()
        && out.pos.size() == out.size() && out.dir.size() == out.size());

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
 *
 * The step data are the post-step state of a track that left Celeritas for
 * the host: for an interaction sampled on the host, the interaction point
 * with the pre-interaction energy and direction. They are currently
 * "returned to host, not yet processed": the onloaded energy is neither
 * deposited nor transported further until the host process is invoked.
 */
void OnloadProcessor::operator()(OnloadStepOutput const& out, size_type i) const
{
    CELER_EXPECT(i < out.size());
    CELER_EXPECT(out.track_id[i] && out.particle_id[i]);
    CELER_EXPECT(out.energy[i] > zero_quantity());
    CELER_EXPECT(out.time[i] >= 0 && out.weight[i] > 0);
    CELER_EXPECT(is_soft_unit_vector(out.dir[i]));

    // TODO: reconstruct tracks and IDs if particles were provided and invoke
    // poststep processes
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
