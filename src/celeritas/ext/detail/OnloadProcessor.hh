//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/OnloadProcessor.hh
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <G4TouchableHandle.hh>

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/cont/EnumArray.hh"
#include "celeritas/Types.hh"
#include "celeritas/user/OnloadData.hh"
#include "celeritas/user/OnloadSteps.hh"
#include "celeritas/user/detail/StepTransfer.hh"

#include "../GeantTrackReconstruction.hh"

class G4ParticleDefinition;
class G4Step;
class G4StepPoint;
class G4Track;

namespace celeritas
{
struct OnloadStepOutput;

namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Transfer Celeritas onloaded steps to Geant4.
 *
 * This serves a similar purpose to the HitProcessor class for hit objects, and
 * follows the same host/device phases (compacted, copied, processed). The
 * device and pinned host buffers and the state machine that sequences those
 * phases are owned by the \c StepTransfer member: see its documentation. This
 * class decides when to take the copied output from the transfer and
 * processes it. Since the copy overwrites the transferred output,
 * \c copy_pending_steps processes any previously copied steps first, and does
 * nothing if no compacted steps are pending.
 *
 * \todo The track reconstruction created here is never passed to
 * \c GeantTrackReconstruction::acquire , so it has no Geant4 identity (track
 * IDs, creator process, user information) of the offloaded primaries: those
 * are owned by the reconstruction of the local transporter. Before steps are
 * processed, use a view of that shared per-thread data instead of this
 * instance, keeping only the \c G4Step and tracks local to this processor.
 */
class OnloadProcessor
{
  public:
    //!@{
    //! \name Type aliases
    using StepStateHostRef = HostRef<OnloadStateData>;
    using StepStateDeviceRef = DeviceRef<OnloadStateData>;
    using VecParticle = std::vector<G4ParticleDefinition const*>;
    //!@}

  public:
    // Construct from particles
    OnloadProcessor(VecParticle const& particles);

    CELER_DEFAULT_MOVE_DELETE_COPY(OnloadProcessor);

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

    // Generate and call steps from a onloaded output (for testing)
    void operator()(OnloadStepOutput const& out) const;

    // Generate and call steps from a single onloaded step
    void operator()(OnloadStepOutput const& out, size_type i) const;

    // Get and reset the steps counted (generally once per event)
    inline size_type exchange_steps();

    //! Access local Geant4 track metadata reconstruction
    std::shared_ptr<GeantTrackReconstruction> const& track_reconstruction() const
    {
        return track_reconstruction_;
    }

  private:
    using Transfer = StepTransfer<OnloadStepOutput,
                                  HostRef<OnloadStateData>,
                                  DeviceRef<OnloadStateData>>;

    //! Copy of host or device steps to temporary CPU storage
    Transfer transfer_;

    //! Shared step object
    std::shared_ptr<G4Step> step_;

    //! Track reconstruction for step processing
    std::shared_ptr<GeantTrackReconstruction> track_reconstruction_;

    //! Accumulated number of steps
    size_type num_steps_{0};

    // Process steps already copied into temporary CPU storage
    void process_local_steps(OnloadStepOutput const&);
};

// Instantiated in OnloadProcessor.cc
extern template class StepTransfer<OnloadStepOutput,
                                   HostRef<OnloadStateData>,
                                   DeviceRef<OnloadStateData>>;

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Get and reset number of steps counted (generally once per event).
 */
size_type OnloadProcessor::exchange_steps()
{
    using namespace celeritas::literals;
    CELER_EXPECT(!this->has_pending_steps());
    return std::exchange(num_steps_, 0_sz);
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
