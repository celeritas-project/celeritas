//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/OnloadProcessor.hh
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <string>
#include <vector>
#include <G4TouchableHandle.hh>

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/cont/EnumArray.hh"
#include "celeritas/Types.hh"
#include "celeritas/user/OnloadData.hh"
#include "celeritas/user/OnloadSteps.hh"
#include "celeritas/user/StepProcessor.hh"

#include "../GeantTrackReconstruction.hh"

class G4ParticleDefinition;
class G4Step;
class G4StepPoint;
class G4Track;

namespace celeritas
{
struct OnloadStepOutput;

// Instantiated in OnloadProcessor.cc
extern template class StepProcessor<OnloadStepOutput,
                                    HostRef<OnloadStateData>,
                                    DeviceRef<OnloadStateData>>;

namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Transfer Celeritas onloaded steps to Geant4.
 *
 * This serves a similar purpose to the \c HitProcessor class for hit objects.
 * The \c StepProcessor base class transfers steps from host or device states
 * and passes each nonempty batch to this class: see its documentation.
 *
 * \todo The track reconstruction created here is never passed to
 * \c GeantTrackReconstruction::acquire , so it has no Geant4 identity (track
 * IDs, creator process, user information) of the offloaded primaries: those
 * are owned by the reconstruction of the local transporter. Before steps are
 * processed, use a view of that shared per-thread data instead of this
 * instance, keeping only the \c G4Step and tracks local to this processor.
 */
class OnloadProcessor final : public StepProcessor<OnloadStepOutput,
                                                   HostRef<OnloadStateData>,
                                                   DeviceRef<OnloadStateData>>
{
  public:
    //!@{
    //! \name Type aliases
    using VecParticle = std::vector<G4ParticleDefinition const*>;
    //!@}

  public:
    // Construct from particles
    OnloadProcessor(VecParticle const& particles);

    CELER_DEFAULT_MOVE_DELETE_COPY(OnloadProcessor);

    // Process host steps, or enqueue compaction of device steps
    using StepProcessor::operator();

    // Generate and call steps from an onloaded output
    void operator()(OnloadStepOutput const& out) const final;

    // Generate and call steps from a single onloaded step
    void operator()(OnloadStepOutput const& out, size_type i) const;

    //! Access local Geant4 track metadata reconstruction
    std::shared_ptr<GeantTrackReconstruction> const& track_reconstruction() const
    {
        return track_reconstruction_;
    }

  private:
    //! Shared step object
    std::shared_ptr<G4Step> step_;

    //! Track reconstruction for step processing
    std::shared_ptr<GeantTrackReconstruction> track_reconstruction_;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
