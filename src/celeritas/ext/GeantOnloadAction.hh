//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantOnloadAction.hh
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <string_view>
#include <vector>

#include "corecel/Config.hh"

#include "corecel/Assert.hh"
#include "corecel/data/AuxInterface.hh"
#include "corecel/data/ParamsDataInterface.hh"
#include "corecel/data/ParamsDataStore.hh"
#include "corecel/sys/ActionInterface.hh"
#include "celeritas/global/ActionInterface.hh"
#include "celeritas/user/OnloadData.hh"

class G4ParticleDefinition;

namespace celeritas
{
//---------------------------------------------------------------------------//
namespace detail
{
class OnloadProcessor;
}

class AuxStateVec;

//---------------------------------------------------------------------------//
/*!
 * Gather onloaded steps and hand them to a thread-local Geant4 processor.
 *
 * Tracks that selected a host-only process (e.g., gamma- or electro-nuclear)
 * are marked \c TrackStatus::onloaded . At the end of each step this action
 * gathers their post-step state into the stream's auxiliary data and passes
 * it to the stream's \c detail::OnloadProcessor , which processes host steps
 * immediately and enqueues the compaction of device steps (to be copied and
 * processed by the caller after the step completes). The processor is not
 * called during warm-up, which produces no step result.
 *
 * The action runs at \c StepActionOrder::user_onload , i.e. after every
 * \c user_post action regardless of registration order. In particular,
 * sensitive detector hits of the step (gathered by the \c StepCollector at
 * \c user_post) are handed to their callbacks before the track is returned to
 * Geant4, matching Geant4, where the post-step processes act before the
 * sensitive detector is called within the same step.
 *
 * \note The Geant4 identity of a track (track and parent IDs, creator
 * process, and user information of the offloaded primary) is recorded by
 * \c GeantTrackReconstruction::acquire on the reconstruction owned by the
 * local transporter. The reconstruction created by each onload processor is
 * not filled with that data, so it can rebuild only the particle type and
 * kinematics; it will be replaced by a view of the transporter's
 * reconstruction when the processor is connected to the transporter.
 *
 * The action is also the auxiliary params: each stream's auxiliary state
 * owns both the onload step data and the processor. Because the processor
 * owns Geant4 objects with thread-local allocators, a core state that uses
 * this action \b must be constructed and destroyed on the thread that
 * processes its steps (as \c LocalTransporter does). On device, the pinned
 * host output for the largest possible step is allocated when the state is
 * created, so that no pinned memory is allocated while stepping.
 *
 * Use \c make_and_insert to construct the action and add it to the core
 * params before any core state is created.
 */
class GeantOnloadAction final : public CoreStepActionInterface,
                                public AuxParamsInterface,
                                public ParamsDataInterface<OnloadParamsData>
{
  public:
    //!@{
    //! \name Type aliases
    using VecParticle = std::vector<G4ParticleDefinition const*>;
    using OnloadProcessor = detail::OnloadProcessor;
    template<MemSpace M>
    using StateRef = OnloadStateData<Ownership::reference, M>;
    //!@}

  public:
    // Construct and add to core params
    static std::shared_ptr<GeantOnloadAction> make_and_insert(
        CoreParams const& core);

    // Construct with IDs and mapped Geant4 particles
    GeantOnloadAction(ActionId action_id, AuxId aux_id, VecParticle particles);

    //!@{
    //! \name Metadata interface

    //! Label for the auxiliary data and action
    std::string_view label() const final { return sad_.label(); }
    //! Description of the action
    std::string_view description() const final { return sad_.description(); }
    //!@}

    //!@{
    //! \name Step action interface

    //! ID of the action
    ActionId action_id() const final { return sad_.action_id(); }
    //! Dependency ordering of the action
    StepActionOrder order() const final
    {
        return StepActionOrder::user_onload;
    }
    // Gather and process host steps
    void step(CoreParams const&, CoreStateHost&) const final;
    // Gather device steps and enqueue their compaction
    void step(CoreParams const&, CoreStateDevice&) const final;
    //!@}

    //!@{
    //! \name Aux params interface

    //! Index of this class instance in its registry
    AuxId aux_id() const final { return aux_id_; }
    // Build state data and a local processor for a stream
    UPState create_state(MemSpace, StreamId, size_type) const final;
    //!@}

    //!@{
    //! \name Data interface

    //! Access onload properties on the host
    HostRef const& host_ref() const final { return data_.host_ref(); }
    //! Access onload properties on the device
    DeviceRef const& device_ref() const final { return data_.device_ref(); }
    //!@}

    //// ACCESSORS ////

    //! Access mapped particles for reconstructing G4Tracks
    VecParticle const& geant_particles() const { return particles_; }

    // Access the local processor of a stream
    OnloadProcessor& processor(AuxStateVec&) const;

    // Access the gathered step data of a stream
    template<MemSpace M>
    StateRef<M> const& state_ref(AuxStateVec const&) const;

  private:
    StaticActionData sad_;
    AuxId aux_id_;
    VecParticle particles_;
    ParamsDataStore<OnloadParamsData> data_;
};

//---------------------------------------------------------------------------//
#if !CELERITAS_USE_GEANT4
inline std::shared_ptr<GeantOnloadAction> GeantOnloadAction::make_and_insert(
    CoreParams const&)
{
    CELER_NOT_CONFIGURED("Geant4");
}

inline GeantOnloadAction::GeantOnloadAction(ActionId, AuxId, VecParticle)
    : sad_{ActionId{0}, "onload-steps"}
{
    CELER_NOT_CONFIGURED("Geant4");
}

inline void GeantOnloadAction::step(CoreParams const&, CoreStateHost&) const
{
    CELER_ASSERT_UNREACHABLE();
}

inline void GeantOnloadAction::step(CoreParams const&, CoreStateDevice&) const
{
    CELER_ASSERT_UNREACHABLE();
}

inline auto GeantOnloadAction::create_state(
    MemSpace, StreamId, size_type) const -> UPState
{
    CELER_ASSERT_UNREACHABLE();
}

inline auto GeantOnloadAction::processor(AuxStateVec&) const -> OnloadProcessor&
{
    CELER_ASSERT_UNREACHABLE();
}

template<MemSpace M>
inline auto GeantOnloadAction::state_ref(AuxStateVec const&) const
    -> StateRef<M> const&
{
    CELER_ASSERT_UNREACHABLE();
}
#endif

//---------------------------------------------------------------------------//
}  // namespace celeritas
