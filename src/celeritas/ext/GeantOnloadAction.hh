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
class AuxStateVec;
struct OnloadStepOutput;
template<class OutputT, template<Ownership, MemSpace> class StateT>
class StepProcessor;

//---------------------------------------------------------------------------//
/*!
 * Gather onloaded steps and hand them to a thread-local Geant4 processor.
 *
 * Tracks that leave Celeritas for Geant4 are marked with an onload status
 * (see \c is_onloaded ): \c TrackStatus::onload_interaction if the final
 * state of a host-only process (e.g., gamma- or electro-nuclear) is to be
 * sampled by Geant4, or \c TrackStatus::onload_tracking if Geant4 is to
 * continue transporting the track (e.g., on leaving a region). At the end of
 * each step this action gathers their post-step state into the stream's
 * auxiliary data and passes it to the stream's \c detail::OnloadProcessor ,
 * which processes host steps immediately and enqueues the compaction of
 * device steps (to be copied and processed by the caller after the step
 * completes). The processor is not called during warm-up, which produces no
 * step result.
 *
 * Onloading and step collection are independent: neither action reads the
 * other's data. Every track with an onload status is gathered, whatever
 * volume it is in and whether or not a \c StepCollector is registered. A
 * \c StepCollector gathers the step of an onloaded track like any other
 * active track: with sensitive detectors, only if the pre-step volume maps
 * to a detector (as in Geant4, where the stepping manager calls the
 * sensitive detector of the pre-step volume, if any) and, optionally, only
 * with nonzero energy deposition (\c Filters::nonzero_energy_deposition ).
 * So an onloaded step may or may not also produce a hit.
 *
 * When a step is both collected and onloaded, the order matters. This action
 * runs at \c StepActionOrder::user_onload , i.e. after every \c user_post
 * action regardless of registration order, so within a step:
 * -# \c post : the discrete interaction is applied, or a track whose
 *    interaction is sampled on the host is marked for onloading;
 * -# \c user_post : the \c StepCollector gathers the step, whether or not the
 *    track is marked for onloading;
 * -# \c user_onload : this action gathers every marked track.
 *
 * In Geant4 (\c G4SteppingManager::Stepping ) the post-step \c DoIt of the
 * selected process acts before the sensitive detector \c Hit , which is the
 * last action of the step apart from the user stepping action. For
 * interactions sampled by Celeritas the order above is the same. For
 * \c onload_interaction it is not: the Geant4 \c DoIt is applied only later,
 * by the onload processor, so the hit of the step contains only the
 * Celeritas part of the step (e.g., the energy deposited along the step up
 * to the interaction point), and its post-step point has the
 * pre-interaction state. The step is nevertheless collected first so that
 * its hit is delivered, with the Celeritas track identity, before Geant4
 * takes the track over and may produce hits from it or its secondaries.
 * Energy deposited locally by the host interaction is not part of this hit:
 * if the step is in a sensitive detector, it must be scored on the host.
 *
 * \todo The order above is between kernels in a step. When connected to
 * \c LocalTransporter on device, hits are processed on the host one step
 * later (\c process_copied_steps in \c complete_step and \c flush_impl ,
 * \c process_copied_steps_if_ready in \c advance_if_ready ), so the
 * transporter must process the copied onload steps of a step only after the
 * copied hits of the same step.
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
    using Processor = StepProcessor<OnloadStepOutput, OnloadStateData>;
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
    Processor& processor(AuxStateVec&) const;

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

inline auto GeantOnloadAction::processor(AuxStateVec&) const -> Processor&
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
