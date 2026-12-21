//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantOnloadAction.cc
//---------------------------------------------------------------------------//
#include "GeantOnloadAction.hh"

#include <memory>
#include <utility>

#include "corecel/data/AuxParamsRegistry.hh"
#include "corecel/data/AuxStateVec.hh"
#include "corecel/data/StateDataStore.hh"
#include "corecel/sys/ActionRegistry.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/global/CoreState.hh"
#include "celeritas/phys/ParticleParams.hh"
#include "celeritas/user/detail/OnloadExecutor.hh"

#include "detail/GeantParticleUtils.hh"
#include "detail/OnloadProcessor.hh"

namespace celeritas
{
namespace
{
//---------------------------------------------------------------------------//
/*!
 * Access the local processor independently of the memory space.
 */
struct OnloadStateBase : public AuxStateInterface
{
    virtual GeantOnloadAction::Processor& processor() = 0;
};

//---------------------------------------------------------------------------//
/*!
 * Per-stream onload step data and local processor.
 *
 * The processor is declared after the step data so that it is destroyed
 * first: its destructor waits on pending device copies that read the step
 * data's scratch space.
 */
template<MemSpace M>
struct OnloadActionState final : public OnloadStateBase
{
    StateDataStore<OnloadStateData, M> steps;
    std::unique_ptr<GeantOnloadAction::Processor> local_processor;

    GeantOnloadAction::Processor& processor() final
    {
        CELER_ASSERT(local_processor);
        return *local_processor;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Get the memory-space-specific state of a stream.
 */
template<MemSpace M>
OnloadActionState<M>& get_state(AuxStateVec& aux, AuxId aux_id)
{
    return get<OnloadActionState<M>>(aux, aux_id);
}

//---------------------------------------------------------------------------//
/*!
 * Gather onloaded steps and pass them to the stream's processor.
 */
template<MemSpace M>
void step_impl(GeantOnloadAction const& action,
               CoreParams const& params,
               CoreState<M>& state)
{
    auto& onload_state = get_state<M>(state.aux(), action.aux_id());
    auto& steps = onload_state.steps.ref();

    detail::gather_onload_steps(action, params, state, steps);

    // Warmup produces no step result: don't retain data that won't be used
    if (!state.warming_up())
    {
        auto& processor = onload_state.processor();
        if constexpr (M == MemSpace::host)
        {
            processor.process_steps(steps);
        }
        else
        {
            processor.compact_steps(steps);
        }
    }
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Construct and add to core params.
 *
 * All Celeritas particles are mapped to Geant4 particle definitions for
 * reconstructing tracks. This must be called after the core params are
 * constructed but before any core state is created.
 */
std::shared_ptr<GeantOnloadAction> GeantOnloadAction::make_and_insert(
    CoreParams const& core)
{
    auto* action_reg = core.action_reg().get();
    CELER_EXPECT(action_reg);
    auto* aux_reg = core.aux_reg().get();
    CELER_EXPECT(aux_reg);
    CELER_EXPECT(core.particle());

    auto result = std::make_shared<GeantOnloadAction>(
        action_reg->next_id(),
        aux_reg->next_id(),
        detail::make_geant_particles(*core.particle()));
    action_reg->insert(result);
    aux_reg->insert(result);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Construct with IDs and mapped Geant4 particles.
 *
 * Both gamma- and electro-nuclear onloading are currently enabled.
 * TODO: set from user input.
 * TODO: set from available physics.
 */
GeantOnloadAction::GeantOnloadAction(
    ActionId action_id, AuxId aux_id, VecParticle particles)
    : sad_{action_id,
           "onload-steps",
           "gather onloaded steps for host processing"}
    , aux_id_{aux_id}
    , particles_{std::move(particles)}
{
    CELER_EXPECT(aux_id_);
    CELER_EXPECT(!particles_.empty());

    HostVal<OnloadParamsData> host_data;
    host_data.gamma_nuclear = true;
    host_data.electro_nuclear = true;
    data_ = ParamsDataStore<OnloadParamsData>{std::move(host_data)};

    CELER_ENSURE(data_);
}

//---------------------------------------------------------------------------//
/*!
 * Gather onloaded host steps and process them with the local processor.
 */
void GeantOnloadAction::step(CoreParams const& params,
                             CoreStateHost& state) const
{
    step_impl(*this, params, state);
}

//---------------------------------------------------------------------------//
/*!
 * Gather onloaded device steps and enqueue their compaction.
 *
 * The caller copies and processes the compacted steps with \c processor
 * after the asynchronous step result is ready.
 */
void GeantOnloadAction::step(CoreParams const& params,
                             CoreStateDevice& state) const
{
    step_impl(*this, params, state);
}

//---------------------------------------------------------------------------//
/*!
 * Build the step data and the local processor for a stream.
 *
 * This is called when the core state is constructed, i.e. on the worker
 * thread that will use the processor. On device, the pinned host output is
 * allocated here, after the device step data exist and before any step.
 */
auto GeantOnloadAction::create_state(
    MemSpace m, StreamId sid, size_type size) const -> UPState
{
    CELER_EXPECT(sid);
    CELER_EXPECT(size > 0);

    auto make_processor = [this] {
        return std::make_unique<Processor>(
            std::make_unique<detail::OnloadProcessor>(particles_));
    };

    if (m == MemSpace::host)
    {
        auto result = std::make_unique<OnloadActionState<MemSpace::host>>();
        result->steps = StateDataStore<OnloadStateData, MemSpace::host>{
            this->host_ref(), sid, size};
        result->local_processor = make_processor();
        return result;
    }
    else if (m == MemSpace::device)
    {
        auto result = std::make_unique<OnloadActionState<MemSpace::device>>();
        result->steps = StateDataStore<OnloadStateData, MemSpace::device>{
            this->host_ref(), sid, size};
        result->local_processor = make_processor();
        result->local_processor->reserve(result->steps.ref());
        return result;
    }
    CELER_ASSERT_UNREACHABLE();
}

//---------------------------------------------------------------------------//
/*!
 * Access the local processor of a stream.
 *
 * This is used by the caller to complete the transfer of device steps after
 * the step result is ready.
 */
auto GeantOnloadAction::processor(AuxStateVec& aux) const -> Processor&
{
    auto* state = dynamic_cast<OnloadStateBase*>(&aux.at(aux_id_));
    CELER_ASSERT(state);
    return state->processor();
}

//---------------------------------------------------------------------------//
/*!
 * Access the gathered step data of a stream.
 */
template<MemSpace M>
auto GeantOnloadAction::state_ref(AuxStateVec const& aux) const
    -> StateRef<M> const&
{
    return get<OnloadActionState<M>>(aux, aux_id_).steps.ref();
}

//---------------------------------------------------------------------------//
// EXPLICIT INSTANTIATION
//---------------------------------------------------------------------------//
template auto GeantOnloadAction::state_ref<MemSpace::host>(
    AuxStateVec const&) const -> StateRef<MemSpace::host> const&;
template auto GeantOnloadAction::state_ref<MemSpace::device>(
    AuxStateVec const&) const -> StateRef<MemSpace::device> const&;

//---------------------------------------------------------------------------//
}  // namespace celeritas
