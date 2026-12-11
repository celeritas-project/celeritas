//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantOnload.cc
//---------------------------------------------------------------------------//
#include "GeantOnload.hh"

#include <utility>

#include "corecel/data/AuxParamsRegistry.hh"
#include "corecel/sys/ActionRegistry.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/phys/ParticleParams.hh"
#include "celeritas/user/OnloadAction.hh"
#include "celeritas/user/detail/OnloadParams.hh"

#include "detail/GeantParticleUtils.hh"
#include "detail/OnloadProcessor.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Map Celeritas particles to Geant4 particle definitions.
 *
 * TODO: Map material IDs on construction.
 */
GeantOnload::GeantOnload(ParticleParams const& par,
                         StreamId::size_type num_streams)
    : particles_{detail::make_geant_particles(par)}, processors_{num_streams}
{
    CELER_EXPECT(num_streams > 0);
    CELER_ENSURE(!particles_.empty());
}

//---------------------------------------------------------------------------//
//! Default destructor
GeantOnload::~GeantOnload() = default;

//---------------------------------------------------------------------------//
/*!
 * Register the onload aux data and gather action with the core params.
 *
 * This must be called after the core params are constructed but before any
 * core state (and thus aux state) is created. Since the action keeps a shared
 * reference to this object, this instance must be owned by a
 * \c std::shared_ptr .
 */
void GeantOnload::make_onload_action(CoreParams const& core)
{
    auto* aux_reg = core.aux_reg().get();
    CELER_EXPECT(aux_reg);
    auto* action_reg = core.action_reg().get();
    CELER_EXPECT(action_reg);

    auto params = std::make_shared<detail::OnloadParams>(aux_reg->next_id());
    aux_reg->insert(params);

    action_reg->insert(std::make_shared<OnloadAction>(
        action_reg->next_id(), std::move(params), this->shared_from_this()));
}

//---------------------------------------------------------------------------//
/*!
 * Create local onload processor.
 *
 * Due to Geant4 multithread semantics, this \b must be called (and the
 * result released) on the worker thread that uses the processor.
 */
auto GeantOnload::make_local_processor(StreamId sid) -> SPProcessor
{
    CELER_EXPECT(sid < processors_.size());

    return processors_.make(
        sid, [this] { return new OnloadProcessor(particles_); });
}

//---------------------------------------------------------------------------//
/*!
 * Process onloaded steps (CPU).
 */
void GeantOnload::process_steps(HostStepState state)
{
    auto& process_onload = this->get_local_onload_processor(state.stream_id);
    process_onload(state.steps);
}

//---------------------------------------------------------------------------//
/*!
 * Defer onloaded device steps to the thread-local onload processor.
 *
 * The processor enqueues compaction of the step data on device; the caller
 * completes the transfer after the asynchronous step result is ready.
 */
void GeantOnload::process_steps(DeviceStepState state)
{
    auto& process_onload = this->get_local_onload_processor(state.stream_id);
    process_onload(state.steps);
}

//---------------------------------------------------------------------------//
// PRIVATE MEMBER FUNCTIONS
//---------------------------------------------------------------------------//
/*!
 * Return the local onload processor.
 */
auto GeantOnload::get_local_onload_processor(StreamId sid) -> OnloadProcessor&
{
    return processors_.get(sid);
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
