//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantOnload.hh
//! \sa test/celeritas/ext/GeantOnload.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <vector>

#include "corecel/Config.hh"

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "celeritas/user/OnloadData.hh"

#include "detail/LocalProcessorSlots.hh"

class G4ParticleDefinition;

namespace celeritas
{
//---------------------------------------------------------------------------//
namespace detail
{
class OnloadProcessor;
}

class CoreParams;
class ParticleParams;

//---------------------------------------------------------------------------//
/*!
 * Process onloaded Celeritas steps with Geant4.
 *
 * This is the onload counterpart of \c GeantSd : instead of hitting sensitive
 * detectors, steps of tracks that selected a host-only process (e.g. gamma-
 * or electro-nuclear) are gathered by an \c OnloadAction and handed to a
 * thread-local \c detail::OnloadProcessor , which reconstructs the Geant4
 * track.
 *
 * Construction:
 * - Is shared across threads and must be owned by a \c std::shared_ptr
 * - \c make_onload_action registers the aux data and the gather action with
 *   the core params; it must be called before any core state is created
 * - \c make_local_processor must be called on each worker thread, because
 *   the processor owns Geant4 objects that use thread-local allocators
 */
class GeantOnload final : public std::enable_shared_from_this<GeantOnload>
{
  public:
    //!@{
    //! \name Type aliases
    using HostStepState = OnloadState<MemSpace::host>;
    using DeviceStepState = OnloadState<MemSpace::device>;
    using OnloadProcessor = detail::OnloadProcessor;
    using SPProcessor = std::shared_ptr<OnloadProcessor>;
    using VecParticle = std::vector<G4ParticleDefinition const*>;
    //!@}

  public:
    // Construct with Celeritas particles for mapping
    GeantOnload(ParticleParams const& par, StreamId::size_type num_streams);

    CELER_DEFAULT_MOVE_DELETE_COPY(GeantOnload);

    // Default destructor
    ~GeantOnload();

    // Register onload aux data and gather action with the core params
    void make_onload_action(CoreParams const& core);

    // Create local onload processor
    SPProcessor make_local_processor(StreamId sid);

    // Process CPU-generated steps
    void process_steps(HostStepState);

    // Process device-generated steps
    void process_steps(DeviceStepState);

    //// ACCESSORS ////

    //! Access mapped particles for reconstructing G4Tracks
    VecParticle const& geant_particles() const { return particles_; }

  private:
    VecParticle particles_;

    // Thread-local onload processors
    detail::LocalProcessorSlots<OnloadProcessor> processors_;

    // Ensure thread-local onload processor exists and return it
    OnloadProcessor& get_local_onload_processor(StreamId);
};

//---------------------------------------------------------------------------//
#if !CELERITAS_USE_GEANT4
inline GeantOnload::GeantOnload(ParticleParams const&, StreamId::size_type)
{
    CELER_NOT_CONFIGURED("Geant4");
}

inline GeantOnload::~GeantOnload() = default;

inline void GeantOnload::make_onload_action(CoreParams const&)
{
    CELER_ASSERT_UNREACHABLE();
}

inline GeantOnload::SPProcessor GeantOnload::make_local_processor(StreamId)
{
    CELER_ASSERT_UNREACHABLE();
}

inline void GeantOnload::process_steps(HostStepState)
{
    CELER_ASSERT_UNREACHABLE();
}

inline void GeantOnload::process_steps(DeviceStepState)
{
    CELER_ASSERT_UNREACHABLE();
}
#endif

//---------------------------------------------------------------------------//
}  // namespace celeritas
