//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantSd.cc
//---------------------------------------------------------------------------//
#include "GeantSd.hh"

#include <utility>
#include <G4LogicalVolumeStore.hh>
#include <G4RunManager.hh>
#include <G4Threading.hh>

#include "corecel/cont/EnumArray.hh"
#include "corecel/cont/Range.hh"
#include "corecel/cont/VariantUtils.hh"
#include "corecel/io/Join.hh"
#include "geocel/GeantGeoParams.hh"
#include "geocel/GeantGeoUtils.hh"
#include "celeritas/Types.hh"
#include "celeritas/inp/Scoring.hh"
#include "celeritas/phys/ParticleParams.hh"

#include "detail/GeantParticleUtils.hh"
#include "detail/HitProcessor.hh"
#include "detail/SensDetInserter.hh"

using celeritas::detail::SensDetInserter;

namespace celeritas
{
//---------------------------------------------------------------------------//
namespace
{
//---------------------------------------------------------------------------//
void update_selection(StepPointSelection* selection,
                      inp::GeantSdStepPointAttributes const& options)
{
    selection->time = options.global_time;
    selection->pos = options.position;
    selection->dir = options.direction;
    selection->energy = options.kinetic_energy;
    if (options.touchable)
    {
        selection->volume_instance_ids = true;
    }
}

// Convert volume sets to the correct type for SensDetInserter
auto make_set_lv(inp::GeantSd::VariantSetVolume const& sv)
{
    using InpSD = inp::GeantSd;
    using SetLV = SensDetInserter::SetLV;
    return std::visit(Overload{[](InpSD::SetVolume const& s) {
                                   return SetLV{s.begin(), s.end()};
                               },
                               [](InpSD::SetString const& s) {
                                   return find_geant_volumes(
                                       {s.begin(), s.end()});
                               }},
                      sv);
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Map detector IDs on construction.
 */
GeantSd::GeantSd(ParticleParams const& par,
                 Input const& setup,
                 StreamId::size_type num_streams)
    : nonzero_energy_deposition_(setup.ignore_zero_deposition)
    , processors_{num_streams}
{
    CELER_EXPECT(num_streams > 0);

    // Convert setup options to step data
    selection_.primary_id = setup.track;
    selection_.parent_id = setup.track;
    selection_.generation = setup.track;
    selection_.particle_id = setup.track;
    selection_.weight = setup.track;
    selection_.energy_deposition = setup.energy_deposition;
    selection_.step_length = setup.step_length;
    for (auto p : range(StepPoint::size_))
    {
        update_selection(&selection_.points[p], setup.points[p]);
        if (setup.points[p].touchable)
        {
            locate_touchable_[p] = true;
        }
    }
    // Map detector volumes
    this->setup_volumes(setup);

    if (setup.track)
    {
        this->setup_particles(par);
        CELER_ASSERT(selection_.primary_id && selection_.particle_id
                     && selection_.weight);
    }

    CELER_ENSURE(setup.track == !this->particles_.empty());
    CELER_ENSURE(geant_vols_ && geant_vols_->size() == celer_vols_.size());
}

//---------------------------------------------------------------------------//
/*!
 * Create local hit processor.
 *
 * Due to Geant4 multithread semantics, this \b must be done on the same CPU
 * thread on which the resulting processor used. It must be done once per
 * thread and can be done separately.
 *
 * Hit processors \b must be allocated on the thread they're used because of
 * Geant4 thread-local SDs. They \b must also be deallocated on the same
 * thread they're created due to Geant4 thread-local allocators.
 */
auto GeantSd::make_local_processor(StreamId sid) -> SPProcessor
{
    CELER_EXPECT(sid < processors_.size());

    return processors_.make(sid, [this] {
        return new Processor{std::make_unique<detail::HitProcessor>(
            geant_vols_, particles_, selection_, locate_touchable_)};
    });
}

//---------------------------------------------------------------------------//
/*!
 * Access the track reconstruction used by a local hit processor.
 *
 * The processor must have been created by \c make_local_processor . The result
 * is null if tracks are not reconstructed.
 */
auto GeantSd::track_reconstruction(Processor const& processor)
    -> SPTrackReconstruction const&
{
    auto const* process_hits
        = dynamic_cast<detail::HitProcessor const*>(&processor.consumer());
    CELER_EXPECT(process_hits);
    return process_hits->track_reconstruction();
}

//---------------------------------------------------------------------------//
//! Default destructor
GeantSd::~GeantSd() = default;

//---------------------------------------------------------------------------//
/*!
 * Map volume names to detector IDs and exclude tracks with no deposition.
 */
auto GeantSd::filters() const -> Filters
{
    Filters result;

    for (auto didx : range<DetectorId::size_type>(celer_vols_.size()))
    {
        result.detectors[celer_vols_[didx]] = DetectorId{didx};
    }

    result.nonzero_energy_deposition = nonzero_energy_deposition_;

    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Process detector tallies (CPU).
 */
void GeantSd::process_steps(HostStepState state)
{
    auto& processor = this->get_local_hit_processor(state.stream_id);
    processor.process_steps(state.steps);
}

//---------------------------------------------------------------------------//
/*!
 * Defer device detector tallies to the thread-local hit processor.
 *
 * The hit processor enqueues compaction of the step data on device.
 * LocalTransporter completes the transfer and invokes the host sensitive
 * detectors after the asynchronous step result is ready.
 */
void GeantSd::process_steps(DeviceStepState state)
{
    auto& processor = this->get_local_hit_processor(state.stream_id);
    processor.compact_steps(state.steps);
}

//---------------------------------------------------------------------------//
// PRIVATE MEMBER FUNCTIONS
//---------------------------------------------------------------------------//
void GeantSd::setup_volumes(inp::GeantSd const& setup)
{
    // Convert labels or other set types
    auto skip_volumes = make_set_lv(setup.skip_volumes);
    auto force_volumes = make_set_lv(setup.force_volumes);

    // Helper for inserting volumes
    auto geant_geo = celeritas::global_geant_geo().lock();
    auto const* volume_params = geant_geo ? geant_geo->volumes().get()
                                          : nullptr;
    SensDetInserter::MapIdLv found_id_lv;
    SensDetInserter::VecLV missing_lv;
    SensDetInserter insert_volume(
        skip_volumes, volume_params, geant_geo.get(), &found_id_lv, &missing_lv);

    // Loop over all logical volumes and map detectors to Volume IDs
    for (G4LogicalVolume const* lv : *G4LogicalVolumeStore::GetInstance())
    {
        if (lv)
        {
            if (G4VSensitiveDetector* sd = lv->GetSensitiveDetector())
            {
                // Sensitive detector is attached to the main thread
                insert_volume(lv, sd);
            }
        }
    }

    // Loop over ext-specified G4LV
    for (G4LogicalVolume const* lv : force_volumes)
    {
        insert_volume(lv);
    }

    CELER_VALIDATE(
        missing_lv.empty(),
        << "failed to find Geant4 volume(s) "
        << join_stream(missing_lv.begin(),
                       missing_lv.end(),
                       ", ",
                       [](std::ostream& os, G4LogicalVolume const* lv) {
                           os << '"' << lv->GetName() << '"';
                       })
        << " while mapping sensitive detectors");
    CELER_VALIDATE(
        !found_id_lv.empty(),
        << R"(no G4 sensitive detectors are defined: set `SetupOptions.sd.enabled` to `false` if this is expected)");

    // Unfold LV->VolId map into ImplVolume vectors
    VecLV geant_vols;
    geant_vols.reserve(found_id_lv.size());
    celer_vols_.reserve(found_id_lv.size());
    for (auto&& [id, lv] : found_id_lv)
    {
        geant_vols.push_back(lv);
        celer_vols_.push_back(id);
    }
    geant_vols_ = std::make_shared<VecLV>(std::move(geant_vols));
}

//---------------------------------------------------------------------------//
void GeantSd::setup_particles(ParticleParams const& par)
{
    CELER_EXPECT(selection_.particle_id);

    particles_ = detail::make_geant_particles(par);
}

//---------------------------------------------------------------------------//
/*!
 * Return the local hit processor.
 */
auto GeantSd::get_local_hit_processor(StreamId sid) -> Processor&
{
    return processors_.get(sid);
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
