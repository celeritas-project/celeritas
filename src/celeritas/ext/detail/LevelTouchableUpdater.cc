//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/LevelTouchableUpdater.cc
//---------------------------------------------------------------------------//
#include "LevelTouchableUpdater.hh"

#include <G4NavigationHistory.hh>
#include <G4VPhysicalVolume.hh>
#include <G4VTouchable.hh>

#include "geocel/GeantGeoParams.hh"
#include "geocel/VolumeParams.hh"
#include "geocel/VolumePathFinder.hh"
#include "celeritas/user/DetectorSteps.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Construct with the geometry.
 */
LevelTouchableUpdater::LevelTouchableUpdater(SPConstGeantGeo geo)
    : geo_{std::move(geo)}
    , nav_hist_{std::make_unique<G4NavigationHistory>()}
    , update_history_{*geo_}
{
    CELER_EXPECT(geo_);
    CELER_EXPECT(geo_->volumes());
    path_buffer_.resize(geo_->volumes()->num_volume_levels());
}

//---------------------------------------------------------------------------//
//! Destroy pointers.
LevelTouchableUpdater::~LevelTouchableUpdater() = default;

//---------------------------------------------------------------------------//
/*!
 * Update from a particular detector step.
 */
bool LevelTouchableUpdater::operator()(DetectorStepOutput const& out,
                                       size_type i,
                                       StepPoint step_point,
                                       GeantTouchableBase* touchable)
{
    CELER_EXPECT(i < out.size());
    CELER_EXPECT(i < out.points[step_point].volume_unique_instance.size());

    // An invalid unique instance indicates "outside"
    SpanVolInst path;
    if (auto uid = out.points[step_point].volume_unique_instance[i])
    {
        auto const& vols = *geo_->volumes();
        auto scratch = make_span(path_buffer_);

        // The path finder omits the world volume's enclosing instance (if
        // any), which is always the first level of a navigation history
        size_type num_prefix = 0;
        if (auto world_inst = vols.world_instance())
        {
            scratch[num_prefix++] = world_inst;
        }
        VolumePathFinder find_path{vols.host_ref(),
                                   scratch.subspan(num_prefix)};
        auto remaining = find_path(uid);
        path = SpanVolInst{scratch.data(), num_prefix + remaining.size()};
    }
    return (*this)(path, touchable);
}

//---------------------------------------------------------------------------//
/*!
 * Initialize from a span of volume instances.
 *
 * An empty input indicates "outside".
 */
bool LevelTouchableUpdater::operator()(SpanVolInst ids,
                                       GeantTouchableBase* touchable)
{
    CELER_EXPECT(touchable);

    // Use the volume instances to reconstruct a nav history
    update_history_(ids, nav_hist_.get());

    // Copy to the given touchable
    touchable->UpdateYourself(nav_hist_->GetTopVolume(), nav_hist_.get());
    return true;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
