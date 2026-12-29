//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/LevelTouchableUpdater.hh
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <vector>

#include "geocel/g4/GeantNavHistoryUpdater.hh"
#include "celeritas/Types.hh"
#include "celeritas/user/DetectorSteps.hh"

#include "TouchableUpdaterInterface.hh"

class G4Navigator;
class G4LogicalVolume;
class G4VPhysicalVolume;
class G4NavigationHistory;

namespace celeritas
{
class GeantGeoParams;
//---------------------------------------------------------------------------//
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Update a Geant4 "touchable" using volume instances at each level.
 *
 * Detector steps store a single \c VolumeUniqueInstanceId per step point:
 * the path from the world volume is reconstructed with \c VolumePathFinder .
 */
class LevelTouchableUpdater final : public TouchableUpdaterInterface
{
  public:
    //!@{
    //! \name Type aliases
    using SpanVolInst = Span<VolumeInstanceId const>;
    using SPConstGeantGeo = std::shared_ptr<GeantGeoParams const>;
    //!@}

  public:
    // Construct with the geometry
    explicit LevelTouchableUpdater(SPConstGeantGeo);

    // Destroy pointers
    ~LevelTouchableUpdater() final;

    // Update from a particular detector step
    bool operator()(DetectorStepOutput const& out,
                    size_type step_index,
                    StepPoint step_point,
                    GeantTouchableBase* touchable) final;

    // Initialize from a span of volume instances
    bool operator()(SpanVolInst ids, GeantTouchableBase* touchable);

  private:
    SPConstGeantGeo geo_;
    // Scratch space for reconstructing the volume path from a unique instance
    std::vector<VolumeInstanceId> path_buffer_;
    // Temporary history
    std::unique_ptr<G4NavigationHistory> nav_hist_;
    // History updater
    GeantNavHistoryUpdater update_history_;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
