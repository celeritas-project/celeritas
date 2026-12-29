//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantLocalStep.hh
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <G4TouchableHandle.hh>

#include "corecel/Macros.hh"
#include "corecel/cont/EnumArray.hh"
#include "geocel/GeantGeoUtils.hh"
#include "celeritas/Types.hh"

class G4Step;
class G4StepPoint;

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Allocate and own a Geant4 step and the data that must live alongside it.
 *
 * This creates a \c G4Step like the \c G4SteppingManager constructor does,
 * but with invalid values for the attributes Celeritas does not support. It
 * also creates a \c G4TouchableHistory for each step point and attaches it
 * to that point. Both step points and both touchables are always allocated
 * since there are few instances and they are small. The step is meant to be
 * shared (e.g., by \c HitProcessor, \c OnloadProcessor, and
 * \c GeantTrackReconstruction ) using a \c shared_ptr .
 *
 * \warning Geant4 allocates steps, step points, and touchables from
 * thread-local allocators, so this class \b must be created and destroyed on
 * the same thread (in an MT application, a worker thread).
 *
 * \note A step point may be deleted from the step by the user of this class
 * (see \c GeantStepView::delete_step_point ), so \c step_point returns
 * a pointer that can be null.
 */
class GeantLocalStep
{
  public:
    //!@{
    //! \name Type aliases
    using SPLocalStep = std::shared_ptr<GeantLocalStep>;
    //!@}

  public:
    // Allocate and initialize the step, step points, and touchables
    GeantLocalStep();
    ~GeantLocalStep();
    CELER_DELETE_COPY_MOVE(GeantLocalStep);

    //! Access the Geant4 step
    G4Step& step() const { return *step_; }

    // Access a step point, which is null if deleted from the step
    G4StepPoint* step_point(StepPoint) const;

    // Access the touchable attached to a step point
    GeantTouchableBase& touchable(StepPoint) const;

  private:
    std::unique_ptr<G4Step> step_;
    EnumArray<StepPoint, G4TouchableHandle> touchable_;
};

//---------------------------------------------------------------------------//
}  // namespace celeritas
