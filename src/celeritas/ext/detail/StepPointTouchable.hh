//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/StepPointTouchable.hh
//---------------------------------------------------------------------------//
#pragma once

#include <G4TouchableHandle.hh>

#include "geocel/GeantGeoUtils.hh"

class G4StepPoint;

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Own a touchable and attach it to a Geant4 step point.
 *
 * The reference-counted handle is created here and shared with the step point
 * so that clients (e.g. \c LevelTouchableUpdater ) can update the touchable
 * through a reference without handling Geant4 handles.
 *
 * \warning Like other Geant4 allocated objects, this must be destroyed on the
 * thread that created it.
 */
class StepPointTouchable
{
  public:
    // Create a touchable and attach it to the step point
    explicit StepPointTouchable(G4StepPoint& step_point);

    //! Access the touchable for updating
    GeantTouchableBase& get() const
    {
        return static_cast<GeantTouchableBase&>(*handle_());
    }

  private:
    G4TouchableHandle handle_;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
