//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/StepPointTouchable.cc
//---------------------------------------------------------------------------//
#include "StepPointTouchable.hh"

#include <G4StepPoint.hh>
#include <G4TouchableHistory.hh>

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Create a touchable and attach it to the step point.
 */
StepPointTouchable::StepPointTouchable(G4StepPoint& step_point)
    : handle_{new G4TouchableHistory}
{
    step_point.SetTouchableHandle(handle_);
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
