//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/AlwaysInteractReflectivityExecutor.hh
//---------------------------------------------------------------------------//
#pragma once

#include "celeritas/optical/CoreTrackView.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Always select the surface interaction in the reflectivity step.
 */
struct AlwaysInteractReflectivityExecutor
{
    // Get the reflectivity action
    inline CELER_FUNCTION ReflectivityAction operator()(
        CoreTrackView const&) const;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Get the reflectivity action, which is always \c interact .
 */
CELER_FUNCTION ReflectivityAction
AlwaysInteractReflectivityExecutor::operator()(CoreTrackView const&) const
{
    return ReflectivityAction::interact;
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
