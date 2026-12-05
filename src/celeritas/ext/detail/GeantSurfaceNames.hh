//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantSurfaceNames.hh
//---------------------------------------------------------------------------//
#pragma once

#include <G4OpticalSurface.hh>

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
// Get a string corresponding to the Geant4 optical surface finish
char const* to_cstring(G4OpticalSurfaceFinish value);

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
