//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/FourSteelSlabsData.hh
//---------------------------------------------------------------------------//
#pragma once

namespace celeritas
{
struct ImportData;

namespace test
{
//---------------------------------------------------------------------------//
// Build a copy of the hardcoded "four steel slabs" physics import data
ImportData four_steel_slabs_import_data();

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
