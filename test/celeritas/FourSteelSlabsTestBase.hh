//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/FourSteelSlabsTestBase.hh
//---------------------------------------------------------------------------//
#pragma once

#include "ImportedDataTestBase.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
/*!
 * Test harness for the "four steel slabs" problem using hardcoded physics data.
 *
 * The imported data are built once and shared across all unit tests (see \c
 * four_steel_slabs_import_data ); a daughter class may modify the shared
 * data copy before it is cached by overriding \c fixup_data .
 * Geant4 data files (Seltzer-Berger, Livermore, etc.) are loaded on demand
 * by \c setup::physics_from .
 */
class FourSteelSlabsTestBase : public ImportedDataTestBase
{
  public:
    //! Geometry file name
    std::string_view gdml_basename() const final { return "four-steel-slabs"; }

  protected:
    // Access lazily built static imported data
    ImportData const& imported_data() const final;

    //! Daughter class can modify data after construction
    virtual void fixup_data(ImportData&) const {}

    SPConstTrackInit build_init() override { CELER_ASSERT_UNREACHABLE(); }
    SPConstAction build_along_step() override { CELER_ASSERT_UNREACHABLE(); }
};

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
