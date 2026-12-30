//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantImporter.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Config.hh"

#include "celeritas/io/ImportData.hh"
#include "celeritas/io/ImporterInterface.hh"

#include "ScopedGeantRun.hh"

// Geant4 forward declarations
class G4VPhysicalVolume;  // IWYU pragma: keep
class G4ParticleDefinition;  // IWYU pragma: keep

namespace celeritas
{
//---------------------------------------------------------------------------//
//! DEPRECATED: Only import a subset of available Geant4 data
struct GeantImportDataSelection
{
    //! Bit flags for selecting particles and process types
    using Flags = unsigned int;
    enum : unsigned int
    {
        none = 0x0,
        dummy = 0x1,  //!< Dummy particles+processes
        em_basic = 0x2,  //!< Electron, positron, gamma
        em_ex = 0x4,  //!< Extended EM particles
        optical = 0x8,  //!< Optical particles and processes
        em = em_basic | em_ex,  //!< Any EM
        hadron = 0x10,  //!< Hadronic particles and processes
        onload = 0x20,  //!< Host-only processes inside EM (gamma-nuclear)
    };

    Flags particles = em | optical;
    bool materials = true;
    Flags processes = em | optical;

    // TODO expand/set reader flags automatically based on loaded processes
    bool reader_data = true;

    //! Linear (default) or spline interpolation (for grids that support it)
    inp::Interpolation interpolation{};
};

//---------------------------------------------------------------------------//
/*!
 * Load problem data directly from Geant4.
 *
 * This can be used to circumvent ROOT as a serialization tool, whether to
 * simplify the toolchain or to integrate better with user frameworks. As much
 * data as possible is imported (subject to the data selection); downstream
 * Celeritas classes will validate the imported data as needed.
 *
 * \code
    GeantImporter import(ScopedGeantRun("blah.gdml"));
    ImportData data = import();
   \endcode
 * or to import from an existing, initialized Geant4 state:
 * \code
    GeantImporter import(world_volume);
    ImportData data = import();
   \endcode
 */
class GeantImporter final : public ImporterInterface
{
  public:
    //!@{
    //! \name Type aliases
    using DataSelection = GeantImportDataSelection;
    using SPGeantGeo = ScopedGeantRun::SPGeantGeo;
    //!@}

  public:
    // Construct from global Geant4 geometry, assuming physics is loaded
    GeantImporter();

    // Construct by capturing a ScopedGeantRun object
    explicit GeantImporter(ScopedGeantRun&& setup);

    // Fill data from Geant4
    ImportData operator()(DataSelection const& selection);

    //! Fill all available data from Geant4
    ImportData operator()() final { return (*this)(DataSelection{}); }

    //! Get the constructed geometry if using setup (may be null)
    SPGeantGeo const& geo_params() const { return setup_.geo_params(); }

  private:
    // Optional setup if celeritas handles initialization
    ScopedGeantRun setup_;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
inline constexpr bool operator==(GeantImporter::DataSelection const& lhs,
                                 GeantImporter::DataSelection const& rhs)
{
    // clang-format off
    return    lhs.particles == rhs.particles
           && lhs.materials == rhs.materials
           && lhs.processes == rhs.processes
           && lhs.reader_data == rhs.reader_data;
    // clang-format on
}

inline constexpr bool operator!=(GeantImporter::DataSelection const& lhs,
                                 GeantImporter::DataSelection const& rhs)
{
    return !(lhs == rhs);
}

#if !CELERITAS_USE_GEANT4
inline GeantImporter::GeantImporter()
{
    CELER_NOT_CONFIGURED("Geant4");
}

// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
inline GeantImporter::GeantImporter(ScopedGeantRun&&)
{
    CELER_NOT_CONFIGURED("Geant4");
}

inline ImportData GeantImporter::operator()(DataSelection const&)
{
    CELER_ASSERT_UNREACHABLE();
}
#endif

//---------------------------------------------------------------------------//
}  // namespace celeritas
