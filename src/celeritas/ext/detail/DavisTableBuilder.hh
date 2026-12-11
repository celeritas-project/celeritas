//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/DavisTableBuilder.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"
#include "celeritas/inp/OpticalPhysics.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Build the per-degree Davis tables from raw RealSurface data.
 *
 * The pairing follows Geant4's \c G4OpBoundaryProcess::DielectricLUTDAVIS .
 * The \c lut input to \c operator() has two sections (reflection and
 * transmission) of equally many blocks of \c pairs_per_block (azimuth, polar
 * angle) pairs in radians. The \c refl input has one reflectivity per
 * incidence bin, so the result has \c refl.size() one-degree-wide bins from
 * zero to a quarter turn. Bin zero has no directions. Bin \em i at least one
 * takes its reflected directions from block \em i - 1 of the first section
 * and its transmitted directions from block \em i of the second section.
 * Padding pairs (0, 0) are removed, as are transmitted pairs that do not point
 * below the surface (placeholders). A table whose transmission sections hold
 * no direction at all gets an empty \c transmission table.
 *
 * Each pair is stored as the azimuth in turns and the cosine of the polar
 * angle, in single precision. Every reflected direction must point above the
 * surface, and every bin with reflectivity below one must have a transmitted
 * direction.
 */
class DavisTableBuilder final
{
  public:
    // Build the table
    inp::SurfaceLookupTable operator()(Span<float const> lut,
                                       Span<float const> refl,
                                       size_type pairs_per_block) const;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
