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
 * The \c lut input to \c operator() is indexed as
 * <code>lut[section][block][pair][azimuth, polar angle]</code> , where
 * - the \em section is reflection or transmission, of equally many blocks;
 * - a \em block holds the outgoing directions for one incidence angle bin of
 *   one degree;
 * - a \em pair is one outgoing direction (azimuth, polar angle) in radians,
 *   and each block has \c pairs_per_block of them.
 *
 * The \c refl input has one reflectivity per incidence bin, so the result has
 * \c refl.size() one-degree-wide bins from zero to a quarter turn. Bin \em i
 * at least one takes its reflected directions from block \em i - 1 of the
 * reflection section and its transmitted directions from block \em i of the
 * transmission section. Bin zero has no directions: below one degree Geant4
 * does not read the table, and reflects or transmits the photon without
 * changing its line. Padding pairs (0, 0) are removed, as are transmitted
 * pairs that do not point below the surface (placeholders). A table whose
 * transmission sections hold no direction at all gets an empty
 * \c transmission table.
 *
 * Each pair is stored as the azimuth in turns and the cosine of the polar
 * angle, in single precision. Every reflected direction must point above the
 * surface, and every bin with reflectivity below one must have a transmitted
 * direction. The reflectivity is returned as a separate input of the Davis
 * grid reflectivity model, piecewise constant per bin and in double
 * precision.
 */
class DavisTableBuilder final
{
  public:
    //! Reflectivity and look-up table of one Davis finish
    struct Result
    {
        inp::DavisGridReflection reflectivity;
        inp::SurfaceLookupTable table;
    };

  public:
    // Build the reflectivity and the table
    Result operator()(Span<float const> lut,
                      Span<float const> refl,
                      size_type pairs_per_block) const;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
