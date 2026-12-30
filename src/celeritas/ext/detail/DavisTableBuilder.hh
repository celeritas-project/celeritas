//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/DavisTableBuilder.hh
//---------------------------------------------------------------------------//
#pragma once

#include <G4OpticalSurface.hh>

#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"
#include "celeritas/inp/OpticalPhysics.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Build the Davis tables, in one-degree incidence bins, from raw RealSurface
 * data.
 *
 * The \c lut input to \c operator() is indexed as
 * <code>lut[section][block][pair][azimuth, polar angle]</code> , where
 * - a \em section is reflection or transmission, and the two have equally
 *   many blocks;
 * - a \em block holds the outgoing directions for one incidence angle,
 *   numbered from zero; consecutive blocks are one degree apart;
 * - a \em pair is one outgoing direction (azimuth, polar angle) in radians,
 *   and each block has \c num_pairs of them.
 *
 * A \em block is thus the file's record for one incident angular bin, but
 * block and bin numbers differ by the offset \em S (zero or one, see below):
 * bin \em i takes block <em>i + S</em> .
 *
 * The \c refl input has one reflectivity per \em entry, and entry \em i is
 * the \em i th incidence bin of one degree, counted from zero. The result has
 * \c refl.size() such bins from zero to a quarter turn.
 *
 * The pairing of entries and blocks differs from Geant4's
 * \c G4OpBoundaryProcess::DielectricLUTDAVIS , which reads reflection block
 * \em i - 1 and transmission block \em i for entry \em i . In the
 * RealSurface 2.2 files, the reflection and transmission blocks of one index
 * hold the same incidence angle. Entry \em i takes reflection block
 * <em>i + S</em> and transmission block <em>i + S</em> , where the offset
 * \em S is one for the polished finishes, \c RoughESR and
 * \c RoughESRGrease , and zero for \c Rough , \c RoughTeflon and
 * \c Detector . Compared with that pairing, Geant4 reads
 * - for \em S = 1: a reflection block two too low and a transmission block
 *   one too low;
 * - for \em S = 0: a reflection block one too low and the right transmission
 *   block.
 *
 * Evidence: for the polished finishes and \c Detector , only with this
 * pairing does the histogram peak of the outgoing polar angle in the
 * reflection block an entry reads lie within 0.2 degrees of that entry's
 * bin, and do the polished transmission blocks obey Snell's law at that
 * angle. For \c Rough , \c RoughESR and \c RoughTeflon , the number of
 * distinct directions in a block, divided by the reflection or transmission
 * probability of the entry it pairs with, estimates the photons simulated at
 * that angle, so it varies smoothly from block to block only for the right
 * offset; \c RoughESR and \c RoughTeflon are fixed by their transmission
 * blocks only. The data do not fix \c RoughESRGrease , which takes the
 * offset of \c RoughESR by analogy.
 *
 * Bin zero reads block <em>S</em> : block 1 for the finishes with
 * <em>S = 1</em> , block 0 for those with <em>S = 0</em> , \c Detector
 * included. Blocks 0 and 1 are identical in all nine files, and both hold
 * normal incidence, so every finish gets normal-incidence data in bin zero.
 * (Geant4 reads no table below one degree: it treats such a photon as
 * normally incident, so it goes straight back or straight through. Here bin
 * zero has directions like any other bin.) Padding pairs (0, 0) are removed,
 * as are transmitted pairs that do not point below the surface
 * (placeholders). A table whose transmission section holds no direction at all
 * gets an empty \c transmission table.
 *
 * Each pair is stored as the azimuth and the polar angle, both in turns, in
 * single precision. Every reflected direction must point above the
 * surface. In a table with transmitted directions, a bin with reflectivity
 * below one but no transmitted direction (a few files have one, just below
 * the critical angle) takes the directions of the nearest lower bin that has
 * some, logged at debug level; with none below, building fails. The
 * reflectivity is stored with the table, one value per bin in double
 * precision.
 */
class DavisTableBuilder final
{
  public:
    // Build the look-up table, with its reflectivity, of one finish
    inp::SurfaceLookupTable operator()(G4OpticalSurfaceFinish finish,
                                       Span<float const> lut,
                                       Span<float const> refl,
                                       size_type num_pairs) const;

  private:
    // Offset S between reflectivity entry and data block for a finish
    static size_type block_shift(G4OpticalSurfaceFinish finish);
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
