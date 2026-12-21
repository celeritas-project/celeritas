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
 * - a \em block holds the outgoing directions for one incidence angle of one
 *   degree, numbered from zero;
 * - a \em pair is one outgoing direction (azimuth, polar angle) in radians,
 *   and each block has \c num_pairs of them.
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
 * This is the one place that gives the evidence, which is of three kinds:
 * - Specular law: polished and \c Detector reflection block \em k has its
 *   specular peak at \em k - 0.87 degrees (polished) or \em k + 0.01 degrees
 *   (\c Detector , so \em S = 0), within 0.21 degrees for blocks 2 to 86.
 * - Snell's law: polished transmission block \em k obeys Snell's law at the
 *   same angle \em k - 0.87 degrees, for the index ratio 1.82 (\c Polished ,
 *   \c PolishedTeflon and \c PolishedESR , blocks 2 to 31 or more) and 1.24
 *   (\c PolishedESRGrease , blocks 2 to 52).
 * - Photon count: the number of distinct directions in a block divided by the
 *   probability of the entry it pairs with varies smoothly from block to
 *   block only for this pairing. Two limits: the generator thins some blocks
 *   by a power of two (\c Rough drops 4.0 times between entries 32 and 33),
 *   which the test removes, and a capped block (20000 pairs) carries no
 *   information (81 of the 91 \c RoughESR reflection blocks are capped). The
 *   estimate also jumps near the critical angle (\c Polished entry 34,
 *   \c PolishedESRGrease entry 54), where few transmitted photons are left.
 *
 * The data do not fix every offset. Blocks 0 and 1 are normal incidence, and
 * the files repeat blocks above about 82 degrees for \c Rough and 86 degrees
 * for the polished finishes. The reflection blocks of \c RoughESR are capped
 * (above) and those of \c RoughTeflon are diffuse, so the reflection data fix
 * neither offset. Their transmission blocks do: by the photon count,
 * \c RoughESR takes \em S = 1 (1.7 times better than the next shift, over 69
 * block pairs) and \c RoughTeflon takes \em S = 0 (1.9 times better, over 66
 * pairs). Only \c RoughESRGrease is not fixed by the data: its transmission
 * count favours \em S = 1 only 1.1 times over the next shift, so it takes
 * the offset of \c RoughESR by analogy.
 *
 * Bin zero reads block <em>S</em> : block 1 for the finishes with
 * <em>S = 1</em> , block 0 for those with <em>S = 0</em> , \c Detector
 * included. Blocks 0 and 1 are identical in all nine files, and both hold
 * normal incidence, so every finish gets normal-incidence data in bin zero.
 * (Geant4 reads no table below one degree; here bin zero has directions like
 * any other bin.) Padding pairs (0, 0) are removed, as are transmitted pairs
 * that do not point below the surface (placeholders). A table whose
 * transmission sections hold no direction at all gets an empty
 * \c transmission table.
 *
 * Each pair is stored as the azimuth and the polar angle, both in turns, in
 * single precision. Every reflected direction must point above the
 * surface. A bin with reflectivity below one but no transmitted direction
 * (a few files have one, just below the critical angle) takes the directions
 * of the nearest lower bin that has some, logged at debug level; with none
 * below, building fails. The reflectivity is returned as a separate input of
 * the Davis grid reflectivity model, piecewise constant per bin and in double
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
    Result operator()(G4OpticalSurfaceFinish finish,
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
