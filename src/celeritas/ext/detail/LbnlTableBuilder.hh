//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/LbnlTableBuilder.hh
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
 * Build a look-up table from Geant4's LBNL angular distribution data.
 *
 * The input is the data of one finish of Geant4's \c dielectric_LUT surface
 * (\c G4OpticalSurface::GetAngularDistributionValue ): \c num_incident x
 * \c num_theta x \c num_phi values, with the value for incidence angle
 * \f$ a \f$ degrees, theta index \f$ t \f$ and phi index \f$ p \f$ at
 * \f$ a + 91 t + 91 \cdot 45 p \f$ . The value is the relative probability
 * of reflection into the direction with angles
 * \f$ \theta = -90 + 4 t \f$ and \f$ \phi = -90 + 5 p \f$ degrees.
 * \c G4OpBoundaryProcess::DielectricLUT starts from the reversed photon
 * direction, rotates it about the normal of the plane of incidence by
 * \f$ \theta_i - \theta \f$ (\f$ \theta_i \f$ is the incidence angle),
 * then rotates it by \f$ -\phi \f$ about the axis perpendicular to both.
 * With \f$ \mathbf{t} \f$ the unit vector along the photon direction
 * tangent to the surface and \f$ \mathbf{s} \f$ along \f$ \mathbf{n} \times
 * \mathbf{d} \f$ , the result is
 * \f[
 *   \cos\epsilon = \cos\phi\cos\theta, \quad
 *   \sin\epsilon\cos\alpha = -\cos\phi\sin\theta, \quad
 *   \sin\epsilon\sin\alpha = \sin\phi
 * \f]
 * for the polar angle \f$ \epsilon \f$ from the normal and the azimuth
 * \f$ \alpha \f$ from \f$ \mathbf{t} \f$ toward \f$ \mathbf{s} \f$ , which
 * does not depend on the incidence angle. The result has one bin for each
 * whole degree of incidence (edges at half degrees, so a bin holds the angles
 * that round to its degree as in Geant4), reflectivity one, no transmission,
 * and each direction weighted by its value. Cells with value zero are
 * omitted.
 *
 * Differences from Geant4 11.4.3 (the interactor documents the rest):
 *  - Geant4 draws the theta index below 44 and the phi index below 36
 *    (\c shootInt(max - 1) ) so the last index of each is never used
 *    (Geant4 Bugzilla 2817); the builder omits these cells, as Geant4 does
 *    not sample them.
 *  - A direction with \f$ \theta = -90 \f$ or \f$ \phi = -90 \f$ degrees
 *    (theta or phi index zero) is tangent to the surface, \f$ \cos\epsilon
 *    = 0 \f$ . Geant4 repeats the whole sampling, including the choice
 *    between reflection and absorption or transmission, only if the rounded
 *    result does not point away from the surface (\f$ \cos\epsilon \le 0 \f$
 *    ). The rounded result of nearly all such draws has a positive
 *    \f$ \cos\epsilon \approx 10^{-17} \f$ (since \f$ \cos(-\pi/2) \f$ is
 *    positive in double precision), so Geant4 keeps them and they leave along
 *    the tangent: the tangent share of reflected photons is 0.2438 at
 *    \f$ q = 0.2444 \f$ (polishedlumirrorair, 85.1 degrees). The builder
 *    omits these cells, so for reflectivity \f$ R < 1 \f$ the reflection
 *    probability is \f$ R \f$ . Geant4's value differs only by the repeated
 *    draws, and would be \f$ R (1 - q) / (1 - R q) \f$ if all were repeated,
 *    with \f$ q \f$ the weight fraction of the omitted cells in the sampled
 *    cells (up to 0.70 at grazing incidence).
 *  - At exactly normal incidence, the azimuth is measured from an arbitrary
 *    in-plane direction (Geant4 uses \c G4ThreeVector::orthogonal ).
 *  - Incidence angles exactly half way between two degrees go to the upper
 *    bin; Geant4's \c lrint rounds them to the even degree.
 *
 * A table row with no direction left, or a value that is negative, not
 * finite or above one, is an error.
 */
class LbnlTableBuilder final
{
  public:
    //!@{
    //! \name Table dimensions of Geant4's LBNL data
    static constexpr size_type num_incident = 91;
    static constexpr size_type num_theta = 45;
    static constexpr size_type num_phi = 37;
    //!@}

  public:
    // Build the table from the values of one finish
    inp::SurfaceLookupTable operator()(Span<float const> values) const;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
