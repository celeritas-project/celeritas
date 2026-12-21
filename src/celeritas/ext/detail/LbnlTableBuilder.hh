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
 * \c num_theta x \c num_phi values (the last two are the sizes that Geant4's
 * \c GetThetaIndexMax and \c GetPhiIndexMax return, given as arguments), with
 * the value for incidence angle
 * \f$ a \f$ degrees, theta index \f$ t \f$ and phi index \f$ p \f$ at
 * \f$ a + 91 t + 91 \cdot 45 p \f$ . A \em cell is one such value, and the
 * \em row of an incidence angle holds its cells for all \f$ t \f$ and
 * \f$ p \f$ . The value is the relative probability of reflection into the
 * direction with angles
 * \f$ \theta = -90 + 4 t \f$ and \f$ \phi = -90 + 5 p \f$ degrees.
 *
 * The result has one bin for each whole degree of incidence (edges at half
 * degrees, so a bin holds the angles that round to its degree as in Geant4),
 * no transmission, and each direction weighted by its value. Cells with the
 * first or last index of \em t or \em p are neither checked nor used, and
 * cells with value zero are omitted. The conversion from the angles to a
 * direction, and the differences from Geant4 (omitted cells, normal incidence,
 * rounding of the incidence angle), are documented with the import in
 * \rstref{LBNL tables,optical_lbnl_properties} .
 *
 * A row with no direction left, or a value in a cell that is used that is
 * negative, not finite or above one, is an error.
 */
class LbnlTableBuilder final
{
  public:
    //!@{
    //! \name Table dimensions of Geant4's LBNL data
    //! Number of whole degrees of incidence (Geant4 has no accessor)
    static constexpr size_type num_incident = 91;
    //! Degrees between theta indices (hard-coded in \c G4OpBoundaryProcess)
    static constexpr int theta_step = 4;
    //! Degrees between phi indices (hard-coded in \c G4OpBoundaryProcess)
    static constexpr int phi_step = 5;
    //!@}

  public:
    // Build the table from the values of one finish
    inp::SurfaceLookupTable operator()(Span<float const> values,
                                       size_type num_theta,
                                       size_type num_phi) const;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
