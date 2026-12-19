//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/inp/Quantities.hh
//! \brief Fixed-unit quantities for problem input
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/math/Quantity.hh"
#include "celeritas/UnitTypes.hh"

namespace celeritas
{
namespace inp
{
//---------------------------------------------------------------------------//
/*!
 * \name Input quantities
 *
 * Dimensioned input values are stored in a fixed unit for each dimension,
 * independent of the unit system Celeritas is built with. They are converted
 * to native units (e.g., with \c native_value_from ) when constructing the
 * runtime data. Values that are only used by a single input may define
 * their own fixed-unit quantity alongside it.
 */
//!@{
using Charge = Quantity<units::EElectron, double>;
using Compressibility = Quantity<units::MeterCubedPerMev, double>;
using Energy = Quantity<units::Mev, double>;
using InvTime = Quantity<UnitInverse<units::Second>, double>;
using Length = Quantity<units::Centimeter, double>;
using Mass = Quantity<units::MevPerCsq, double>;
using Time = Quantity<units::Second, double>;
//!@}

//---------------------------------------------------------------------------//
}  // namespace inp
}  // namespace celeritas
