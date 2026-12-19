//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/ClhepUnits.hh
//---------------------------------------------------------------------------//
#pragma once

#include <CLHEP/Units/SystemOfUnits.h>

#include "corecel/math/Quantity.hh"
#include "corecel/math/UnitUtils.hh"
#include "celeritas/UnitTypes.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Value of a Celeritas unit in the CLHEP unit system.
 *
 * This is specialized only for the fixed units of \c inp quantities and their
 * inverses, so converting to any other unit fails to compile.
 */
template<class U>
struct ClhepUnitValue
{
    static_assert(sizeof(U) == 0, "no CLHEP value is defined for this unit");
};

template<>
struct ClhepUnitValue<units::Mev>
{
    static constexpr double value() { return CLHEP::MeV; }
};

template<>
struct ClhepUnitValue<units::Centimeter>
{
    static constexpr double value() { return CLHEP::cm; }
};

template<>
struct ClhepUnitValue<units::Second>
{
    static constexpr double value() { return CLHEP::s; }
};

template<>
struct ClhepUnitValue<units::MeterCubedPerMev>
{
    static constexpr double value() { return CLHEP::m3 / CLHEP::MeV; }
};

template<class U>
struct ClhepUnitValue<UnitInverse<U>>
{
    static constexpr double value() { return 1 / ClhepUnitValue<U>::value(); }
};

//---------------------------------------------------------------------------//
/*!
 * Convert a raw Geant4 value to a fixed-unit quantity.
 *
 * Geant4 stores dimensioned values as doubles in the CLHEP unit system. The
 * unit of the quantity determines the conversion, so the unit never has to be
 * repeated at the call site:
 * \code
   msc.lambda_limit = from_clhep<inp::Length>(g4.MscLambdaLimit());
   \endcode
 */
template<class Q>
constexpr Q from_clhep(double value)
{
    return Q{value / ClhepUnitValue<typename Q::unit_type>::value()};
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
