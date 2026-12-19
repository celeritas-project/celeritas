//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/inp/Particle.hh
//---------------------------------------------------------------------------//
#pragma once

#include <string>

#include "corecel/Types.hh"
#include "celeritas/Types.hh"
#include "celeritas/phys/PDGNumber.hh"

#include "Quantities.hh"

namespace celeritas
{
namespace inp
{
//---------------------------------------------------------------------------//
/*!
 * Particle data.
 */
struct Particle
{
    //! Particle name
    std::string name;
    //! PDG code (see "Review of Particle Physics")
    PDGNumber pdg;
    //! Rest mass
    Mass mass;
    //! Elementary charge
    Charge charge;
    //! Decay constant
    InvTime decay_constant{constants::stable_decay_constant};
};

//---------------------------------------------------------------------------//
}  // namespace inp
}  // namespace celeritas
