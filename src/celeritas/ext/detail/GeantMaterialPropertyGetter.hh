//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantMaterialPropertyGetter.hh
//---------------------------------------------------------------------------//
#pragma once

#include <ostream>
#include <string>
#include <CLHEP/Units/SystemOfUnits.h>
#include <G4Material.hh>

#include "corecel/Assert.hh"
#include "corecel/cont/Range.hh"
#include "corecel/inp/Grid.hh"
#include "corecel/math/Quantity.hh"
#include "celeritas/inp/OpticalPhysics.hh"

#include "ClhepUnits.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Retrieve and store optical material properties, if present.
 *
 * Construct with a pointer to the material properties table (may be null).
 * All accessors return false if the table is null.
 *
 * Geant4 stores properties as raw values in CLHEP units. Properties stored as
 * quantities (e.g., isothermal compressibility or the WLS time constant) and
 * MFP grids are converted to the units of their type (see \c ClhepUnitValue).
 *
 * Some properties (dimensionless values like refractive index, generic
 * distributions like the Gaussian approximation of a scintillation spectrum)
 * don't carry a unit in their type. For these, the \c double and \c inp::Grid
 * overloads take the CLHEP value of the unit to store the result in: e.g., \c
 * unitless for refractive index or \c CLHEP::cm for the Gaussian wavelength
 * mean and standard deviation.
 */
class GeantMaterialPropertyGetter
{
  public:
    using MPT = G4MaterialPropertiesTable;

    // Default constructor to allow deferred construction
    GeantMaterialPropertyGetter() = default;

    // Construct with a (possibly null) properties table pointer
    inline GeantMaterialPropertyGetter(MPT const* mpt, char const* desc);

    //! True if the properties table is non-null
    explicit operator bool() const { return mpt_ != nullptr; }

    // Get scalar property in the given units
    inline bool operator()(
        double& dst, std::string const& name, double unit) const;

    // Get scalar property as a quantity in its own units
    template<class U>
    inline bool operator()(Quantity<U, double>& dst,
                           std::string const& name) const;

    // Get energy-dependent property with values in the given units
    inline bool operator()(
        inp::Grid& dst, std::string const& name, double unit) const;

    // Get a mean free path grid in its own units
    inline bool operator()(inp::MfpGrid& dst, std::string const& name) const;

    //! Get the string label
    char const* c_str() const
    {
        CELER_EXPECT(*this);
        return desc_;
    }

    //! Write description or "[INVALID]" if the properties table is null.
    friend std::ostream& operator<<(std::ostream& os,
                                    GeantMaterialPropertyGetter const& g)
    {
        if (!g)
        {
            return os << "[INVALID]";
        }
        return os << g.c_str();
    }

  private:
    MPT const* mpt_{nullptr};
    char const* desc_{nullptr};
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct with a (possibly null) properties table pointer.
 *
 * If the table is not null, the description must not be null.
 */
GeantMaterialPropertyGetter::GeantMaterialPropertyGetter(MPT const* mpt,
                                                         char const* desc)
    : mpt_{mpt}, desc_{desc}
{
    CELER_EXPECT(desc_ || (mpt_ == nullptr));
}

//---------------------------------------------------------------------------//
/*!
 * Get property for a scalar in the given units.
 */
bool GeantMaterialPropertyGetter::operator()(
    double& dst, std::string const& name, double unit) const
{
    CELER_EXPECT(unit > 0);
    if (!*this || !mpt_->ConstPropertyExists(name.c_str()))
    {
        return false;
    }
    dst = mpt_->GetConstProperty(name.c_str()) / unit;
    return true;
}

//---------------------------------------------------------------------------//
/*!
 * Get property for a scalar quantity in its own units.
 */
template<class U>
bool GeantMaterialPropertyGetter::operator()(Quantity<U, double>& dst,
                                             std::string const& name) const
{
    double clhep_value;
    if (!(*this)(clhep_value, name, unitless))
    {
        return false;
    }
    dst = from_clhep<Quantity<U, double>>(clhep_value);
    return true;
}

//---------------------------------------------------------------------------//
/*!
 * Get an energy-dependent property with values in the given units.
 *
 * The grid's x values are photon energies in MeV.
 */
bool GeantMaterialPropertyGetter::operator()(
    inp::Grid& dst, std::string const& name, double unit) const
{
    CELER_EXPECT(unit > 0);
    if (!*this)
    {
        return false;
    }
    // Geant4@10.7: G4MaterialPropertiesTable.GetProperty is not const
    // and <=10.6 require const char*
    auto const* g4vector = const_cast<MPT*>(mpt_)->GetProperty(name.c_str());
    if (!g4vector)
    {
        return false;
    }
    dst.x.resize(g4vector->GetVectorLength());
    dst.y.resize(dst.x.size());
    for (auto i : range(dst.x.size()))
    {
        dst.x[i] = g4vector->Energy(i) / CLHEP::MeV;
        dst.y[i] = (*g4vector)[i] / unit;
    }
    CELER_ENSURE(dst);
    return true;
}

//---------------------------------------------------------------------------//
/*!
 * Get a mean free path grid in its own units.
 */
bool GeantMaterialPropertyGetter::operator()(inp::MfpGrid& dst,
                                             std::string const& name) const
{
    return (*this)(
        dst.grid, name, ClhepUnitValue<inp::MfpGrid::YUnit>::value());
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
