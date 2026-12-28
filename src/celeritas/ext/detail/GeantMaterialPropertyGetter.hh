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
 * Plain \c double and \c inp::Grid values are dimensionless (e.g., refractive
 * index). A dimensioned property must be loaded as a quantity or MFP grid,
 * even if it is stored in a generic type: for example, the mean of a Gaussian
 * scintillation wavelength spectrum is loaded as an \c inp::Length and its
 * value is stored in an \c inp::NormalDistribution .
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

    // Get dimensionless scalar property
    inline bool operator()(double& dst, std::string const& name) const;

    // Get scalar property as a quantity in its own units
    template<class U>
    inline bool operator()(Quantity<U, double>& dst,
                           std::string const& name) const;

    // Get dimensionless property vector as a grid versus photon energy
    inline bool operator()(inp::Grid& dst, std::string const& name) const;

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
 * Get a dimensionless scalar property.
 */
bool GeantMaterialPropertyGetter::operator()(double& dst,
                                             std::string const& name) const
{
    if (!*this || !mpt_->ConstPropertyExists(name.c_str()))
    {
        return false;
    }
    dst = mpt_->GetConstProperty(name.c_str());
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
    // Load the raw value in CLHEP units
    double clhep_value;
    if (!(*this)(clhep_value, name))
    {
        return false;
    }
    dst = from_clhep<Quantity<U, double>>(clhep_value);
    return true;
}

//---------------------------------------------------------------------------//
/*!
 * Get a dimensionless property vector as a grid versus photon energy.
 *
 * The grid's x values are photon energies in MeV.
 */
bool GeantMaterialPropertyGetter::operator()(inp::Grid& dst,
                                             std::string const& name) const
{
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
        dst.y[i] = (*g4vector)[i];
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
    // Load the raw values in CLHEP units
    if (!(*this)(dst.grid, name))
    {
        return false;
    }
    for (auto& y : dst.grid.y)
    {
        y /= ClhepUnitValue<inp::MfpGrid::YUnit>::value();
    }
    return true;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
