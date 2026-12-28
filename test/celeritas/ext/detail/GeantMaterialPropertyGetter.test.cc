//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantMaterialPropertyGetter.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/detail/GeantMaterialPropertyGetter.hh"

#include <memory>
#include <G4MaterialPropertiesTable.hh>
#include <G4SystemOfUnits.hh>

#include "corecel/math/UnitUtils.hh"
#include "celeritas/UnitTypes.hh"
#include "celeritas/inp/Quantities.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace detail
{
namespace test
{
//---------------------------------------------------------------------------//
/*!
 * Check that Geant4 properties are loaded in the expected fixed units.
 *
 * Property values are set in CLHEP units, so the loaded values are
 * independent of the unit system Celeritas is built with.
 */
class GeantMaterialPropertyGetterTest : public ::celeritas::test::Test
{
  protected:
    void SetUp() override
    {
        mpt_ = std::make_unique<G4MaterialPropertiesTable>();
    }

    GeantMaterialPropertyGetter getter() const
    {
        return GeantMaterialPropertyGetter{mpt_.get(), "test"};
    }

    //! Add an energy-dependent property at 2 and 3 eV
    void add_property(char const* name, double lo, double hi)
    {
        // Use the array overload, which is available for Geant4 10
        double energy[] = {2 * eV, 3 * eV};
        double value[] = {lo, hi};
        mpt_->AddProperty(name, energy, value, 2);
    }

    std::unique_ptr<G4MaterialPropertiesTable> mpt_;
};

//---------------------------------------------------------------------------//
TEST_F(GeantMaterialPropertyGetterTest, scalars)
{
    mpt_->AddConstProperty("WLSMEANNUMBERPHOTONS", 2.);

    auto get = this->getter();

    double num_photons{0};
    EXPECT_TRUE(get(num_photons, "WLSMEANNUMBERPHOTONS"));
    EXPECT_SOFT_EQ(2, num_photons);
}

//---------------------------------------------------------------------------//
TEST_F(GeantMaterialPropertyGetterTest, quantities)
{
    mpt_->AddConstProperty("SCINTILLATIONYIELD", 100. / MeV);
    mpt_->AddConstProperty("WLSTIMECONSTANT", 0.5 * ns);
    mpt_->AddConstProperty("ISOTHERMAL_COMPRESSIBILITY", 7.658e-23 * m3 / MeV);

    auto get = this->getter();

    Quantity<UnitInverse<units::Mev>, double> yield;
    EXPECT_TRUE(get(yield, "SCINTILLATIONYIELD"));
    EXPECT_SOFT_EQ(100, yield.value());

    inp::Time time_constant;
    EXPECT_TRUE(get(time_constant, "WLSTIMECONSTANT"));
    EXPECT_SOFT_EQ(0.5e-9, time_constant.value());

    inp::Compressibility compressibility;
    EXPECT_TRUE(get(compressibility, "ISOTHERMAL_COMPRESSIBILITY"));
    // Compare the ratio: the value is below the soft equal absolute threshold
    EXPECT_SOFT_EQ(1, compressibility.value() / 7.658e-23);
}

//---------------------------------------------------------------------------//
TEST_F(GeantMaterialPropertyGetterTest, grids)
{
    this->add_property("RINDEX", 1.3, 1.4);
    this->add_property("ABSLENGTH", 1 * m, 2 * mm);

    auto get = this->getter();

    inp::Grid rindex;
    EXPECT_TRUE(get(rindex, "RINDEX"));
    static double const expected_energy[] = {2e-6, 3e-6};
    EXPECT_VEC_SOFT_EQ(expected_energy, rindex.x);
    static double const expected_rindex[] = {1.3, 1.4};
    EXPECT_VEC_SOFT_EQ(expected_rindex, rindex.y);

    inp::MfpGrid mfp;
    EXPECT_TRUE(get(mfp, "ABSLENGTH"));
    EXPECT_VEC_SOFT_EQ(expected_energy, mfp.grid.x);
    static double const expected_mfp[] = {100, 0.2};
    EXPECT_VEC_SOFT_EQ(expected_mfp, mfp.grid.y);
}

//---------------------------------------------------------------------------//
TEST_F(GeantMaterialPropertyGetterTest, missing)
{
    // Missing properties leave the destination unchanged
    {
        auto get = this->getter();
        EXPECT_TRUE(get);

        double value{-1};
        EXPECT_FALSE(get(value, "RESOLUTIONSCALE"));
        EXPECT_EQ(-1, value);

        inp::MfpGrid mfp;
        EXPECT_FALSE(get(mfp, "ABSLENGTH"));
        EXPECT_FALSE(mfp);
    }
    // A null table has no properties
    {
        GeantMaterialPropertyGetter get{nullptr, nullptr};
        EXPECT_FALSE(get);

        inp::Time time_constant{-1};
        EXPECT_FALSE(get(time_constant, "WLSTIMECONSTANT"));
        EXPECT_EQ(-1, time_constant.value());
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
