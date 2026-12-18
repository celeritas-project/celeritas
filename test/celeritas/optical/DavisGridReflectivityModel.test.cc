//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/DavisGridReflectivityModel.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/optical/surface/model/DavisGridReflectivityModel.hh"

#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "corecel/Constants.hh"
#include "corecel/data/Ref.hh"
#include "corecel/math/Turn.hh"
#include "celeritas/optical/surface/model/DavisGridReflectivityExecutor.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace optical
{
namespace test
{
//---------------------------------------------------------------------------//
constexpr size_type num_bins = 90;
double const pi{constants::pi};
double const deg = native_value_from(Turn_t<double>{1.0 / 360});

//---------------------------------------------------------------------------//
// Reflectivity of bin i, as Geant4 would store it per degree: (i + 1) / 100
std::vector<double> make_reflectivity()
{
    std::vector<double> result(num_bins);
    for (size_type i = 0; i < num_bins; ++i)
    {
        result[i] = (i + 1) * 0.01;
    }
    return result;
}

//---------------------------------------------------------------------------//
// Input with 90 one-degree bins up to a quarter turn
inp::DavisGridReflection make_input()
{
    inp::DavisGridReflection input;
    input.reflectivity = make_reflectivity();
    return input;
}

//---------------------------------------------------------------------------//
// Check that the model construction fails with a message
template<class F>
void expect_error(F&& modify, std::string const& expected)
{
    auto input = make_input();
    modify(input);
    try
    {
        DavisGridReflectivityModel{SurfaceModelId{0},
                                   {{PhysSurfaceId{0}, input}}};
        ADD_FAILURE() << "no error for: " << expected;
    }
    catch (RuntimeError const& e)
    {
        EXPECT_NE(std::string::npos, std::string{e.what()}.find(expected))
            << e.what();
    }
}

//---------------------------------------------------------------------------//
TEST(DavisGridReflectivityModelTest, construct)
{
    DavisGridReflectivityModel model{
        SurfaceModelId{3},
        {{PhysSurfaceId{1}, make_input()}, {PhysSurfaceId{4}, make_input()}}};
    EXPECT_EQ("davis-grid-reflectivity", model.label());
    EXPECT_EQ(SurfaceModelId{3}, model.surface_model_id());
    ASSERT_EQ(2, model.get_surfaces().size());
    EXPECT_EQ(PhysSurfaceId{1}, model.get_surfaces()[0]);
    EXPECT_EQ(PhysSurfaceId{4}, model.get_surfaces()[1]);
}

//---------------------------------------------------------------------------//
// Calculator for data built from inputs, as the model builds them
class DavisGridReflectivityCalculatorTest : public ::celeritas::test::Test
{
  protected:
    using Calculator = DavisGridReflectivityCalculator;

    void build(inp::DavisGridReflection const& input)
    {
        data_ = build_davis_grid_reflectivity_data({{PhysSurfaceId{0}, input}});
        ref_ = make_const_ref(data_);
    }

    void SetUp() override { this->build(make_input()); }

    HostVal<DavisGridReflectivityData> data_;
    HostCRef<DavisGridReflectivityData> ref_;
};

//---------------------------------------------------------------------------//
// Calculator argument: the cosine of an incidence angle in radians
real_type cosine(double theta)
{
    return static_cast<real_type>(std::cos(theta));
}

//---------------------------------------------------------------------------//
TEST_F(DavisGridReflectivityCalculatorTest, bins)
{
    Calculator calc{ref_, SubModelId{0}};

    // Geant4 reads R[floor(theta / degree)], capped at the last of 90 values
    EXPECT_REAL_EQ(0.01, calc(cosine(0)));
    EXPECT_REAL_EQ(0.01, calc(cosine(0.5 * deg)));
    EXPECT_REAL_EQ(0.02, calc(cosine(1.5 * deg)));
    EXPECT_REAL_EQ(0.45, calc(cosine(44.9 * deg)));
    EXPECT_REAL_EQ(0.46, calc(cosine(45.5 * deg)));
    EXPECT_REAL_EQ(0.90, calc(cosine(89.5 * deg)));
}

//---------------------------------------------------------------------------//
// The cosine is not clamped by the caller: head-on is the first bin and
// grazing the last, whatever the rounding of the cosine
TEST_F(DavisGridReflectivityCalculatorTest, limits)
{
    Calculator calc{ref_, SubModelId{0}};
    constexpr real_type eps = std::numeric_limits<real_type>::epsilon();

    // Head-on: cosine one, or above one by rounding
    EXPECT_REAL_EQ(0.01, calc(1));
    EXPECT_REAL_EQ(0.01, calc(1 + eps));
    EXPECT_REAL_EQ(0.01, calc(2));
    // Grazing: cosine zero, or below zero by rounding
    EXPECT_REAL_EQ(0.90, calc(0));
    EXPECT_REAL_EQ(0.90, calc(-eps));
    EXPECT_REAL_EQ(0.90, calc(-1));
    // Just inside each limit
    EXPECT_REAL_EQ(0.01, calc(1 - eps));
    EXPECT_REAL_EQ(0.90, calc(eps));
}

//---------------------------------------------------------------------------//
// An angle just below the last edge is in the last bin, never past it, for
// bin counts where the quotient of the angle by the bin width can round up
TEST_F(DavisGridReflectivityCalculatorTest, below_last_edge)
{
    Calculator calc{ref_, SubModelId{0}};
    real_type const last_edge = static_cast<real_type>(pi / 2);
    EXPECT_REAL_EQ(0.90, calc(cosine(std::nextafter(last_edge, real_type{0}))));
    EXPECT_REAL_EQ(0.90, calc(cosine(89.999999 * deg)));

    // Bin counts that are not 90, including odd and large ones
    for (size_type n : {2, 3, 7, 1000, 100000})
    {
        inp::DavisGridReflection input;
        input.reflectivity.assign(n, 0.5);
        input.reflectivity.back() = 0.25;
        this->build(input);
        Calculator calcn{ref_, SubModelId{0}};
        EXPECT_REAL_EQ(0.25,
                       calcn(cosine(std::nextafter(last_edge, real_type{0}))))
            << n;
        EXPECT_REAL_EQ(0.25, calcn(std::nextafter(real_type{0}, real_type{1})))
            << n;
        EXPECT_REAL_EQ(0.5,
                       calcn(1 - std::numeric_limits<real_type>::epsilon()))
            << n;
    }

    // Three bins: an angle just inside the second and the third
    inp::DavisGridReflection input;
    input.reflectivity = {0.2, 0.5, 0.7};
    this->build(input);
    Calculator calc3{ref_, SubModelId{0}};
    double const third = pi / 6;
    EXPECT_REAL_EQ(0.2, calc3(cosine(0.99 * third)));
    EXPECT_REAL_EQ(0.5, calc3(cosine(1.01 * third)));
    EXPECT_REAL_EQ(0.5, calc3(cosine(1.99 * third)));
    EXPECT_REAL_EQ(0.7, calc3(cosine(2.01 * third)));
}

//---------------------------------------------------------------------------//
// Surfaces with equal values share storage; a surface with other values adds
TEST(DavisGridReflectivityModelTest, dedupe)
{
    auto other = make_input();
    other.reflectivity[0] = 0.5;
    auto const data = build_davis_grid_reflectivity_data(
        {{PhysSurfaceId{0}, make_input()},
         {PhysSurfaceId{1}, other},
         {PhysSurfaceId{2}, make_input()}});
    ASSERT_EQ(3, data.surfaces.size());
    auto const& r0 = data.surfaces[SubModelId{0}].reflectivity;
    auto const& r1 = data.surfaces[SubModelId{1}].reflectivity;
    auto const& r2 = data.surfaces[SubModelId{2}].reflectivity;
    EXPECT_EQ(r0.begin(), r2.begin());
    EXPECT_EQ(r0.end(), r2.end());
    EXPECT_NE(r0.begin(), r1.begin());
    EXPECT_EQ(2 * num_bins, data.reals.size());

    HostCRef<DavisGridReflectivityData> const ref = make_const_ref(data);
    DavisGridReflectivityCalculator calc0{ref, SubModelId{0}};
    DavisGridReflectivityCalculator calc1{ref, SubModelId{1}};
    DavisGridReflectivityCalculator calc2{ref, SubModelId{2}};
    EXPECT_REAL_EQ(0.01, calc0(cosine(0.5 * deg)));
    EXPECT_REAL_EQ(0.5, calc1(cosine(0.5 * deg)));
    EXPECT_REAL_EQ(0.01, calc2(cosine(0.5 * deg)));
    EXPECT_REAL_EQ(calc0(cosine(20.2 * deg)), calc1(cosine(20.2 * deg)));
}

//---------------------------------------------------------------------------//
TEST(DavisGridReflectivityModelTest, errors)
{
    expect_error([](auto& in) { in.reflectivity.clear(); },
                 "at least one incidence angle bin");
    expect_error([](auto& in) { in.reflectivity[7] = 1.1; }, "unit interval");
    expect_error([](auto& in) { in.reflectivity[7] = -0.1; }, "unit interval");
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
