//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/DavisGridReflectivity.test.cc
//---------------------------------------------------------------------------//
#include <string>
#include <vector>

#include "corecel/Constants.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/data/DedupeCollectionBuilder.hh"
#include "corecel/data/Ref.hh"
#include "corecel/grid/UniformGrid.hh"
#include "corecel/math/Turn.hh"
#include "celeritas/optical/surface/model/DavisGridReflectivityExecutor.hh"
#include "celeritas/optical/surface/model/DavisGridReflectivityModel.hh"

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
double const deg = pi / 180;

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
// Input with one-degree bins up to a quarter turn
inp::DavisGridReflection make_input()
{
    inp::DavisGridReflection input;
    input.incident_polar_grid = {Turn_t<double>{0}, Turn_t<double>{0.25}, 91};
    input.reflectivity = make_reflectivity();
    return input;
}

//---------------------------------------------------------------------------//
// Build data for one surface with one-degree bins
class DavisGridReflectivityCalculatorTest : public ::celeritas::test::Test
{
  protected:
    using Calculator = DavisGridReflectivityCalculator;

    void SetUp() override
    {
        DavisGridReflectivityRecord record;
        record.incident_polar = UniformGridData::from_bounds({0, pi / 2}, 91);
        auto values = make_reflectivity();
        record.reflectivity = DedupeCollectionBuilder{&data_.reals}.insert_back(
            values.begin(), values.end());
        CollectionBuilder{&data_.surfaces}.push_back(record);
        ref_ = make_const_ref(data_);
    }

    HostVal<DavisGridReflectivityData> data_;
    HostCRef<DavisGridReflectivityData> ref_;
};

//---------------------------------------------------------------------------//
TEST_F(DavisGridReflectivityCalculatorTest, bins)
{
    Calculator calc{ref_, SubModelId{0}};

    // Geant4 reads R[floor(theta / degree)], capped at the last of 90 values
    EXPECT_REAL_EQ(0.01, calc(0));
    EXPECT_REAL_EQ(0.01, calc(0.5 * deg));
    EXPECT_REAL_EQ(0.02, calc(1.5 * deg));
    EXPECT_REAL_EQ(0.45, calc(44.9 * deg));
    EXPECT_REAL_EQ(0.90, calc(89.5 * deg));
    // At and above the last edge: last bin
    EXPECT_REAL_EQ(0.90, calc(pi / 2));
    EXPECT_REAL_EQ(0.90, calc(pi));
}

//---------------------------------------------------------------------------//
TEST_F(DavisGridReflectivityCalculatorTest, edges)
{
    Calculator calc{ref_, SubModelId{0}};

    // An edge belongs to the bin above it (checked at edges that are not
    // rounded down in single precision)
    UniformGrid grid{ref_.surfaces[SubModelId{0}].incident_polar};
    EXPECT_REAL_EQ(0.01, calc(grid[0]));
    EXPECT_REAL_EQ(0.02, calc(grid[1]));
    EXPECT_REAL_EQ(0.46, calc(grid[45]));
    EXPECT_REAL_EQ(0.90, calc(grid[89]));
    EXPECT_REAL_EQ(0.90, calc(grid[90]));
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
// The model converts the input turns to radians and looks values up by bin
TEST(DavisGridReflectivityModelTest, lookup)
{
    DavisGridReflectivityModel model{SurfaceModelId{0},
                                     {{PhysSurfaceId{0}, make_input()}}};
    DavisGridReflectivityCalculator calc{model.host_ref(), SubModelId{0}};
    EXPECT_REAL_EQ(0.01, calc(0.5 * deg));
    EXPECT_REAL_EQ(0.46, calc(45.5 * deg));
    EXPECT_REAL_EQ(0.90, calc(89.5 * deg));
    EXPECT_REAL_EQ(0.90, calc(pi));
}

//---------------------------------------------------------------------------//
// A grid ending before a quarter turn is allowed: 90 bins of 0.8 degrees
TEST(DavisGridReflectivityModelTest, short_grid)
{
    auto input = make_input();
    input.incident_polar_grid.max = Turn_t<double>{0.2};
    DavisGridReflectivityModel model{SurfaceModelId{0},
                                     {{PhysSurfaceId{0}, input}}};
    DavisGridReflectivityCalculator calc{model.host_ref(), SubModelId{0}};
    EXPECT_REAL_EQ(0.01, calc(0.4 * deg));
    EXPECT_REAL_EQ(0.02, calc(1.2 * deg));
    EXPECT_REAL_EQ(0.90, calc(71.6 * deg));
    // At and above the last edge (72 degrees): last bin
    EXPECT_REAL_EQ(0.90, calc(80 * deg));
}

//---------------------------------------------------------------------------//
// Surfaces with equal values share storage; a surface with other values adds
TEST(DavisGridReflectivityModelTest, dedupe)
{
    auto other = make_input();
    other.reflectivity[0] = 0.5;
    DavisGridReflectivityModel model{SurfaceModelId{0},
                                     {{PhysSurfaceId{0}, make_input()},
                                      {PhysSurfaceId{1}, other},
                                      {PhysSurfaceId{2}, make_input()}}};
    auto const& data = model.host_ref();
    ASSERT_EQ(3, data.surfaces.size());
    auto const& r0 = data.surfaces[SubModelId{0}].reflectivity;
    auto const& r1 = data.surfaces[SubModelId{1}].reflectivity;
    auto const& r2 = data.surfaces[SubModelId{2}].reflectivity;
    EXPECT_EQ(r0.begin(), r2.begin());
    EXPECT_EQ(r0.end(), r2.end());
    EXPECT_NE(r0.begin(), r1.begin());
    EXPECT_EQ(2 * num_bins, data.reals.size());

    DavisGridReflectivityCalculator calc0{data, SubModelId{0}};
    DavisGridReflectivityCalculator calc1{data, SubModelId{1}};
    DavisGridReflectivityCalculator calc2{data, SubModelId{2}};
    EXPECT_REAL_EQ(0.01, calc0(0.5 * deg));
    EXPECT_REAL_EQ(0.5, calc1(0.5 * deg));
    EXPECT_REAL_EQ(0.01, calc2(0.5 * deg));
    EXPECT_REAL_EQ(calc0(20.2 * deg), calc1(20.2 * deg));
}

//---------------------------------------------------------------------------//
TEST(DavisGridReflectivityModelTest, errors)
{
    expect_error([](auto& in) { in.incident_polar_grid.num = 1; },
                 "at least one incidence angle bin");
    expect_error([](auto& in) { in.reflectivity.pop_back(); },
                 "89 reflectivities but 90 incidence angle bins");
    expect_error(
        [](auto& in) { in.incident_polar_grid.min = Turn_t<double>{0.01}; },
        "from 0 to at most");
    expect_error(
        [](auto& in) { in.incident_polar_grid.max = Turn_t<double>{0.3}; },
        "from 0 to at most");
    expect_error([](auto& in) { in.reflectivity[7] = 1.1; }, "unit interval");
    expect_error([](auto& in) { in.reflectivity[7] = -0.1; }, "unit interval");
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
