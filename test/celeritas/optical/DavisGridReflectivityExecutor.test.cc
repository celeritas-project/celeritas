//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/DavisGridReflectivityExecutor.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/optical/surface/model/DavisGridReflectivityExecutor.hh"

#include <cmath>
#include <vector>

#include "corecel/Constants.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/data/DedupeCollectionBuilder.hh"
#include "corecel/data/Ref.hh"
#include "corecel/grid/UniformGrid.hh"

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
// The largest angle below the last grid point is in the last bin
TEST_F(DavisGridReflectivityCalculatorTest, below_last_edge)
{
    Calculator calc{ref_, SubModelId{0}};
    EXPECT_REAL_EQ(0.90, calc(std::nextafter(pi / 2, 0.0)));

    // Grid with 3 bins
    HostVal<DavisGridReflectivityData> data;
    DavisGridReflectivityRecord record;
    record.incident_polar = UniformGridData::from_bounds({0, pi / 2}, 4);
    std::vector<double> const values{0.2, 0.5, 0.7};
    record.reflectivity = DedupeCollectionBuilder{&data.reals}.insert_back(
        values.begin(), values.end());
    CollectionBuilder{&data.surfaces}.push_back(record);
    HostCRef<DavisGridReflectivityData> ref = make_const_ref(data);
    Calculator calc3{ref, SubModelId{0}};
    UniformGrid grid{ref.surfaces[SubModelId{0}].incident_polar};
    EXPECT_REAL_EQ(0.7, calc3(std::nextafter(grid.back(), 0.0)));
    EXPECT_REAL_EQ(0.5, calc3(std::nextafter(grid[2], 0.0)));
    EXPECT_REAL_EQ(0.7, calc3(grid[2]));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
