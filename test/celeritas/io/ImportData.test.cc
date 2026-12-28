//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/io/ImportData.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/io/ImportData.hh"

#include <cmath>

#include "celeritas/UnitTypes.hh"
#include "celeritas/io/ImportUnits.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//

TEST(ImportDataTest, convert_to_native)
{
    // Pick a unit system with different time and length units from native one
    UnitSystem const usys = UnitSystem::native == UnitSystem::clhep
                                ? UnitSystem::si
                                : UnitSystem::clhep;

    ImportData data;
    data.units = to_cstring(usys);

    ImportProcess proc;
    proc.lambda.x_units = ImportUnits::mev;
    proc.lambda.y_units = ImportUnits::len_inv;
    inp::UniformGrid grid;
    grid.x = {std::log(1e-3), std::log(1e2)};
    grid.y = {1, 2};
    proc.lambda.grids.push_back(grid);
    data.processes.push_back(proc);

    convert_to_native(&data);
    EXPECT_EQ(units::NativeTraits::label(), data.units);

    // Table x values are log(E/MeV) and are unchanged; y values are scaled
    ASSERT_EQ(1, data.processes.size());
    auto const& result = data.processes[0].lambda.grids.at(0);
    EXPECT_EQ(grid.x[Bound::lo], result.x[Bound::lo]);
    EXPECT_EQ(grid.x[Bound::hi], result.x[Bound::hi]);
    double const len_inv = native_value_from(usys, ImportUnits::len_inv);
    EXPECT_SOFT_EQ(1 * len_inv, result.y[0]);
    EXPECT_SOFT_EQ(2 * len_inv, result.y[1]);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
