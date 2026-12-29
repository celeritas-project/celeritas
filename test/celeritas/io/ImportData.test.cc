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

    inp::Particle par;
    par.decay_constant = 1;
    data.particles.push_back(par);

    ImportProcess proc;
    proc.lambda.x_units = ImportUnits::mev;
    proc.lambda.y_units = ImportUnits::len_inv;
    inp::UniformGrid grid;
    grid.x = {std::log(1e-3), std::log(1e2)};
    grid.y = {1, 2};
    proc.lambda.grids.push_back(grid);
    data.processes.push_back(proc);

    data.em_options.eloss.light.min_range = 1;
    data.em_options.eloss.heavy.min_range = 2;
    data.em_options.msc.lambda_limit = 3;

    convert_to_native(&data);
    EXPECT_EQ(units::NativeTraits::label(), data.units);

    // Decay constant has units of inverse time
    ASSERT_EQ(1, data.particles.size());
    EXPECT_SOFT_EQ(1 / native_value_from(usys, ImportUnits::time),
                   data.particles[0].decay_constant);

    // Table x values are log(E/MeV) and are unchanged; y values are scaled
    ASSERT_EQ(1, data.processes.size());
    auto const& result = data.processes[0].lambda.grids.at(0);
    EXPECT_EQ(grid.x[Bound::lo], result.x[Bound::lo]);
    EXPECT_EQ(grid.x[Bound::hi], result.x[Bound::hi]);
    double const len_inv = native_value_from(usys, ImportUnits::len_inv);
    EXPECT_SOFT_EQ(1 * len_inv, result.y[0]);
    EXPECT_SOFT_EQ(2 * len_inv, result.y[1]);

    // EM option lengths are scaled
    double const len = native_value_from(usys, ImportUnits::len);
    auto const& em = data.em_options;
    EXPECT_SOFT_EQ(1 * len, em.eloss.light.min_range);
    EXPECT_SOFT_EQ(2 * len, em.eloss.heavy.min_range);
    EXPECT_SOFT_EQ(3 * len, em.msc.lambda_limit);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
