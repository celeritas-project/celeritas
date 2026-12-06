//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/FourSteelSlabsTestBase.cc
//---------------------------------------------------------------------------//
#include "FourSteelSlabsTestBase.hh"

#include <typeinfo>

#include "celeritas/io/ImportData.hh"
#include "celeritas/setup/Import.hh"

#include "FourSteelSlabsData.hh"
#include "PersistentSP.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
/*!
 * Lazily build the hardcoded data.
 */
auto FourSteelSlabsTestBase::imported_data() const -> ImportData const&
{
    static PersistentSP<ImportData const> pid{"four steel slabs data"};

    // Get filename based on unit test name
    ::testing::TestInfo const* const test_info
        = ::testing::UnitTest::GetInstance()->current_test_info();
    CELER_ASSERT(test_info);

    // The cache key is the test suite name, since fixups may differ
    pid.lazy_update(test_info->name(), [&] {
        auto result = four_steel_slabs_import_data();

        // Delete unwanted data that could cause physics readers to try to load
        this->fixup_data(result);

        // The hardcoded data omit file-based data
        setup::physics_from(inp::PhysicsFromGeantFiles{}, result);

        return std::make_shared<ImportData>(std::move(result));
    });
    auto const& result = *pid.value();
    CELER_ENSURE(!result.phys_materials.empty()
                 && !result.geo_materials.empty() && !result.particles.empty());
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
