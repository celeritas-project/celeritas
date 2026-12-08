//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file Test.cc
//---------------------------------------------------------------------------//
#include "Test.hh"

#include <algorithm>
#include <cctype>
#include <filesystem>

#include "celeritas_test_config.h"

#include "corecel/Assert.hh"
#include "corecel/Types.hh"
#include "corecel/io/Logger.hh"
#include "corecel/sys/Environment.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
/*!
 * Get the path to a test file at `{source}/test/{subdir}/data/{filename}`.
 *
 * \post The given input file exists.
 */
std::string Test::test_data_path(std::string_view subdir,
                                 std::string_view filename)
{
    namespace fs = std::filesystem;

    fs::path path = fs::path(celeritas_source_dir) / "test" / subdir / "data"
                    / filename;
    if (!filename.empty())
    {
        CELER_VALIDATE(fs::exists(path),
                       << "Failed to open test data file at '" << path.string()
                       << "'");
    }
    return path.string();
}

//---------------------------------------------------------------------------//
/*!
 * Generate test-unique filename.
 */
std::string Test::make_unique_filename(std::string_view ext)
{
    // Get filename based on unit test name
    ::testing::TestInfo const* const test_info
        = ::testing::UnitTest::GetInstance()->current_test_info();
    CELER_ASSERT(test_info);

    // Convert test case to lowercase
    std::string case_name = test_info->test_case_name();
    std::string test_name = test_info->name();

    // Delete "Test", "DISABLED"; make lowercase; make sure not empty
    for (auto* str : {&case_name, &test_name})
    {
        for (std::string replace : {"Test", "DISABLED"})
        {
            auto pos = str->rfind(replace);
            while (pos != std::string::npos)
            {
                str->replace(pos, replace.size(), "", 0);
                pos = str->rfind(replace);
            }
        }
        std::transform(str->begin(),
                       str->end(),
                       str->begin(),
                       [](unsigned char c) { return std::tolower(c); });
        if (str->empty())
        {
            *str = "test";
        }

        {
            // Strip leading underscores
            auto iter = str->begin();
            while (iter != str->end() && *iter == '_')
                ++iter;
            str->erase(str->begin(), iter);
        }
        {
            // Strip trailing underscores
            auto iter = str->rbegin();
            while (iter != str->rend() && *iter == '_')
                ++iter;
            str->erase(iter.base(), str->end());
        }

        // Replace slashes/underscores with dashes
        for (char& c : *str)
        {
            if (c == '/' || c == '_')
                c = '-';
        }
    }

    // Concatenate string
    std::ostringstream os;
    os << case_name << '-' << test_name;

    if (filename_counter_ > 0)
    {
        os << '-' << filename_counter_;
    }
    ++filename_counter_;

    os << ext;

    return os.str();
}

//---------------------------------------------------------------------------//
/*!
 * True if strict testing is required.
 *
 * This is set during CI tests so that "loose" tests (which might depend on the
 * environment) are enabled inside the CI.
 */
bool Test::strict_testing()
{
    static bool result = [] {
        constexpr bool is_ref = is_reference_rng && is_reference_geo
                                && is_reference_phys;
        auto flag = getenv_flag("CELER_TEST_STRICT", is_ref);
        CELER_LOG(info)
            << "Set strict_testing to " << std::boolalpha << flag.value << ' '
            << (flag.defaulted ? "by default" : "from CELER_TEST_STRICT");
        return flag.value;
    }();
    return result;
}

//---------------------------------------------------------------------------//
// Provide a definition for the "inf" value. (This is needed by C++ < 17 so
// that the address off the static value can be taken.)
constexpr double Test::inf;
constexpr real_type Test::coarse_eps;
//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
