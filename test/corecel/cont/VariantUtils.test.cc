//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/cont/VariantUtils.test.cc
//---------------------------------------------------------------------------//
#include "corecel/cont/VariantUtils.hh"

#include <sstream>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "celeritas_test.hh"
// #include "VariantUtils.test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//

TEST(VariantUtilsTest, overload)
{
    auto format
        = Overload{[](int value) { return value + 1; },
                   [](std::string const& value) { return value + "!"; }};
    EXPECT_TRUE((std::is_same_v<decltype(format(3)), int>));
    EXPECT_TRUE(
        (std::is_same_v<decltype(format(std::string{"hello"})), std::string>));
    EXPECT_EQ(4, format(3));
    EXPECT_EQ("hello!", format(std::string{"hello"}));
}

TEST(VariantUtilsTest, return_as)
{
    auto apply = Overload{
        [](int value) { return value + 1; },
        [](std::string const& value) { return std::stod(value) + 1.5; }};
    auto convert = return_as<double>(apply);
    EXPECT_TRUE((std::is_same_v<decltype(convert(3)), double>));
    EXPECT_TRUE(
        (std::is_same_v<decltype(convert(std::string{"hello"})), double>));
    EXPECT_DOUBLE_EQ(2.0, convert(1));
    EXPECT_DOUBLE_EQ(3.0, convert("1.5"));
}
//---------------------------------------------------------------------------//
enum class TestEnum
{
    integer,
    string,
    size_
};

template<TestEnum>
struct TestEnumTraits;

template<>
struct TestEnumTraits<TestEnum::integer>
{
    using type = int;
};

template<>
struct TestEnumTraits<TestEnum::string>
{
    using type = std::string;
};

TEST(VariantUtilsTest, enum_variant)
{
    using VarT = EnumVariant<TestEnum, TestEnumTraits>;
    using ExpectedT = std::variant<int, std::string>;
    EXPECT_TRUE((std::is_same_v<VarT, ExpectedT>));

    VarT value = std::string{"hello"};
    auto result
        = std::visit(Overload{[](int v) { return std::to_string(v); },
                              [](std::string const& v) { return v + "!"; }},
                     value);
    EXPECT_TRUE((std::is_same_v<decltype(result), std::string>));
    EXPECT_EQ("hello!", result);
}

//---------------------------------------------------------------------------//
template<class T>
std::string generic_to_string(T&& val)
{
    std::ostringstream os;
    os << val;
    return os.str();
}

TEST(ContainerVisitorTest, all)
{
    using VarT = std::variant<int, std::string>;
    using VecT = std::vector<VarT>;

    std::vector<std::string> result;
    auto append_to_result
        = [&result](auto&& v) { result.push_back(generic_to_string(v)); };

    ContainerVisitor visit{VecT{1, "three", 0, "two"}};
    EXPECT_TRUE((std::is_same_v<decltype(visit), ContainerVisitor<VecT>>));
    visit(append_to_result, 2);
    visit(append_to_result, 0);
    visit(append_to_result, 3);
    visit(append_to_result, 1);

    static char const* const expected_result[] = {"0", "1", "two", "three"};
    EXPECT_VEC_EQ(expected_result, result);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
