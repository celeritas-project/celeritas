//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/math/Complex.test.cc
//---------------------------------------------------------------------------//
#include "corecel/math/Complex.hh"

#include <complex>

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
template<class T>
class ComplexTest : public ::celeritas::test::Test
{
};

using ComplexTypes = ::testing::Types<celeritas::Complex<float>,
                                      celeritas::Complex<double>,
                                      std::complex<float>,
                                      std::complex<double>>;
TYPED_TEST_SUITE(ComplexTest, ComplexTypes, );

TYPED_TEST(ComplexTest, construction)
{
    using T = typename TypeParam::value_type;
    static_assert(std::is_convertible_v<T, TypeParam>);
    static_assert(std::is_copy_constructible_v<TypeParam>);
    static_assert(std::is_copy_assignable_v<TypeParam>);
    static_assert(std::is_move_constructible_v<TypeParam>);
    static_assert(std::is_move_assignable_v<TypeParam>);
    static_assert(std::is_trivially_copyable_v<TypeParam>);

    TypeParam z = T{2.5};
    EXPECT_EQ(T{2.5}, z.real());
    EXPECT_EQ(0, z.imag());

    z = TypeParam{T{1.5}, T{-2}};
    EXPECT_EQ(T{1.5}, z.real());
    EXPECT_EQ(T{-2}, z.imag());

    z = T{-3};
    EXPECT_EQ(T{-3}, z.real());
    EXPECT_EQ(0, z.imag());
}

TYPED_TEST(ComplexTest, accessors)
{
    using T = typename TypeParam::value_type;
    TypeParam z{};
    EXPECT_EQ(0, z.real());
    EXPECT_EQ(0, z.imag());

    z.real(T{3});
    z.imag(T{-4});
    EXPECT_EQ(T{3}, z.real());
    EXPECT_EQ(T{-4}, z.imag());
}

TYPED_TEST(ComplexTest, arithmetic)
{
    using T = typename TypeParam::value_type;
    using std::abs;
    using std::conj;
    using std::sqrt;

    TypeParam z{T{3}, T{4}};
    TypeParam other{T{1}, T{-2}};

    EXPECT_EQ(T{5}, abs(z));
    EXPECT_EQ(T{3}, conj(z).real());
    EXPECT_EQ(T{-4}, conj(z).imag());
    EXPECT_SOFT_EQ(T{1}, sqrt(TypeParam{0, 2}).real());
    EXPECT_SOFT_EQ(T{1}, sqrt(TypeParam{0, 2}).imag());

    auto sum = z + other;
    EXPECT_EQ(T{4}, sum.real());
    EXPECT_EQ(T{2}, sum.imag());

    auto difference = z - other;
    EXPECT_EQ(T{2}, difference.real());
    EXPECT_EQ(T{6}, difference.imag());

    auto product = z * other;
    EXPECT_EQ(T{11}, product.real());
    EXPECT_EQ(T{-2}, product.imag());

    auto quotient = z / other;
    EXPECT_EQ(T{-1}, quotient.real());
    EXPECT_EQ(T{2}, quotient.imag());

    auto scaled = T{2} * z;
    EXPECT_EQ(T{6}, scaled.real());
    EXPECT_EQ(T{8}, scaled.imag());
    scaled *= T{-0.5};
    EXPECT_EQ(T{-3}, scaled.real());
    EXPECT_EQ(T{-4}, scaled.imag());
}

TEST(ComplexTest, precision_conversion)
{
    using celeritas::Complex;

    Complex<double> from_double{1.25, -2.5};
    Complex<float> from_float = from_double;
    EXPECT_FLOAT_EQ(1.25f, from_float.real());
    EXPECT_FLOAT_EQ(-2.5f, from_float.imag());

    from_double = from_float;
    EXPECT_DOUBLE_EQ(1.25, from_double.real());
    EXPECT_DOUBLE_EQ(-2.5, from_double.imag());
}

TEST(ComplexTest, norm)
{
    using celeritas::Complex;

    Complex<float> z{3, -4};
    EXPECT_FLOAT_EQ(5, norm(z));
    EXPECT_FLOAT_EQ(0, norm(Complex<float>{}));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
