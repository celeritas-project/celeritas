//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/math/Complex.test.cc
//---------------------------------------------------------------------------//
#include "corecel/math/Complex.hh"

#include <complex>
#include <type_traits>

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
template<class T, class U>
::testing::AssertionResult IsComplexEq(char const* expected_expr,
                                       char const* actual_expr,
                                       T const& expected,
                                       U const& actual)
{
    if (expected.real() == actual.real() && expected.imag() == actual.imag())
    {
        return ::testing::AssertionSuccess();
    }

    return ::testing::AssertionFailure()
           << "Value of: " << actual_expr << "\n  Actual: (" << actual.real()
           << ", " << actual.imag() << ")\nExpected: " << expected_expr
           << "\nWhich is: (" << expected.real() << ", " << expected.imag()
           << ')';
}

#define EXPECT_COMPLEX_EQ(expected, actual) \
    EXPECT_PRED_FORMAT2(IsComplexEq, expected, actual)

//---------------------------------------------------------------------------//
template<class T>
class CmplxTest : public ::celeritas::test::Test
{
};

using CmplxTypes = ::testing::Types<celeritas::Complex<float>,
                                    celeritas::Complex<double>,
                                    std::complex<float>,
                                    std::complex<double>>;
TYPED_TEST_SUITE(CmplxTest, CmplxTypes, );

TYPED_TEST(CmplxTest, construction)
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

TYPED_TEST(CmplxTest, accessors)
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

TYPED_TEST(CmplxTest, arithmetic)
{
    using T = typename TypeParam::value_type;
    using std::abs;
    using std::conj;
    using std::sqrt;
    auto make_complex = [](double real, double imag) -> TypeParam {
        return {static_cast<T>(real), static_cast<T>(imag)};
    };

    auto z = make_complex(3, 4);
    auto other = make_complex(1, -2);

    EXPECT_EQ(T{5}, abs(z));
    EXPECT_EQ(T{3}, conj(z).real());
    EXPECT_EQ(T{-4}, conj(z).imag());
    EXPECT_SOFT_EQ(T{1}, sqrt(make_complex(0, 2)).real());
    EXPECT_SOFT_EQ(T{1}, sqrt(make_complex(0, 2)).imag());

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

    auto compound = z;
    compound += other;
    EXPECT_EQ(T{4}, compound.real());
    EXPECT_EQ(T{2}, compound.imag());
    compound -= other;
    EXPECT_EQ(T{3}, compound.real());
    EXPECT_EQ(T{4}, compound.imag());
    compound *= other;
    EXPECT_EQ(T{11}, compound.real());
    EXPECT_EQ(T{-2}, compound.imag());
    compound /= other;
    EXPECT_EQ(T{3}, compound.real());
    EXPECT_EQ(T{4}, compound.imag());

    compound = z;
    compound += T{2};
    EXPECT_EQ(T{5}, compound.real());
    EXPECT_EQ(T{4}, compound.imag());
    compound -= T{4};
    EXPECT_EQ(T{1}, compound.real());
    EXPECT_EQ(T{4}, compound.imag());
    compound *= T{2};
    EXPECT_EQ(T{2}, compound.real());
    EXPECT_EQ(T{8}, compound.imag());
    compound /= T{2};
    EXPECT_EQ(T{1}, compound.real());
    EXPECT_EQ(T{4}, compound.imag());

    EXPECT_COMPLEX_EQ(make_complex(5, 4), z + T{2});
    EXPECT_COMPLEX_EQ(make_complex(5, 4), T{2} + z);
    EXPECT_COMPLEX_EQ(make_complex(1, 4), z - T{2});
    EXPECT_COMPLEX_EQ(make_complex(-1, -4), T{2} - z);
    EXPECT_COMPLEX_EQ(make_complex(6, 8), z * T{2});
    EXPECT_COMPLEX_EQ(make_complex(6, 8), T{2} * z);
    EXPECT_COMPLEX_EQ(make_complex(1.5, 2), z / T{2});

    auto scaled = T{2} * z;
    EXPECT_EQ(T{6}, scaled.real());
    EXPECT_EQ(T{8}, scaled.imag());
    scaled *= T{-0.5};
    EXPECT_EQ(T{-3}, scaled.real());
    EXPECT_EQ(T{-4}, scaled.imag());

    EXPECT_EQ(25, norm(z));
    EXPECT_EQ(0, norm(make_complex(0, 0)));
}

template<template<class T> class CmplxT>
struct CmplxTemplate
{
    template<class T>
    using type = CmplxT<T>;
};

template<class T>
class ComplexConversionTest : public ::celeritas::test::Test
{
};

using CmplxTemplates = ::testing::Types<CmplxTemplate<celeritas::Complex>,
                                        CmplxTemplate<std::complex>>;
TYPED_TEST_SUITE(ComplexConversionTest, CmplxTemplates, );

TYPED_TEST(ComplexConversionTest, precision_conversion)
{
    using FloatComplex = typename TypeParam::template type<float>;
    using DoubleComplex = typename TypeParam::template type<double>;

    EXPECT_FALSE((std::is_convertible_v<DoubleComplex, FloatComplex>));
    EXPECT_TRUE((std::is_assignable_v<FloatComplex&, DoubleComplex>));

    DoubleComplex dbl{1.25, -2.5};
    FloatComplex flt{static_cast<FloatComplex>(dbl)};
    EXPECT_FLOAT_EQ(1.25f, flt.real());
    EXPECT_FLOAT_EQ(-2.5f, flt.imag());

    DoubleComplex converted{flt};
    EXPECT_DOUBLE_EQ(1.25, converted.real());
    EXPECT_DOUBLE_EQ(-2.5, converted.imag());

    dbl = flt;
    EXPECT_DOUBLE_EQ(1.25, dbl.real());
    EXPECT_DOUBLE_EQ(-2.5, dbl.imag());

    flt = dbl;
    EXPECT_FLOAT_EQ(1.25f, flt.real());
    EXPECT_FLOAT_EQ(-2.5f, flt.imag());
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
