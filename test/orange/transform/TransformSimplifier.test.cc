//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformSimplifier.test.cc
//---------------------------------------------------------------------------//
#include "orange/transform/TransformSimplifier.hh"

#include <cmath>
#include <vector>

#include "corecel/math/ArrayUtils.hh"
#include "orange/MatrixUtils.hh"
#include "orange/transform/TransformIO.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
struct DataGetter
{
    template<class T>
    std::vector<real_type> operator()(T const& tf) const
    {
        return flatten_transform(VariantTransform{tf});
    }
};

// Compare a known transformation against an unknown
template<class T, class U>
::testing::AssertionResult IsTransformEq(char const* expected_expr,
                                         char const* actual_expr,
                                         T const& expected,
                                         U const& actual)
{
    DataGetter const get_data;
    return ::celeritas::testdetail::IsVecSoftEquiv(expected_expr,
                                                   actual_expr,
                                                   get_data(expected),
                                                   flatten_transform(actual));
}

#define EXPECT_TR_SOFT_EQ(expected, actual) \
    EXPECT_PRED_FORMAT2(IsTransformEq, expected, actual)

//---------------------------------------------------------------------------//
class TransformSimplifierTest : public ::celeritas::test::Test
{
  protected:
    using Tol = Tolerance<>;

    Tol tol_ = Tol::from_relative(1e-4);
};

TEST_F(TransformSimplifierTest, notransform)
{
    TransformSimplifier simplify{tol_};
    EXPECT_TR_SOFT_EQ(NoTransformation{}, simplify(NoTransformation{}));
}

TEST_F(TransformSimplifierTest, translate)
{
    TransformSimplifier simplify{tol_};

    EXPECT_TR_SOFT_EQ(NoTransformation{}, simplify(TranslationVal{{0, 0, 0}}));
    EXPECT_TR_SOFT_EQ(NoTransformation{},
                      simplify(TranslationVal{{1e-5, 0, 0}}));

    TranslationVal micro{{1e-4, 0, 1e-4}};
    EXPECT_TR_SOFT_EQ(micro, simplify(micro));

    TranslationVal macro{{0, 0, 1}};
    EXPECT_TR_SOFT_EQ(macro, simplify(macro));
}

TEST_F(TransformSimplifierTest, rotate)
{
    TransformSimplifier simplify{tol_};

    EXPECT_TR_SOFT_EQ(NoTransformation{}, simplify(RotationVal{}));
    EXPECT_TR_SOFT_EQ(
        NoTransformation{},
        simplify(RotationVal{make_rotation(Axis::x, Turn{1e-8})}));

    RotationVal const big{make_rotation(Axis::z, Turn{0.25})};
    EXPECT_TR_SOFT_EQ(big, simplify(big));
}

TEST_F(TransformSimplifierTest, transform)
{
    real_type const eps_theta = 2 * std::asin(tol_.abs / 2);
    auto micro_r = make_rotation(Axis::x, Turn{1e-8});
    auto tiny_r = make_rotation(make_unit_vector(Real3{3, -4, 5}),
                                native_value_to<Turn>(eps_theta / 2));

    // NOTE: cos(eps_theta * 2) is 1.0f in single-precision, leading to a
    // rotation matrix with 1s along the diagonal (despite having ~1e-4 along
    // the off diagonal), thus having no apparent rotation; so for single
    // precision we increase the tolerance
    auto large_r = make_rotation(
        make_unit_vector(Real3{3, -4, 5}),
        native_value_to<Turn>(
            eps_theta
            * (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_DOUBLE ? 2 : 8)));

    TransformSimplifier simplify{tol_};

    {
        SCOPED_TRACE("simplify nothing");
        TransformationVal const orig(large_r, Real3{0, 1e-2, 0});
        auto actual = simplify(orig);
        EXPECT_TR_SOFT_EQ(orig, actual);
    }
    {
        // NOTE: we don't have a separate 'rotation' class
        SCOPED_TRACE("simplify to rotation");
        auto actual = simplify(TransformationVal(large_r, Real3{0, 0, 0}));
        EXPECT_TR_SOFT_EQ(RotationVal(large_r), actual);
        EXPECT_TRUE(std::holds_alternative<RotationVal>(actual));
        // Negligible translation is dropped
        actual = simplify(TransformationVal(large_r, Real3{0, 1e-5, 0}));
        EXPECT_TRUE(std::holds_alternative<RotationVal>(actual));
    }
    {
        SCOPED_TRACE("simplify to translation (micro)");
        auto actual = simplify(TransformationVal(micro_r, Real3{0, 1, 0}));
        EXPECT_TR_SOFT_EQ(TranslationVal(Real3{0, 1, 0}), actual);
    }
    {
        SCOPED_TRACE("simplify to translation (tiny)");
        auto actual = simplify(TransformationVal(tiny_r, Real3{1, 0, 1}));
        EXPECT_TR_SOFT_EQ(TranslationVal(Real3{1, 0, 1}), actual);
    }
    {
        SCOPED_TRACE("simplify to notrans");
        auto actual = simplify(TransformationVal(tiny_r, Real3{0, 1e-5, 0}));
        EXPECT_TR_SOFT_EQ(NoTransformation{}, actual);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
