//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/VariantTransform.test.cc
//---------------------------------------------------------------------------//
#include "orange/transform/VariantTransform.hh"

#include <type_traits>

#include "geocel/BoundingBox.hh"
#include "orange/transform/TransformHasher.hh"
#include "orange/transform/Transformation.hh"
#include "orange/transform/Translation.hh"
#include "orange/transform/detail/TransformTransformer.hh"
#include "orange/transform/detail/TransformTranslator.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//

class VariantTransformTest : public ::celeritas::test::Test
{
  protected:
    void SetUp() override {}
};

TEST_F(VariantTransformTest, translator)
{
    TranslationVal upper{Real3{0, 0, 1}};
    detail::TransformTranslator apply(upper);
    {
        TransformationVal lower{make_rotation(Axis::x, Turn{0.5}),
                                Real3{3, 0, 0}};
        auto combined = apply(lower);
        EXPECT_VEC_SOFT_EQ((Real3{3, 0, 1}), combined.translation());

        Real3 pos{0.5, 1.5, 2.5};
        EXPECT_VEC_SOFT_EQ(upper.transform_up(lower.transform_up(pos)),
                           combined.transform_up(pos));
    }
    {
        TranslationVal lower{Real3{3, 0, 0}};
        auto combined = apply(lower);
        EXPECT_VEC_SOFT_EQ((Real3{3, 0, 1}), combined.translation());

        Real3 pos{0.5, 1.5, 2.5};
        EXPECT_VEC_SOFT_EQ(upper.transform_up(lower.transform_up(pos)),
                           combined.transform_up(pos));
    }
}

TEST_F(VariantTransformTest, transformer)
{
    TransformationVal upper{make_rotation(Axis::z, Turn{0.25}), Real3{0, 0, 1}};
    detail::TransformTransformer apply(upper);
    {
        TransformationVal lower{make_rotation(Axis::x, Turn{0.5}),
                                Real3{3, 0, 0}};
        auto combined = apply(lower);
        EXPECT_VEC_SOFT_EQ((Real3{0, 3, 1}), combined.translation());

        Real3 pos{0.5, 1.5, 2.5};
        EXPECT_VEC_SOFT_EQ(upper.transform_up(lower.transform_up(pos)),
                           combined.transform_up(pos));
    }
    {
        TranslationVal lower{Real3{3, 0, 0}};
        auto combined = apply(lower);
        EXPECT_VEC_SOFT_EQ((Real3{0, 3, 1}), combined.translation());

        Real3 pos{0.5, 1.5, 2.5};
        EXPECT_VEC_SOFT_EQ(upper.transform_up(lower.transform_up(pos)),
                           combined.transform_up(pos));
    }
}

TEST_F(VariantTransformTest, variant_types)
{
    using std::holds_alternative;
    TranslationVal tl{Real3{0, 1, 0}};
    TransformationVal tf{make_rotation(Axis::z, Turn{0.25}), Real3{0, 0, 2}};
    NoTransformation nt;

    static_assert(std::is_same_v<Real3, decltype(nt.transform_down(Real3{}))>);
    static_assert(std::is_same_v<Real3, decltype(nt.transform_up(Real3{}))>);
    static_assert(std::is_same_v<Real3, decltype(nt.rotate_down(Real3{}))>);
    static_assert(std::is_same_v<Real3, decltype(nt.rotate_up(Real3{}))>);

    VariantTransform const identity;
    EXPECT_TRUE(holds_alternative<NoTransformation>(
        apply_transform(identity, identity)));
    EXPECT_TRUE(
        holds_alternative<TranslationVal>(apply_transform(identity, tl)));
    EXPECT_TRUE(
        holds_alternative<TransformationVal>(apply_transform(identity, tf)));

    EXPECT_TRUE(
        holds_alternative<TranslationVal>(apply_transform(tl, identity)));
    EXPECT_TRUE(holds_alternative<TranslationVal>(apply_transform(tl, tl)));
    EXPECT_TRUE(holds_alternative<TransformationVal>(apply_transform(tl, tf)));

    EXPECT_TRUE(
        holds_alternative<TransformationVal>(apply_transform(tf, identity)));
    EXPECT_TRUE(holds_alternative<TransformationVal>(apply_transform(tf, tl)));
    EXPECT_TRUE(holds_alternative<TransformationVal>(apply_transform(tf, tf)));

    auto result = apply_transform(tl, tf);
    if (auto* result_tf = std::get_if<TransformationVal>(&result))
    {
        EXPECT_EQ(result_tf->rotation(), tf.rotation());
        EXPECT_VEC_SOFT_EQ((Real3{0, 1, 2}), result_tf->translation());
    }
    else
    {
        FAIL() << "wrong type";
    }

    TransformationVal tf2{make_rotation(Axis::x, Turn{0.3}), Real3{1, 0, 2}};
    result = apply_transform(tf, tf2);
    if (auto* result_tf = std::get_if<TransformationVal>(&result))
    {
        Real3 pos{1, 2, 3};
        EXPECT_VEC_SOFT_EQ(tf.transform_up(tf2.transform_up(pos)),
                           result_tf->transform_up(pos));
    }
    else
    {
        FAIL() << "wrong type";
    }
}

TEST_F(VariantTransformTest, rotator)
{
    using std::holds_alternative;
    RotationVal rot{make_rotation(Axis::z, Turn{0.25})};
    TranslationVal tl{Real3{0, 1, 0}};
    TransformationVal tf{make_rotation(Axis::x, Turn{0.3}), Real3{1, 0, 2}};
    RotationVal rot2{make_rotation(Axis::y, Turn{0.125})};
    VariantTransform const identity;

    // Result types
    EXPECT_TRUE(holds_alternative<RotationVal>(apply_transform(identity, rot)));
    EXPECT_TRUE(holds_alternative<RotationVal>(apply_transform(rot, identity)));
    EXPECT_TRUE(holds_alternative<RotationVal>(apply_transform(rot, rot2)));
    EXPECT_TRUE(holds_alternative<TransformationVal>(apply_transform(rot, tl)));
    EXPECT_TRUE(holds_alternative<TransformationVal>(apply_transform(tl, rot)));
    EXPECT_TRUE(holds_alternative<TransformationVal>(apply_transform(rot, tf)));
    EXPECT_TRUE(holds_alternative<TransformationVal>(apply_transform(tf, rot)));

    // Composed results match sequential application
    Real3 const pos{1, 2, 3};
    auto check = [&](auto const& left, auto const& right) {
        auto result = apply_transform(left, right);
        std::visit(
            [&](auto const& t) {
                EXPECT_VEC_SOFT_EQ(left.transform_up(right.transform_up(pos)),
                                   t.transform_up(pos));
                EXPECT_VEC_SOFT_EQ(left.rotate_up(right.rotate_up(pos)),
                                   t.rotate_up(pos));
            },
            result);
    };
    check(rot, rot2);
    check(rot, tl);
    check(tl, rot);
    check(rot, tf);
    check(tf, rot);

    // Inverse
    auto inv = calc_inverse(VariantTransform{rot});
    ASSERT_TRUE(holds_alternative<RotationVal>(inv));
    EXPECT_VEC_SOFT_EQ(
        pos, std::get<RotationVal>(inv).transform_up(rot.transform_up(pos)));
}

TEST_F(VariantTransformTest, bbox)
{
    auto bb = apply_transform(
        VariantTransform{std::in_place_type<TranslationVal>, Real3{1, 2, 3}},
        BBox{{1, 2, 3}, {4, 5, 6}});
    EXPECT_VEC_SOFT_EQ(Real3({2, 4, 6}), bb.lower());
    EXPECT_VEC_SOFT_EQ(Real3({5, 7, 9}), bb.upper());

    bb = apply_transform(VariantTransform{std::in_place_type<TransformationVal>,
                                          make_rotation(Axis::z, Turn{0.25}),
                                          Real3{0, 0, 2}},
                         BBox{{1, 2, 3}, {4, 5, 6}});
    EXPECT_VEC_SOFT_EQ(Real3({-5, 1, 5}), bb.lower());
    EXPECT_VEC_SOFT_EQ(Real3({-2, 4, 8}), bb.upper());

    // IntersectionShapeTest.we_need_to_go_deeper
    bb = BBox{{-3, -3, -3}, {3, 3, 3}};  // a_sphere
    bb = apply_transform(TranslationVal{{1, 1, 0}}, bb);  // placed_meta
    bb = apply_transform(
        TransformationVal{make_rotation(Axis::x, Turn{0.25}), {0, 0, 10}},
        bb);  // final bbox
    EXPECT_VEC_SOFT_EQ(Real3({-2, -3, 8}), bb.lower());
    EXPECT_VEC_SOFT_EQ(Real3({4, 3, 14}), bb.upper());
}

TEST_F(VariantTransformTest, hash)
{
    using SignedAxes = SignedPermutation::SignedAxes;

    TransformHasher calc_hash;
    NoTransformation const nt{};
    SignedPermutation const sp{
        SignedAxes{{{'-', Axis::y}, {'-', Axis::z}, {'+', Axis::x}}}};
    TranslationVal const tl{Real3{0, 1, 0}};
    TransformationVal const tf{make_rotation(Axis::z, Turn{0.25}),
                               Real3{0, 0, 2}};

    EXPECT_EQ(calc_hash(nt), calc_hash(nt));
    EXPECT_EQ(calc_hash(sp), calc_hash(sp));
    EXPECT_EQ(calc_hash(tl), calc_hash(tl));
    EXPECT_EQ(calc_hash(tf), calc_hash(tf));

    // Compare against different values
    EXPECT_NE(calc_hash(nt), calc_hash(SignedPermutation{}));
    EXPECT_NE(calc_hash(sp), calc_hash(SignedPermutation{}));
    EXPECT_NE(calc_hash(tl), calc_hash(TranslationVal{Real3{0, 1.1, 0}}));
    EXPECT_NE(calc_hash(tf),
              calc_hash(TransformationVal{make_rotation(Axis::z, Turn{0.5}),
                                          Real3{1, 0, 2}}));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
