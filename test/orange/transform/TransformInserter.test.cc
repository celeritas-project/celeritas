//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformInserter.test.cc
//! \sa orange/transform/TransformVisitor.hh
//---------------------------------------------------------------------------//
#include "orange/transform/TransformInserter.hh"

#include <vector>

#include "corecel/cont/Range.hh"
#include "corecel/data/Ref.hh"
#include "corecel/math/Turn.hh"
#include "orange/MatrixUtils.hh"
#include "orange/transform/TransformVisitor.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
class TransformInserterTest : public ::celeritas::test::Test
{
  protected:
    HostVal<TransformParamsData> data_;
};

TEST_F(TransformInserterTest, insert)
{
    TransformInserter insert{data_};

    auto id_null = insert(NoTransformation{});
    auto id_tr = insert(VariantTransform{TranslationVal{Real3{1, 2, 3}}});
    auto id_tf = insert(VariantTransform{TransformationVal{
        make_rotation(Axis::z, Turn{0.25}), Real3{4, 5, 6}}});
    // Null transform is reused
    auto id_null2 = insert(VariantTransform{NoTransformation{}});
    auto id_tr2 = insert(TranslationVal{Real3{7, 8, 9}});
    auto id_rot = insert(RotationVal{make_rotation(Axis::y, Turn{0.25})});

    EXPECT_EQ(0, id_null.get());
    EXPECT_EQ(1, id_tr.get());
    EXPECT_EQ(2, id_tf.get());
    EXPECT_EQ(id_null, id_null2);
    EXPECT_EQ(3, id_tr2.get());

    EXPECT_EQ(4, id_rot.get());

    ASSERT_EQ(5, data_.types.size());
    ASSERT_EQ(5, data_.indices.size());
    EXPECT_EQ(2, data_.translations.size());
    EXPECT_EQ(1, data_.rotations.size());
    EXPECT_EQ(1, data_.transformations.size());

    HostCRef<TransformParamsData> ref;
    ref = data_;
    EXPECT_EQ(TransformType::no_transformation, ref.types[id_null]);
    EXPECT_EQ(TransformType::translation, ref.types[id_tr]);
    EXPECT_EQ(TransformType::transformation, ref.types[id_tf]);
    EXPECT_EQ(TransformType::translation, ref.types[id_tr2]);
    EXPECT_EQ(TransformType::rotation, ref.types[id_rot]);
    size_type const idx = ref.indices[id_tr2];
    EXPECT_EQ(1u, idx);
}

TEST_F(TransformInserterTest, visit)
{
    std::vector<VariantTransform> inputs{
        NoTransformation{},
        TranslationVal{Real3{1, 2, 3}},
        TransformationVal{make_rotation(Axis::z, Turn{0.125}), Real3{4, 5, 6}},
        TransformationVal{make_rotation(Axis::x, Turn{0.25}), Real3{-1, 0, 1}}};

    TransformInserter insert{data_};
    std::vector<TransformId> ids;
    for (auto const& vt : inputs)
    {
        ids.push_back(insert(vt));
    }

    HostCRef<TransformParamsData> ref;
    ref = data_;
    TransformVisitor visit_transform{ref};

    Real3 const pos{0.5, -1.5, 2.25};
    Real3 const dir{0, 0.6, 0.8};
    for (auto i : range(inputs.size()))
    {
        SCOPED_TRACE(i);
        auto up = visit_transform(
            [&pos](auto&& t) { return t.transform_up(pos); }, ids[i]);
        auto down = visit_transform(
            [&pos](auto&& t) { return t.transform_down(pos); }, ids[i]);
        auto rot_up = visit_transform(
            [&dir](auto&& t) { return t.rotate_up(dir); }, ids[i]);
        auto rot_down = visit_transform(
            [&dir](auto&& t) { return t.rotate_down(dir); }, ids[i]);

        // Compare with the setup-time owning transform
        std::visit(
            [&](auto const& t) {
                EXPECT_EQ(t.transform_up(pos), up);
                EXPECT_EQ(t.transform_down(pos), down);
                EXPECT_EQ(t.rotate_up(dir), rot_up);
                EXPECT_EQ(t.rotate_down(dir), rot_down);
            },
            inputs[i]);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
