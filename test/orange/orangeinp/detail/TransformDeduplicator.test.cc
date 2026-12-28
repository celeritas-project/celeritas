//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/orangeinp/detail/TransformDeduplicator.test.cc
//---------------------------------------------------------------------------//
#include "orange/orangeinp/detail/TransformDeduplicator.hh"

#include "orange/MatrixUtils.hh"
#include "orange/transform/VariantTransform.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace orangeinp
{
namespace detail
{
//---------------------------------------------------------------------------//

class TransformDeduplicatorTest : public ::celeritas::test::Test
{
  protected:
    void SetUp() override {}
};

TEST_F(TransformDeduplicatorTest, all)
{
    std::vector<VariantTransform> transforms;
    TransformDeduplicator insert(&transforms);

    EXPECT_EQ(TransformId{0},
              insert(VariantTransform{std::in_place_type<NoTransformation>}));
    EXPECT_EQ(TransformId{0},
              insert(VariantTransform{std::in_place_type<NoTransformation>}));
    EXPECT_EQ(TransformId{1},
              insert(VariantTransform{std::in_place_type<TranslationVal>,
                                      Real3{1, 2, 3}}));
    EXPECT_EQ(TransformId{2},
              insert(VariantTransform{std::in_place_type<TransformationVal>,
                                      make_rotation(Axis::z, Turn{0}),
                                      Real3{1, 2, 3}}));
    EXPECT_EQ(TransformId{1},
              insert(VariantTransform{std::in_place_type<TranslationVal>,
                                      Real3{1, 2, 3}}));
    EXPECT_EQ(TransformId{0},
              insert(VariantTransform{std::in_place_type<NoTransformation>}));

    EXPECT_EQ(3, transforms.size());
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace orangeinp
}  // namespace celeritas
