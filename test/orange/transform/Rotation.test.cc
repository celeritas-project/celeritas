//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/Rotation.test.cc
//---------------------------------------------------------------------------//
#include "orange/transform/Rotation.hh"

#include <sstream>
#include <type_traits>

#include "orange/MatrixUtils.hh"
#include "orange/transform/TransformIO.hh"
#include "orange/transform/Transformation.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
class RotationTest : public Test
{
};

TEST_F(RotationTest, identity)
{
    RotationVal rot;
    EXPECT_EQ(make_identity(), rot.rotation());
    Real3 const pos{1, 2, 3};
    EXPECT_VEC_SOFT_EQ(pos, rot.transform_up(pos));
    EXPECT_VEC_SOFT_EQ(pos, rot.transform_down(pos));
}

TEST_F(RotationTest, output)
{
    std::ostringstream os;
    os << RotationVal{make_identity()};
    EXPECT_EQ("{{{1,0,0},{0,1,0},{0,0,1}}}", os.str());
}

TEST_F(RotationTest, apply)
{
    // Rotate a quarter turn about z: x -> y
    RotationVal rot{make_rotation(Axis::z, Turn{0.25})};

    EXPECT_VEC_SOFT_EQ((Real3{0, 1, 0}), rot.rotate_up({1, 0, 0}));
    EXPECT_VEC_SOFT_EQ((Real3{0, -1, 0}), rot.rotate_down({1, 0, 0}));
    EXPECT_VEC_SOFT_EQ((Real3{-2, 1, 3}), rot.transform_up({1, 2, 3}));
    EXPECT_VEC_SOFT_EQ((Real3{1, 2, 3}), rot.transform_down({-2, 1, 3}));

    auto props = rot.calc_properties();
    EXPECT_FALSE(props.reflects);
    EXPECT_FALSE(props.scales);
}

TEST_F(RotationTest, reflection)
{
    RotationVal rot{
        SquareMatrixReal3{Real3{-1, 0, 0}, Real3{0, 1, 0}, Real3{0, 0, 1}}};
    EXPECT_TRUE(rot.calc_properties().reflects);
    EXPECT_VEC_SOFT_EQ((Real3{-1, 2, 3}), rot.transform_up({1, 2, 3}));
}

TEST_F(RotationTest, inverse)
{
    RotationVal rot{make_rotation(Axis::x, Turn{0.125})};
    auto inv = rot.calc_inverse();
    Real3 const pos{0.5, -1.5, 2.25};
    EXPECT_VEC_SOFT_EQ(pos, inv.transform_up(rot.transform_up(pos)));
    EXPECT_VEC_SOFT_EQ(rot.transform_down(pos), inv.transform_up(pos));
}

TEST_F(RotationTest, serialization)
{
    RotationVal rot{make_rotation(Axis::y, Turn{0.25})};
    RotationVal rot2{rot.record()};
    EXPECT_EQ(rot, rot2);
}

TEST_F(RotationTest, promote)
{
    RotationVal rot{make_rotation(Axis::z, Turn{0.25})};
    TransformationVal promoted{rot};
    EXPECT_EQ(rot.rotation(), promoted.rotation());
    EXPECT_VEC_EQ((Real3{0, 0, 0}), promoted.translation());
    Real3 const pos{1, 2, 3};
    EXPECT_VEC_SOFT_EQ(rot.transform_up(pos), promoted.transform_up(pos));
}

//! Test that a reference to a record gives the same results as owning
template<class T>
class RotationRefTest : public ::celeritas::test::Test
{
};

using RealTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(RotationRefTest, RealTypes, );

TYPED_TEST(RotationRefTest, reference)
{
    using T = TypeParam;
    using Real3T = Array<T, 3>;
    // Rotate by 90 degrees about z
    RotationRecord<T> record;
    record.rotation = {Real3T{0, -1, 0}, Real3T{1, 0, 0}, Real3T{0, 0, 1}};

    Rotation<T, Ownership::value> const owned{record};
    Rotation<T, Ownership::const_reference> const ref{record};
    static_assert(sizeof(Rotation<T, Ownership::const_reference>)
                  == sizeof(void*));

    EXPECT_EQ(owned.rotation(), ref.rotation());
    Real3T const pos{1, 0, 0};
    EXPECT_EQ(Real3T({0, 1, 0}), ref.transform_up(pos));
    EXPECT_EQ(Real3T({0, -1, 0}), ref.transform_down(pos));
    EXPECT_EQ(Real3T({0, 1, 0}), ref.rotate_up(pos));
    EXPECT_EQ(Real3T({0, -1, 0}), ref.rotate_down(pos));
    EXPECT_EQ(owned.transform_up(pos), ref.transform_up(pos));

    auto const inv = owned.calc_inverse();
    EXPECT_EQ(pos, inv.transform_up(ref.transform_up(pos)));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
