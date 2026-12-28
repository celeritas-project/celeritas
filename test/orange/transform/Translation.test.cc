//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/Translation.test.cc
//---------------------------------------------------------------------------//
#include "orange/transform/Translation.hh"

#include <sstream>
#include <type_traits>

#include "orange/transform/TransformIO.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
class TranslatorTest : public Test
{
};

TEST_F(TranslatorTest, output)
{
    TranslationVal tr{Real3{1, 2, 3}};
    std::ostringstream os;
    os << tr;
    EXPECT_EQ("{{1,2,3}}", os.str());
}

TEST_F(TranslatorTest, translation)
{
    TranslationVal tr(Real3{1, 2, 3});

    EXPECT_VEC_SOFT_EQ((Real3{.1, .2, .3}),
                       tr.transform_down(Real3{1.1, 2.2, 3.3}));
    EXPECT_VEC_SOFT_EQ((Real3{1.1, 2.2, 3.3}),
                       tr.transform_up(Real3{.1, .2, .3}));
}

TEST_F(TranslatorTest, rotation)
{
    TranslationVal tr(Real3{1, 2, 3});

    static_assert(std::is_same_v<Real3, decltype(tr.rotate_down(Real3{}))>);
    static_assert(std::is_same_v<Real3, decltype(tr.rotate_up(Real3{}))>);

    Real3 dir{0, 0, 1};
    EXPECT_VEC_SOFT_EQ(dir, tr.rotate_down(dir));
    EXPECT_VEC_SOFT_EQ(dir, tr.rotate_up(dir));
}

TEST_F(TranslatorTest, serialization)
{
    TranslationVal tr{Real3{3, 2, 1}};

    EXPECT_VEC_EQ((Real3{3, 2, 1}), tr.record().translation);

    TranslationVal tr2(tr.record());
    EXPECT_VEC_EQ((Real3{3, 2, 1}), tr2.translation());
    EXPECT_EQ(tr, tr2);
}

//! Test that a reference to a record gives the same results as owning
template<class T>
class TranslationRefTest : public ::celeritas::test::Test
{
};

using RealTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(TranslationRefTest, RealTypes, );

TYPED_TEST(TranslationRefTest, reference)
{
    using T = TypeParam;
    using Real3T = Array<T, 3>;
    TranslationRecord<T> const record{Real3T{1, 2, 3}};
    Translation<T, Ownership::value> const owned{record};
    Translation<T, Ownership::const_reference> const ref{record};

    static_assert(std::is_same_v<T, typename decltype(ref)::real_type>);
    static_assert(sizeof(Translation<T, Ownership::const_reference>)
                  == sizeof(void*));

    EXPECT_EQ(owned.translation(), ref.translation());
    Real3T const pos{T(1.5), T(-2), T(0.25)};
    EXPECT_EQ(Real3T({T(2.5), T(0), T(3.25)}), ref.transform_up(pos));
    EXPECT_EQ(owned.transform_up(pos), ref.transform_up(pos));
    EXPECT_EQ(owned.transform_down(pos), ref.transform_down(pos));
    EXPECT_EQ(pos, ref.rotate_up(pos));
    EXPECT_EQ(pos, ref.rotate_down(pos));

    auto const inv = ref.calc_inverse();
    EXPECT_EQ(Real3T({-1, -2, -3}), inv.translation());
}

TEST_F(TranslatorTest, inverse)
{
    TranslationVal tr(Real3{1, 0, 3});

    auto const inv = tr.calc_inverse();
    EXPECT_VEC_SOFT_EQ((Real3{-1, 0, -3}), inv.translation());
    EXPECT_FALSE(std::signbit(inv.translation()[1]));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
