//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/RecordPolicy.test.cc
//---------------------------------------------------------------------------//
#include "corecel/data/RecordPolicy.hh"

#include <type_traits>

#include "corecel/Types.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
namespace
{
struct Inner
{
    int a{0};
    int b{0};
};

//! Composed record
struct Outer
{
    Inner inner;
    double value{0};
};
}  // namespace

//---------------------------------------------------------------------------//
//! Test fixture templated on ownership
template<class OwnershipC>
class RecordPolicyTest : public ::celeritas::test::Test
{
  protected:
    Outer outer_record{{4, 5}, 6.0};
};

using OwnershipTypes = ::testing::Types<
    std::integral_constant<Ownership, Ownership::value>,
    std::integral_constant<Ownership, Ownership::const_reference>>;
TYPED_TEST_SUITE(RecordPolicyTest, OwnershipTypes, );

//---------------------------------------------------------------------------//
TYPED_TEST(RecordPolicyTest, basic)
{
    constexpr Ownership W = TypeParam::value;
    using PolicyT = RecordPolicy_t<W, Inner>;
    PolicyT inner{this->outer_record.inner};

    EXPECT_EQ(4, inner.get(&Inner::a));
    EXPECT_EQ(5, inner.get(&Inner::b));

    // Not a correctness issue, but a sub-record should be a single pointer
    EXPECT_EQ(sizeof(void*), sizeof(inner));

    // Only value ownership should allow construction from temporary
    EXPECT_EQ(W == Ownership::value, (std::is_constructible_v<PolicyT, Inner>));
}

//---------------------------------------------------------------------------//
TYPED_TEST(RecordPolicyTest, nested)
{
    constexpr Ownership W = TypeParam::value;
    using PolicyT = RecordPolicy_t<W, Outer>;
    PolicyT policy{this->outer_record};

    EXPECT_EQ(6.0, policy.get(&Outer::value));

    auto&& inner = policy.sub(&Outer::inner);
    EXPECT_EQ(5, inner.get(&Inner::b));
    // Sub policy should always be reference
    EXPECT_TRUE(
        (std::is_same_v<RecordPolicy_t<Ownership::const_reference, Inner>,
                        std::remove_reference_t<decltype(inner)>>));

    if constexpr (W == Ownership::const_reference)
    {
        // A sub-reference can only be created from a const-ref policy: if this
        // were `value`, we'd be keeping a pointer to a freed temporary.
        auto inner_temp = PolicyT{this->outer_record}.sub(&Outer::inner);
        EXPECT_TRUE(
            (std::is_same_v<RecordPolicy_t<Ownership::const_reference, Inner>,
                            std::remove_reference_t<decltype(inner_temp)>>));
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
