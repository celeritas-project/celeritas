//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/RecordPolicy.test.cc
//---------------------------------------------------------------------------//
#include "corecel/data/RecordPolicy.hh"

#include <type_traits>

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
    static constexpr Ownership W = OwnershipC::value;
    using OuterPolicy = RecordPolicy_t<W, Outer>;

    Outer record{{4, 5}, 6.0};
    OuterPolicy policy{record};
};

using OwnershipTypes = ::testing::Types<
    std::integral_constant<Ownership, Ownership::value>,
    std::integral_constant<Ownership, Ownership::const_reference>>;
TYPED_TEST_SUITE(RecordPolicyTest, OwnershipTypes, );

//---------------------------------------------------------------------------//
TYPED_TEST(RecordPolicyTest, outer)
{
    EXPECT_EQ(6.0, this->policy.get(&Outer::value));

    if constexpr (TestFixture::W == Ownership::const_reference)
    {
        // Only the reference policy can be constructed from a pointer
        ConstRefPolicy<Outer> from_ptr{&this->record};
        EXPECT_EQ(6.0, from_ptr.get(&Outer::value));
        EXPECT_EQ(5, from_ptr.sub(&Outer::inner).get(&Inner::b));
    }
}

//---------------------------------------------------------------------------//
TYPED_TEST(RecordPolicyTest, inner)
{
    // Sub-record shares the pointer
    auto inner = this->policy.sub(&Outer::inner);
    EXPECT_EQ(4, inner.get(&Inner::a));
    EXPECT_EQ(5, inner.get(&Inner::b));

    // Not a correctness issue, but a sub-record should be a single pointer
    EXPECT_EQ(sizeof(void*), sizeof(inner));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
