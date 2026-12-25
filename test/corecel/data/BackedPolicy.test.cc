//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/BackedPolicy.test.cc
//---------------------------------------------------------------------------//
#include "corecel/data/BackedPolicy.hh"

#include <vector>

#include "corecel/data/Collection.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/data/RecordPolicy.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
namespace
{
//---------------------------------------------------------------------------//
// EXAMPLE: flat record (uniform grid) with RecordPolicy_t
//---------------------------------------------------------------------------//

//! Uniform grid: no ranges, so a flat record is enough
struct UniformGridRecord
{
    double front{0};
    double delta{1};
    size_type size{0};
};

//! Minimal grid algorithm class using the same code for either ownership
template<Ownership W>
class UniformGrid
{
  public:
    using PolicyT = RecordPolicy_t<W, UniformGridRecord>;

    explicit UniformGrid(PolicyT policy) : policy_{policy} {}

    size_type size() const { return policy_.get(&UniformGridRecord::size); }
    double operator[](size_type i) const
    {
        return policy_.get(&UniformGridRecord::front)
               + i * policy_.get(&UniformGridRecord::delta);
    }

  private:
    PolicyT policy_;
};

//---------------------------------------------------------------------------//
// EXAMPLE: record with ranges (nonuniform grid) with BackedPolicy_t
//---------------------------------------------------------------------------//

//! Nonuniform grid: the range only makes sense with a collection
struct NonuniformGridRecord
{
    ItemRange<double> x;
};

//! Collection group: records plus the data that the ranges refer to
template<Ownership W, MemSpace M>
struct NonuniformGridGroup
{
    template<class T>
    using Items = Collection<T, W, M>;

    Items<double> reals;
    Items<NonuniformGridRecord> records;

    //! Resolve a range
    CELER_FUNCTION auto items(ItemRange<double> const& r) const
    {
        return reals[r];
    }

    //! Assign from another ownership/memory space
    template<Ownership W2, MemSpace M2>
    NonuniformGridGroup& operator=(NonuniformGridGroup<W2, M2> const& other)
    {
        reals = other.reals;
        records = other.records;
        return *this;
    }
};

template<Ownership W>
class NonuniformGrid
{
  public:
    using PolicyT = BackedPolicy_t<W,
                                   NonuniformGridRecord,
                                   NonuniformGridGroup,
                                   MemSpace::host>;

    explicit NonuniformGrid(PolicyT policy) : policy_{std::move(policy)} {}

    size_type size() const
    {
        return policy_.get(&NonuniformGridRecord::x).size();
    }
    double operator[](size_type i) const
    {
        return policy_.items(&NonuniformGridRecord::x)[i];
    }

  private:
    PolicyT policy_;
};

//---------------------------------------------------------------------------//
// Fill a group with grids: the same inserter is used for setup and params
class NonuniformGridInserter
{
  public:
    using Group = NonuniformGridGroup<Ownership::value, MemSpace::host>;

    explicit NonuniformGridInserter(Group* group)
        : reals_{&group->reals}, records_{&group->records}
    {
    }

    ItemId<NonuniformGridRecord> operator()(std::vector<double> const& x)
    {
        NonuniformGridRecord rec;
        rec.x = reals_.insert_back(x.begin(), x.end());
        return records_.push_back(rec);
    }

  private:
    CollectionBuilder<double, MemSpace::host> reals_;
    CollectionBuilder<NonuniformGridRecord, MemSpace::host> records_;
};

}  // namespace

//---------------------------------------------------------------------------//
TEST(UniformGridExampleTest, both)
{
    UniformGridRecord rec{1.0, 0.5, 4};

    UniformGrid<Ownership::value> local{OwningPolicy<UniformGridRecord>{rec}};
    UniformGrid<Ownership::const_reference> runtime{
        ConstRefPolicy<UniformGridRecord>{rec}};

    EXPECT_EQ(4, local.size());
    EXPECT_EQ(4, runtime.size());
    for (size_type i = 0; i < rec.size; ++i)
    {
        EXPECT_EQ(1.0 + 0.5 * i, local[i]);
        EXPECT_EQ(local[i], runtime[i]);
    }
}

TEST(NonuniformGridExampleTest, local)
{
    // Setup: a group with exactly one record, moved into the policy
    NonuniformGridInserter::Group group;
    NonuniformGridInserter insert{&group};
    insert({1.0, 2.0, 4.0});

    NonuniformGrid<Ownership::value> grid{
        OwningBackedPolicy<NonuniformGridRecord, NonuniformGridGroup>{
            std::move(group)}};
    ASSERT_EQ(3, grid.size());
    EXPECT_EQ(1.0, grid[0]);
    EXPECT_EQ(4.0, grid[2]);
}

TEST(NonuniformGridExampleTest, params)
{
    // Params: many grids in one group, referenced by ID
    NonuniformGridInserter::Group host;
    NonuniformGridInserter insert{&host};
    insert({0.0, 1.0});
    auto second = insert({2.0, 3.0, 5.0, 8.0});

    NonuniformGridGroup<Ownership::const_reference, MemSpace::host> ref;
    ref = host;

    NonuniformGrid<Ownership::const_reference> grid{
        ConstRefBackedPolicy<NonuniformGridRecord,
                             NonuniformGridGroup,
                             MemSpace::host>{ref, second}};
    ASSERT_EQ(4, grid.size());
    EXPECT_EQ(2.0, grid[0]);
    EXPECT_EQ(8.0, grid[3]);

    // Not a correctness issue, but the runtime object should stay small
    EXPECT_GE(2 * sizeof(void*), sizeof(grid));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
