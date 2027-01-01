//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file RefComparer.hh
//! \sa TestMacros.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include "testdetail/TestMacrosImpl.hh"

namespace celeritas
{
namespace test
{

//---------------------------------------------------------------------------//
/*!
 * Compare selected fields of two reference-result objects and
 * accumulate whether all comparisons succeed.
 *
 * The comparer stores references to the assertion helper and the expected
 * and actual objects. Each comparison method takes a pointer to a member of
 * the result type; the attribute name is used to identify failures in the
 * assertion output. Exact comparison checks scalars directly and containers
 * element by element. Soft comparison uses the default soft comparator or a
 * caller-supplied tolerance. The result of each comparison is also added to
 * the aggregate status, which can be queried with the explicit bool
 * conversion.
 *
 * \par Example
 *
 * Typically \c CELER_INVOKE_ATTR is used to reduce duplication.
 * \code
    AssertionHelper helper{"expected", "actual"};
    RefComparer<MyResult> compare{helper, expected, actual};
    compare.is_eq("track_id", &MyResult::track_id);
    CELER_INVOKE_TYPE_ATTR(compare.is_eq, MyResult, track_id);
    CELER_INVOKE_TYPE_ATTR(compare.is_soft_eq, MyResult, position);
    CELER_INVOKE_TYPE_ATTR_TOL(compare.is_soft_eq, MyResult, energy, 1e-5);
 * \endcode
 */
template<class T>
class RefComparer
{
  public:
    //! Create a comparer for two results and an assertion helper
    RefComparer(AssertionHelper& helper, T const& expected, T const& actual)
        : helper_{helper}, expected_{expected}, actual_{actual}
    {
    }

    //! Compare a member using the default soft comparator
    template<class M>
    bool is_soft_eq(char const* attr, M T::* member)
    {
        namespace ct = ::celeritas::test;
        return this->record_result(
            ct::is_soft_eq(helper_, attr, expected_.*member, actual_.*member));
    }

    //! Compare a member using an explicit soft-comparison tolerance
    template<class M, class Tol>
    bool is_soft_eq(char const* attr, M T::* member, Tol&& tol)
    {
        namespace ct = ::celeritas::test;
        return this->record_result(ct::is_soft_eq(helper_,
                                                  attr,
                                                  expected_.*member,
                                                  actual_.*member,
                                                  std::forward<Tol>(tol)));
    }

    //! Compare a member using exact equality
    template<class M>
    bool is_eq(char const* attr, M T::* member)
    {
        namespace ct = ::celeritas::test;
        return this->record_result(
            ct::is_eq(helper_, attr, expected_.*member, actual_.*member));
    }

    //! Add a custom comparison result to the aggregate status
    bool record_result(bool success)
    {
        no_failures_ = success && no_failures_;
        return success;
    }

    //! Whether all comparisons made by this comparer succeeded
    explicit operator bool() const { return no_failures_; }

  private:
    AssertionHelper& helper_;
    T const& expected_;
    T const& actual_;
    bool no_failures_{true};
};

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
