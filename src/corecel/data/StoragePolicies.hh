//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/StoragePolicies.hh
//---------------------------------------------------------------------------//
#pragma once

#include <type_traits>

#include "corecel/Macros.hh"
#include "corecel/Types.hh"

#include "Ldg.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Hold a copy of a record.
 *
 * This is the \c Ownership::value policy for classes that can either own
 * their data (e.g., at setup time, in a \c std::variant ) or reference a
 * record in params data (at runtime). The holder is constructed from a record
 * and implements <code>get(&Record::member)</code> to access a record member
 * by reference.
 */
template<class R>
class OwningHolder
{
  public:
    //! Copy the record
    explicit CELER_CONSTEXPR_FUNCTION OwningHolder(R const& r) : rec_{r} {}

    //! Access a record member by reference
    template<class M>
    CELER_CONSTEXPR_FUNCTION M const& get(M R::* member) const
    {
        return rec_.*member;
    }

    //! Access the whole record
    CELER_CONSTEXPR_FUNCTION R const& record() const { return rec_; }

  private:
    R rec_;
};

//---------------------------------------------------------------------------//
/*!
 * Reference a record in global memory.
 *
 * This is the \c Ownership::const_reference policy: the holder is a single
 * pointer, and each member access is a cached load via \c ldg . The
 * referenced record must outlive the holder, and must \em not have an
 * overload of \c ldg itself (so that \c Collection returns a reference rather
 * than a temporary).
 */
template<class R>
class ConstRefHolder
{
  public:
    //! Reference the record
    explicit CELER_CONSTEXPR_FUNCTION ConstRefHolder(R const& r) : ptr_{&r} {}

    //! Load a record member by value
    template<class M>
    CELER_CONSTEXPR_FUNCTION M get(M R::* member) const
    {
        return ldg(*ptr_, member);
    }

  private:
    R const* ptr_;
};

//---------------------------------------------------------------------------//
/*!
 * Select a record holder by ownership: value or const reference.
 */
template<Ownership W, class R>
struct RecordHolder;

template<class R>
struct RecordHolder<Ownership::value, R>
{
    using type = OwningHolder<R>;
};

template<class R>
struct RecordHolder<Ownership::const_reference, R>
{
    using type = ConstRefHolder<R>;
};

template<Ownership W, class R>
using RecordHolder_t = typename RecordHolder<W, R>::type;

//---------------------------------------------------------------------------//
}  // namespace celeritas
