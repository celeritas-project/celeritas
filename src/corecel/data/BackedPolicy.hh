//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/BackedPolicy.hh
//! \sa BackedPolicy.test.cc
//! \sa doc/implementation/data-model/opaque-id-records.rst
//---------------------------------------------------------------------------//
#pragma once

#include <utility>

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "corecel/Types.hh"

#include "Collection.hh"
#include "Ldg.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Own a record and the collection group that its ranges refer to.
 *
 * This is the \c Ownership::value policy for records with an \c ItemRange .
 * The group \c G must be a template on <code>Ownership, MemSpace</code> with a
 * public \c records collection and an <code>items(ItemRange<T>)</code>
 * member function. The group provided at construction must hold exactly one
 * record, which is item zero.
 *
 * \internal See \rstref{the backed policy documentation,api_records}.
 */
template<class R, template<Ownership, MemSpace> class G>
class OwningBackedPolicy
{
  public:
    //!@{
    //! \name Type aliases
    using grouped = G<Ownership::value, MemSpace::host>;
    //!@}

  public:
    //! Take ownership of a group with a single record
    explicit OwningBackedPolicy(grouped&& group) : group_{std::move(group)}
    {
        CELER_EXPECT(group_.records.size() == 1);
    }

    //! Access a record member by reference
    template<class M>
    M const& get(M R::* member) const
    {
        return this->record().*member;
    }

    //! Resolve a range member to a span of items in the group
    template<class T>
    auto items(ItemRange<T> R::* member) const
    {
        return group_.items(this->get(member));
    }

    //! Access the whole record
    R const& record() const { return group_.records[ItemId<R>{0}]; }

    //! Access the owned group
    grouped const& group() const { return group_; }

  private:
    grouped group_;
};

//---------------------------------------------------------------------------//
/*!
 * Reference a record and its collection group in params data.
 *
 * This is the \c Ownership::const_reference policy for records with an
 * \c ItemRange : a pointer to the group and the record's index. Members are
 * loaded on demand with \c ldg , and \c items resolves a range member against
 * the group. The group must outlive the policy.
 *
 * \internal See \rstref{the backed policy documentation,api_records}.
 */
template<class R, template<Ownership, MemSpace> class G, MemSpace M>
class ConstRefBackedPolicy
{
  public:
    //!@{
    //! \name Type aliases
    using grouped = G<Ownership::const_reference, M>;
    //!@}

  public:
    //! Reference a record in a group
    CELER_FUNCTION ConstRefBackedPolicy(grouped const& group, ItemId<R> id)
        : group_{&group}, id_{id}
    {
        CELER_EXPECT(id_ < group_->records.size());
    }

    //! Load a record member by value
    template<class T>
    CELER_FUNCTION T get(T R::* member) const
    {
        return ldg(*(group_->records.data().get() + id_.get()), member);
    }

    //! Resolve a range member to a span of items in the group
    template<class T>
    CELER_FUNCTION auto items(ItemRange<T> R::* member) const
    {
        return group_->items(this->get(member));
    }

  private:
    grouped const* group_;
    ItemId<R> id_;
};

//---------------------------------------------------------------------------//
/*!
 * Select a backed policy by ownership for records with item ranges.
 *
 * \c G is the collection group template. \c M is the memory space of the
 * referenced group (for \c Ownership::const_reference ).
 *
 * \internal See \rstref{the backed policy documentation,api_records}.
 */
template<Ownership W,
         class R,
         template<Ownership, MemSpace> class G,
         MemSpace M = MemSpace::native>
struct BackedPolicy;

template<class R, template<Ownership, MemSpace> class G, MemSpace M>
struct BackedPolicy<Ownership::value, R, G, M>
{
    using type = OwningBackedPolicy<R, G>;
};

template<class R, template<Ownership, MemSpace> class G, MemSpace M>
struct BackedPolicy<Ownership::const_reference, R, G, M>
{
    using type = ConstRefBackedPolicy<R, G, M>;
};

template<Ownership W,
         class R,
         template<Ownership, MemSpace> class G,
         MemSpace M = MemSpace::native>
using BackedPolicy_t = typename BackedPolicy<W, R, G, M>::type;

//---------------------------------------------------------------------------//
}  // namespace celeritas
