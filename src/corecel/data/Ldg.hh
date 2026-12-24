//------------------------------ -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/Ldg.hh
//! \sa doc/implementation/data-model/ldg.rst
//---------------------------------------------------------------------------//
#pragma once

#include <type_traits>

#include "corecel/Macros.hh"
#if CELER_DEVICE_COMPILE
// Make sure __ldg is available for HIP
#    include "corecel/DeviceRuntimeApi.hh"
#endif

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Wrap the low-level CUDA/HIP "load read-only global memory" function.
 *
 * On CUDA the load is cached in L1/texture memory, improving performance when
 * data is repeatedly read by many threads in a kernel.
 *
 * \warning The target must be \c global memory (or else the kernel may crash)
 * and \c read-only (or else the result may be wrong) for the lifetime of the
 * kernel.
 * This is generally true for Params data but not State data.
 *
 * \internal See \rstref{the cached loading documentation,api_ldg}.
 */
template<class T>
CELER_CONSTEXPR_FUNCTION std::enable_if_t<std::is_arithmetic_v<T>, T> ldg(
    T const* ptr) noexcept
{
#if CELER_DEVICE_COMPILE
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

//---------------------------------------------------------------------------//
//! \cond (CELERITAS_DOC_DEV)
/*!
 * Get a pointer to the underlying integer for an enum type.
 */
template<class T>
CELER_CONSTEXPR_FUNCTION std::enable_if_t<std::is_enum_v<T>, T> ldg(
    T const* ptr) noexcept
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    auto const* data = reinterpret_cast<std::underlying_type_t<T> const*>(ptr);
    return static_cast<T>(ldg(data));
}

//---------------------------------------------------------------------------//
/*!
 * Load a struct member via \c ldg using a pointer-to-member.
 *
 * Convenience overload for when the member is known at the call site.
 * \code
 * BvhNodeId parent = ldg(node, &BvhLeafNode::parent);
 * \endcode
 */
template<class Class, class T>
CELER_CONSTEXPR_FUNCTION T ldg(Class const& obj, T Class::* mp) noexcept
{
    using ::celeritas::ldg;
    return ldg(&(obj.*mp));
}

//! \endcond
//---------------------------------------------------------------------------//
/*!
 * Storable projector that loads a struct member via \c ldg .
 *
 * Stores a pointer-to-member and, when called with an object, returns the
 * member value loaded via \c __ldg . Use this when the load must be captured
 * as a callable; for immediate use prefer the two-argument \c ldg overload.
 *
 * \code
 * auto load_parent = LdgMember{&BvhLeafNode::parent};
 * BvhNodeId parent = load_parent(node);
 * \endcode
 */
template<class Class, class T>
struct LdgMember
{
    //// TYPES ////

    using MemberPtr = T Class::*;

    //// DATA ////

    MemberPtr mp;

    //// FUNCTIONS ////

    CELER_CONSTEXPR_FUNCTION T operator()(Class const& obj) const
    {
        using ::celeritas::ldg;
        return ldg(&(obj.*mp));
    }
};

//! Deduction guide: \c LdgMember{&Foo::bar} deduces \c LdgMember<Foo,Bar>
template<class Class, class T>
LdgMember(T Class::*) -> LdgMember<Class, T>;

//---------------------------------------------------------------------------//
}  // namespace celeritas
