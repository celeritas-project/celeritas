//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/Translation.hh
//---------------------------------------------------------------------------//
#pragma once

#include <type_traits>

#include "corecel/Macros.hh"
#include "corecel/cont/Array.hh"
#include "corecel/data/RecordPolicy.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayOperators.hh"
#include "orange/OrangeTypes.hh"

#include "TransformData.hh"
#include "TransformFwd.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Apply a translation (no rotation).
 *
 * The input translation is specified by translating the daughter's coordinate
 * into the parent.
 *
 * The precision \c T and ownership \c W (see \c RecordPolicy and \ref
 * orange_transform_data ) selects the precision and whether the instance owns
 * a copy of the data or references a record in params data. Only owning
 * instances can be constructed from values, exported, compared, or inverted.
 * The \c TranslationVal alias is the owning type with the default real type.
 *
 * The return values for the rotate functions are by value to match the
 * transform interface and avoid exposing a reference to the input. \c Real3
 * is a small fixed-size value, and these force-inlined functions let the
 * compiler eliminate the copy when possible.
 */
template<class T, Ownership W>
class Translation
{
  public:
    //!@{
    //! \name Type aliases
    using real_type = T;
    using Real3 = Array<real_type, 3>;
    using RecordT = TranslationRecord<real_type>;
    //!@}

    //! Whether this instance owns its data
    static constexpr bool is_owning = W == Ownership::value;

    //! Transform type identifier
    static CELER_CONSTEXPR_FUNCTION TransformType transform_type()
    {
        return TransformType::translation;
    }

  public:
    //! Construct from a record (copy or reference, depending on policy)
    template<class R, class = std::enable_if_t<std::is_same_v<R, RecordT>>>
    explicit CELER_FUNCTION Translation(R const& record) : data_{record}
    {
    }

    //! Reference a sub-record of a composed record (reference policy only)
    template<class H,
             std::enable_if_t<std::is_same_v<H, ConstRefPolicy<RecordT>>, int> = 0>
    explicit CELER_FUNCTION Translation(H const& policy) : data_{policy}
    {
    }

    //! Construct with an identity translation (owning only)
    explicit CELER_FUNCTION Translation() : Translation{Real3{0, 0, 0}} {}

    //! Construct with the translation vector (owning only)
    explicit CELER_FUNCTION Translation(Real3 const& trans)
        : data_{RecordT{trans}}
    {
        static_assert(is_owning,
                      "only owning transforms can be built by value");
    }

    //// ACCESSORS ////

    //! Translation vector (reference if owning, loaded value otherwise)
    CELER_FORCEINLINE_FUNCTION decltype(auto) translation() const
    {
        return data_.get(&RecordT::translation);
    }

    //! Get the record for type-deleted storage (owning only)
    CELER_FUNCTION RecordT const& record() const
    {
        static_assert(is_owning, "only owning transforms can export records");
        return data_.record();
    }

    //// CALCULATION ////

    // Transform from daughter to parent
    inline CELER_FUNCTION Real3 transform_up(Real3 const& pos) const;

    // Transform from parent to daughter
    inline CELER_FUNCTION Real3 transform_down(Real3 const& parent_pos) const;

    // Rotate from daughter to parent (identity)
    inline CELER_FUNCTION Real3 rotate_up(Real3 const& d) const;

    // Rotate from parent to daughter (identity)
    inline CELER_FUNCTION Real3 rotate_down(Real3 const& d) const;

    //! Calculate the inverse during preprocessing
    Translation<real_type, Ownership::value> calc_inverse() const
    {
        return Translation<real_type, Ownership::value>{
            negate(this->translation())};
    }

    //!@{
    //! Host-only comparators
    friend bool operator==(Translation const& a, Translation const& b)
    {
        return a.translation() == b.translation();
    }
    friend bool operator!=(Translation const& a, Translation const& b)
    {
        return !(a == b);
    }
    //!@}

  private:
    RecordPolicy_t<W, RecordT> data_;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Transform from daughter to parent.
 */
template<class T, Ownership W>
CELER_FORCEINLINE_FUNCTION auto Translation<T, W>::transform_up(
    Real3 const& pos) const -> Real3
{
    return pos + this->translation();
}

//---------------------------------------------------------------------------//
/*!
 * Transform from parent to daughter.
 */
template<class T, Ownership W>
CELER_FORCEINLINE_FUNCTION auto Translation<T, W>::transform_down(
    Real3 const& parent_pos) const -> Real3
{
    return parent_pos - this->translation();
}

//---------------------------------------------------------------------------//
/*!
 * Rotate from daughter to parent (identity).
 */
template<class T, Ownership W>
CELER_FORCEINLINE_FUNCTION auto Translation<T, W>::rotate_up(
    Real3 const& d) const -> Real3
{
    return d;
}

//---------------------------------------------------------------------------//
/*!
 * Rotate from parent to daughter (identity).
 */
template<class T, Ownership W>
CELER_FORCEINLINE_FUNCTION auto Translation<T, W>::rotate_down(
    Real3 const& d) const -> Real3
{
    return d;
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
