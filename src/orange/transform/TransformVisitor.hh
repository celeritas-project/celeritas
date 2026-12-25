//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformVisitor.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Macros.hh"
#include "corecel/data/Collection.hh"
#include "corecel/math/Algorithms.hh"

#include "NoTransformation.hh"
#include "Rotation.hh"
#include "TransformData.hh"
#include "TransformTypeTraits.hh"
#include "Transformation.hh"
#include "Translation.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Apply a functor to a type-deleted transform.
 *
 * An instance of this class is like \c std::visit but accepting a \c
 * TransformId rather than a \c std::variant . The functor is called with a
 * transform that \em references the record in params data (using
 * \c Ownership::const_reference ), so no data is copied until the functor
 accesses it. See
 * \ref orange_transform_data .
 *
 * Example: \code
 TransformVisitor visit_transform{params_.transforms};
 auto new_pos = visit_transform(
    [&pos](auto&& t) { return t.transform_up(pos); },
    daughter.trans_id);
 \endcode
 */
class TransformVisitor
{
  public:
    //!@{
    //! \name Type aliases
    using ParamsRef = NativeCRef<TransformParamsData>;
    //!@}

  public:
    // Construct from transform params data
    explicit inline CELER_FUNCTION TransformVisitor(ParamsRef const&);

    // Apply the function to the transform specified by the given ID
    template<class F>
    inline CELER_FUNCTION decltype(auto) operator()(F&& typed_visitor,
                                                    TransformId t);

  private:
    ParamsRef const& params_;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct from transform params data.
 */
CELER_FUNCTION TransformVisitor::TransformVisitor(ParamsRef const& params)
    : params_(params)
{
    CELER_EXPECT(params_);
}

#if !defined(__DOXYGEN__) || __DOXYGEN__ > 0x010908
//---------------------------------------------------------------------------//
/*!
 * Apply the function to the transform specified by the given ID.
 */
template<class F>
CELER_FUNCTION decltype(auto) TransformVisitor::operator()(F&& func,
                                                           TransformId id)
{
    CELER_EXPECT(id < params_.types.size());

    using TT = TransformType;

    TT const type = params_.types[id];
    size_type const idx = params_.indices[id];

#    define ORANGE_TV_CASE(ENUM, FIELD) \
        case TT::ENUM: { \
            using ImplT = \
                typename TransformTypeTraits<TT::ENUM>::runtime_type; \
            CELER_ASSERT(idx < params_.FIELD.size()); \
            return celeritas::forward<F>(func)( \
                ImplT{*(params_.FIELD.data().get() + idx)}); \
        }
    switch (type)
    {
        case TT::no_transformation:
            return celeritas::forward<F>(func)(NoTransformation{});
            ORANGE_TV_CASE(translation, translations);
            ORANGE_TV_CASE(rotation, rotations);
            ORANGE_TV_CASE(transformation, transformations);
        default:
            CELER_ASSERT_UNREACHABLE();
    }
#    undef ORANGE_TV_CASE
}
#endif

//---------------------------------------------------------------------------//
}  // namespace celeritas
