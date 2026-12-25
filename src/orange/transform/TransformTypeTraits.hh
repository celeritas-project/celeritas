//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformTypeTraits.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/math/Algorithms.hh"
#include "orange/OrangeTypes.hh"

#include "TransformFwd.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Map transform enumeration to transform class.
 *
 * Each specialization defines:
 * - \c type : the setup-time (owning) class, used for \c VariantTransform
 * - \c runtime_type : the class that references a record in params data
 *   (\c Ownership::const_reference ; the same class for transforms with no
 *   data)
 */
template<TransformType S>
struct TransformTypeTraits;

template<>
struct TransformTypeTraits<TransformType::no_transformation>
{
    using type = NoTransformation;
    using runtime_type = NoTransformation;
};

template<>
struct TransformTypeTraits<TransformType::translation>
{
    using type = TranslationVal;
    using runtime_type = TranslationCref<real_type>;
};

template<>
struct TransformTypeTraits<TransformType::rotation>
{
    using type = RotationVal;
    using runtime_type = RotationCref<real_type>;
};

template<>
struct TransformTypeTraits<TransformType::transformation>
{
    using type = TransformationVal;
    using runtime_type = TransformationCref<real_type>;
};

//---------------------------------------------------------------------------//
/*!
 * Expand a macro to a switch statement over all possible transform types.
 *
 * The \c func argument should be a functor that takes a single argument which
 * is a TransformTypeTraits instance.
 */
template<class F>
CELER_CONSTEXPR_FUNCTION decltype(auto) visit_transform_type(F&& func,
                                                             TransformType st)
{
#define ORANGE_TT_VISIT_CASE(TYPE) \
    case TransformType::TYPE: \
        return celeritas::forward<F>(func)( \
            TransformTypeTraits<TransformType::TYPE>{})

    switch (st)
    {
        ORANGE_TT_VISIT_CASE(no_transformation);
        ORANGE_TT_VISIT_CASE(translation);
        ORANGE_TT_VISIT_CASE(rotation);
        ORANGE_TT_VISIT_CASE(transformation);
        default:
            CELER_ASSERT_UNREACHABLE();
    }
#undef ORANGE_TT_VISIT_CASE
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
