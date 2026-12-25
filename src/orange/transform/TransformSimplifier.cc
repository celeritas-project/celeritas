//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformSimplifier.cc
//---------------------------------------------------------------------------//
#include "TransformSimplifier.hh"

#include "corecel/math/ArrayUtils.hh"
#include "orange/MatrixUtils.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Translation may simplify to no transformation.
 */
VariantTransform TransformSimplifier::operator()(TranslationVal const& t)
{
    if (soft_zero_(norm(t.translation())))
    {
        // Distance to origin is less than tolerance
        return NoTransformation{};
    }
    return t;
}

//---------------------------------------------------------------------------//
/*!
 * Rotation may simplify to no transformation.
 *
 * See the derivation in the class documentation.
 */
VariantTransform TransformSimplifier::operator()(RotationVal const& r)
{
    real_type tr = trace(r.rotation());
    if (tr >= 3 - ipow<2>(soft_zero_.abs()))
    {
        // Rotation results in no more then epsilon movement
        return NoTransformation{};
    }
    return r;
}

/*!
 * Simplify, possibly to translation, rotation, or no transform.
 *
 * See the derivation in the class documentation.
 */
VariantTransform TransformSimplifier::operator()(TransformationVal const& t)
{
    real_type tr = trace(t.rotation());
    if (tr >= 3 - ipow<2>(soft_zero_.abs()))
    {
        // Rotation results in no more then epsilon movement
        return (*this)(TranslationVal{t.translation()});
    }
    if (soft_zero_(norm(t.translation())))
    {
        // Distance to origin is less than tolerance
        return RotationVal{t.rotation()};
    }
    return t;
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
