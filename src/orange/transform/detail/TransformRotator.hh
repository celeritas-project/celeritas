//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/detail/TransformRotator.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/math/ArrayOperators.hh"
#include "geocel/Types.hh"
#include "orange/MatrixUtils.hh"

#include "../NoTransformation.hh"
#include "../Rotation.hh"
#include "../Transformation.hh"
#include "../Translation.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Apply a rotation to a transform to get another transform.
 *
 * An instance of this class applies a daughter-to-parent rotation to another
 * transform. Given a rotation operator \f$\mathbf{R}_A\f$ (the constructor
 * argument) and a transform \f$\mathbf{T}_B x = \mathbf{R}_B x + t_B\f$ (the
 * call argument), the result is the transform with rotation
 * \f[
   \mathbf{R}' = \mathbf{R}_A\mathbf{R}_B
 * \f]
 * and translation
 * \f[
   \mathbf{t}' = \mathbf{R}_A\mathbf{t}_B \:.
 * \f]
 * Applying a rotation to a rotation (or to an identity) yields a rotation.
 */
class TransformRotator
{
  public:
    //! Construct with the new reference frame of the rotation
    explicit TransformRotator(RotationVal const& rot) : rot_{rot} {}

    //! Transform an identity
    RotationVal const& operator()(NoTransformation const&) const
    {
        return rot_;
    }

    //! Transform a rotation
    RotationVal operator()(RotationVal const& other) const
    {
        return RotationVal{gemm(rot_.rotation(), other.rotation())};
    }

    //! Transform a translation
    TransformationVal operator()(TranslationVal const& other) const
    {
        return TransformationVal{rot_.rotation(),
                                 rot_.rotate_up(other.translation())};
    }

    //! Transform a transformation
    TransformationVal operator()(TransformationVal const& other) const
    {
        return TransformationVal{gemm(rot_.rotation(), other.rotation()),
                                 rot_.rotate_up(other.translation())};
    }

  private:
    RotationVal rot_;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
