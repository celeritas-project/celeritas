//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/detail/TransformTranslator.hh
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
 * Apply a translation to a transform to get another transform.
 *
 * An instance of this class applies a daughter-to-parent translation to
 * another transformation: the translation needed to relocate a "lower"
 * universe to a new coordinate system in the "higher" universe.
 *
 * Given a transform operator \b T defined \f[
   \mathbf{T} x = \mathbf{R} x + t
 * \f]
 * and a translation operator defined \f[
   \mathbf{\tilde T} x = x + t
 * \f]
 * where \f$ \mathbf{R} = \mathbf{I} \f$ is the implicit rotation matrix for
 * a translation, this operation returns a new transform
 * \f[
   \mathbf{T}' = \mathbf{\tilde T}_A \mathbf{T}_B
 * \f]
 * where \f$\mathbf{\tilde T}_A\f$ is the constructor argument, \b T_B is the
 argument passed to the call operator,
 * and the \f$\mathbf{T}'\f$ is the return value.
 * The resulting transform has rotation
 * \f[
   \mathbf{R}' = \mathbf{R}_B
 * \f]
 * and translation
 * \f[
   \mathbf{t}' = \mathbf{t}_B + \mathbf{t}_A
 * \f]
 */
class TransformTranslator
{
  public:
    //@{
    //! \name Type aliases
    using Mat3 = SquareMatrixReal3;
    //@}

  public:
    //! Construct with the new reference frame of the translation
    explicit TransformTranslator(TranslationVal const& tr) : tr_{tr} {}

    //// TRANSFORMATIONS ////

    //! Transform an identity
    TranslationVal const& operator()(NoTransformation const&) const
    {
        return tr_;
    }

    inline TransformationVal operator()(Mat3 const&) const;

    inline TransformationVal operator()(RotationVal const&) const;

    inline TransformationVal operator()(TransformationVal const&) const;

    inline TranslationVal operator()(TranslationVal const&) const;

  private:
    TranslationVal tr_;
};

//---------------------------------------------------------------------------//
/*!
 * Apply a translation to a rotation matrix.
 */
TransformationVal TransformTranslator::operator()(Mat3 const& rot) const
{
    return TransformationVal{rot, tr_.translation()};
}

//---------------------------------------------------------------------------//
/*!
 * Apply a translation to a rotation.
 */
TransformationVal TransformTranslator::operator()(RotationVal const& rot) const
{
    return (*this)(rot.rotation());
}

/*!
 * Apply a translation to a transform.
 */
TransformationVal TransformTranslator::operator()(
    TransformationVal const& tr) const
{
    return TransformationVal{tr.rotation(),
                             tr.translation() + tr_.translation()};
}

//---------------------------------------------------------------------------//
/*!
 * Apply a translation to another translation.
 */
TranslationVal TransformTranslator::operator()(TranslationVal const& tl) const
{
    return TranslationVal{tl.translation() + tr_.translation()};
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
