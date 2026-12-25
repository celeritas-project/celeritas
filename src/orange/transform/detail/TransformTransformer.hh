//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/detail/TransformTransformer.hh
//---------------------------------------------------------------------------//
#pragma once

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
 * Apply a transformation to another transformation.
 *
 * An instance of this class applies a daughter-to-parent translation to
 * another transformation: the translation needed to relocate a "lower"
 * universe to a new coordinate system in the "higher" universe.
 *
 * Given a transform operator \b T defined \f[
   \mathbf{T}x = \mathbf{R} x + t
 * \f]
 * this operation returns a new transform
 * \f[
   \mathbf{T}' = \mathbf{T}_A \mathbf{T}_B
 * \f]
 * where \f$\mathbf{T}_A\f$ is the constructor argument
 * (the operator itself), \f$\mathbf{T}_b\f$ is the argument passed to the call
 * operator, and the \f$\mathbf{T}'\f$ is the return value.
 * The new transform has rotation
 * \f[
   \mathbf{R}' = \mathbf{R}_A\mathbf{R}_B
 * \f]
 * and translation
 * \f[
   \mathbf{t}' = \mathbf{R}_A\mathbf{t}_B + \mathbf{t}_A
 * \f]
 */
class TransformTransformer
{
  public:
    //@{
    //! \name Type aliases
    using Mat3 = SquareMatrix<real_type, 3>;
    //@}

  public:
    //! Construct with the new reference frame of the transformation
    explicit TransformTransformer(TransformationVal const& tr) : tr_{tr} {}

    //! Transform an identity
    TransformationVal const& operator()(NoTransformation const&) const
    {
        return tr_;
    }

    //!@{
    //! Transform a transformation
    inline TransformationVal operator()(Mat3 const&) const;
    inline TransformationVal operator()(RotationVal const&) const;
    inline TransformationVal operator()(TransformationVal const&) const;
    inline TransformationVal operator()(TranslationVal const&) const;
    //!@}

  private:
    TransformationVal tr_;
};

//---------------------------------------------------------------------------//
/*!
 * Apply a transformation to a rotation matrix.
 */
TransformationVal TransformTransformer::operator()(Mat3 const& other) const
{
    return TransformationVal{gemm(tr_.rotation(), other), tr_.translation()};
}

//---------------------------------------------------------------------------//
/*!
 * Apply a transformation to a rotation.
 */
TransformationVal TransformTransformer::operator()(RotationVal const& rot) const
{
    return (*this)(rot.rotation());
}

/*!
 * Apply a transformation to a transform.
 */
TransformationVal TransformTransformer::operator()(
    TransformationVal const& other) const
{
    return TransformationVal{gemm(tr_.rotation(), other.rotation()),
                             tr_.transform_up(other.translation())};
}

//---------------------------------------------------------------------------//
/*!
 * Apply a transformation to a translation.
 */
TransformationVal TransformTransformer::operator()(
    TranslationVal const& other) const
{
    return TransformationVal{tr_.rotation(),
                             tr_.transform_up(other.translation())};
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
