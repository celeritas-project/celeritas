//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/g4org/Transformer.hh
//---------------------------------------------------------------------------//
#pragma once

#include <G4AffineTransform.hh>
#include <G4RotationMatrix.hh>
#include <G4ThreeVector.hh>
#include <G4Transform3D.hh>

#include "corecel/Macros.hh"
#include "geocel/Types.hh"
#include "geocel/g4/Convert.hh"
#include "orange/transform/NoTransformation.hh"
#include "orange/transform/Rotation.hh"
#include "orange/transform/Transformation.hh"
#include "orange/transform/Translation.hh"
#include "orange/transform/VariantTransform.hh"

#include "Scaler.hh"

namespace celeritas
{
namespace g4org
{
//---------------------------------------------------------------------------//
/*!
 * Return an ORANGE transformation from a Geant4 transformation.
 *
 * In Geant4, "object" or "direct" transform refers to daughter-to-parent, how
 * to place the daughter object in the parent. The "frame" transform (raw \c
 * GetTransform or the \c fPtrTransform object) is how to transform from parent
 * to daughter and is the inverse of that transform.
 *
 * Even though the affine transform's matrix has a \c operator() which does a
 * matrix-vector multiply (aka \c gemv), this is *not* the same as the affine
 * transform's rotation, which applies the *inverse* of the stored matrix.
 *
 * All ORANGE/Celeritas transforms are "daughter to parent". The transforms
 * returned from this function \em must be daughter-to-parent!
 */
class Transformer
{
  public:
    //!@{
    //! \name Type aliases
    using Real3 = Array<real_type, 3>;
    //!@}

  public:
    // Construct with a scale
    inline explicit Transformer(Scaler const& scale);

    // Convert a translation
    inline TranslationVal operator()(G4ThreeVector const& t) const;

    // Convert a pure rotation
    inline RotationVal operator()(G4RotationMatrix const& g4rm) const;

    // Convert a translation + rotation
    inline TransformationVal operator()(G4ThreeVector const& t,
                                        G4RotationMatrix const& g4rm) const;

    // Convert a more general transform (includes reflection)
    inline TransformationVal operator()(G4Transform3D const& g4tr) const;

    // Convert a general affine transform
    inline VariantTransform variant(G4AffineTransform const& at) const;

    // Construct dynamically
    inline VariantTransform variant(G4ThreeVector const& t,
                                    G4RotationMatrix const* rot) const;

  private:
    //// DATA ////

    Scaler const& scale_;
};

//---------------------------------------------------------------------------//
// FREE FUNCTIONS
//---------------------------------------------------------------------------//
// Convert a ThreeVector
inline Real3 convert_from_geant(G4ThreeVector const& vec);

//---------------------------------------------------------------------------//
// Convert three doubles to a Real3
inline Real3 convert_from_geant(double x, double y, double z);

//---------------------------------------------------------------------------//
// Convert a rotation matrix
inline SquareMatrixReal3 convert_from_geant(G4RotationMatrix const& rot);

//---------------------------------------------------------------------------//
// Get the transpose/inverse of a rotation matrix
inline SquareMatrixReal3 transposed_from_geant(G4RotationMatrix const& rot);

//---------------------------------------------------------------------------//
// Whether a vector has zero magnitude
inline bool is_zero(G4ThreeVector const& vec);

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct with a scaling function.
 */
Transformer::Transformer(Scaler const& scale) : scale_{scale} {}

//---------------------------------------------------------------------------//
/*!
 * Create a transform from a translation.
 */
auto Transformer::operator()(G4ThreeVector const& t) const -> TranslationVal
{
    return TranslationVal{scale_.to<Real3>(t[0], t[1], t[2])};
}

//---------------------------------------------------------------------------//
/*!
 * Create a transform from a rotation.
 */
auto Transformer::operator()(G4RotationMatrix const& g4rm) const -> RotationVal
{
    return RotationVal{
        SquareMatrixReal3{Real3(g4rm.xx(), g4rm.xy(), g4rm.xz()),
                          Real3(g4rm.yx(), g4rm.yy(), g4rm.yz()),
                          Real3(g4rm.zx(), g4rm.zy(), g4rm.zz())}};
}

//---------------------------------------------------------------------------//
/*!
 * Create a transform from a translation plus rotation.
 */
auto Transformer::operator()(G4ThreeVector const& g4t,
                             G4RotationMatrix const& g4rm) const
    -> TransformationVal
{
    SquareMatrixReal3 mat{Real3(g4rm.xx(), g4rm.xy(), g4rm.xz()),
                          Real3(g4rm.yx(), g4rm.yy(), g4rm.yz()),
                          Real3(g4rm.zx(), g4rm.zy(), g4rm.zz())};

    return TransformationVal{mat, scale_.to<Real3>(g4t)};
}

//---------------------------------------------------------------------------//
/*!
 * Convert a more general transform (including possibly reflection).
 */
TransformationVal Transformer::operator()(G4Transform3D const& g4tr) const
{
    SquareMatrixReal3 mat{Real3(g4tr.xx(), g4tr.xy(), g4tr.xz()),
                          Real3(g4tr.yx(), g4tr.yy(), g4tr.yz()),
                          Real3(g4tr.zx(), g4tr.zy(), g4tr.zz())};

    return TransformationVal{
        mat, scale_.to<Real3>(g4tr.dx(), g4tr.dy(), g4tr.dz())};
}

//---------------------------------------------------------------------------//
/*!
 * Create a transform from an affine transform.
 *
 * The affine transform's stored rotation matrix is \em inverted! Also, this
 * is frequently used when the rotation is identity, so we make a special case.
 */
auto Transformer::variant(G4AffineTransform const& affine) const
    -> VariantTransform
{
    if (!affine.NetRotation().isIdentity())
    {
        auto rot = transposed_from_geant(affine.NetRotation());
        if (is_zero(affine.NetTranslation()))
        {
            return RotationVal{rot};
        }
        return TransformationVal{rot,
                                 scale_.to<Real3>(affine.NetTranslation())};
    }
    if (!is_zero(affine.NetTranslation()))
    {
        return TranslationVal{scale_.to<Real3>(affine.NetTranslation())};
    }
    return NoTransformation{};
}

//---------------------------------------------------------------------------//
/*!
 * Create a transform from a translation and optional rotation.
 */
auto Transformer::variant(G4ThreeVector const& trans,
                          G4RotationMatrix const* rot) const -> VariantTransform
{
    if (rot)
    {
        // Do another check for the identity matrix (parameterized volumes
        // often have one)
        if (!rot->isIdentity())
        {
            if (is_zero(trans))
            {
                return (*this)(*rot);
            }
            return (*this)(trans, *rot);
        }
    }
    if (!is_zero(trans))
    {
        return (*this)(trans);
    }
    return NoTransformation{};
}

//---------------------------------------------------------------------------//
/*!
 * Convert a ThreeVector.
 */
Real3 convert_from_geant(G4ThreeVector const& vec)
{
    return convert_from_geant(vec[0], vec[1], vec[2]);
}

//---------------------------------------------------------------------------//
/*!
 * Convert three doubles to a Real3.
 */
Real3 convert_from_geant(double x, double y, double z)
{
    return Real3{{static_cast<real_type>(x),
                  static_cast<real_type>(y),
                  static_cast<real_type>(z)}};
}

//---------------------------------------------------------------------------//
/*!
 * Convert a rotation matrix.
 */
SquareMatrixReal3 convert_from_geant(G4RotationMatrix const& rot)
{
    return {convert_from_geant(rot.xx(), rot.xy(), rot.xz()),
            convert_from_geant(rot.yx(), rot.yy(), rot.yz()),
            convert_from_geant(rot.zx(), rot.zy(), rot.zz())};
}

//---------------------------------------------------------------------------//
/*!
 * Get a transposed rotation matrix.
 */
SquareMatrixReal3 transposed_from_geant(G4RotationMatrix const& rot)
{
    return {convert_from_geant(rot.xx(), rot.yx(), rot.zx()),
            convert_from_geant(rot.xy(), rot.yy(), rot.zy()),
            convert_from_geant(rot.xz(), rot.yz(), rot.zz())};
}

//---------------------------------------------------------------------------//
/*!
 * Whether a vector has zero magnitude.
 */
CELER_FORCEINLINE bool is_zero(G4ThreeVector const& vec)
{
    return vec[0] == 0 && vec[1] == 0 && vec[2] == 0;
}

//---------------------------------------------------------------------------//
}  // namespace g4org
}  // namespace celeritas
