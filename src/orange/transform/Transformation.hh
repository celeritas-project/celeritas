//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/Transformation.hh
//---------------------------------------------------------------------------//
#pragma once

#include <type_traits>

#include "corecel/Macros.hh"
#include "corecel/cont/Array.hh"
#include "corecel/data/RecordPolicy.hh"
#include "corecel/math/ArrayOperators.hh"
#include "geocel/Types.hh"
#include "orange/MatrixUtils.hh"
#include "orange/OrangeTypes.hh"

#include "Rotation.hh"
#include "TransformData.hh"
#include "TransformFwd.hh"
#include "Translation.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Apply transformations with rotation and/or reflection.
 *
 * \note The nomenclature in this class assumes the translation vector and
 * rotation matrix given represent "daughter-to-parent"! This is because we
 * think of rotations being with respect to the daughter's origin rather than
 * the parent's.
 *
 * This class enables transforms between daughter and parent coordinate
 * system. The transfer from a daughter into a parent system ("up" in a
 * hierarchy of universes) is
 * \f[
   \mathbf{r}_p = \mathbf{R}\mathbf{r}_d + \mathbf{t}\:,
 * \f]
 * Where the subscripts \e p,d refer to the parent and daughter coordinate
 * systems, respectively.  The vector \b t is a translation vector.  To go
 * from the parent into the daughter system ("down" in a universe hierarchy) we
 * apply the inverse:
 * \f[
   \mathbf{r}_d = \mathbf{R}^T(\mathbf{r}_p - \mathbf{t})\:.
 * \f]
 * where the transpose of \b R is equal to its inverse because the matrix is
 * unitary.
 *
 * The rotation matrix is indexed with C ordering, [i][j]. If a rotation
 * matrix, it should be a orthonormal with a determinant is 1 if not reflecting
 * (proper) or -1 if reflecting (improper). A transformation that applies a
 * scaling has non-unit eigenvalues.
 *
 * It is the caller's job to ensure a user-provided low-precision rotation
 * matrix is orthonormal: see \c celeritas::orthonormalize . (Add \c
 * CELER_VALIDATE to the calling code if constructing a transformation matrix
 * from user input or a suspect source.)
 *
 * The precision \c T and ownership \c W (see \c RecordPolicy and
 * \ref orange_transform_data ) selects the precision and whether the instance
 * owns a copy of the data or references a record in params data. Only owning
 * instances can be constructed from values, exported, compared, or inverted.
 * The \c TransformationVal alias is the owning type with the default real type.
 * Out-of-line setup functions are explicitly instantiated for \c float and
 * \c double in \c Transformation.cc .
 *
 * \todo Scaling is not yet implemented correctly.
 */
template<class T, Ownership W>
class Transformation
{
  public:
    //!@{
    //! \name Type aliases
    using real_type = T;
    using Real3 = Array<real_type, 3>;
    using Mat3 = SquareMatrix<real_type, 3>;
    using RecordT = TransformationRecord<real_type>;
    using OwningT = Transformation<real_type, Ownership::value>;
    //!@}

    //! Calculated properties about the transformation
    struct Properties
    {
        bool reflects{false};  //!< Improper: applies a reflection
        bool scales{false};  //!< Applies a scale factor
    };

    //! Whether this instance owns its data
    static constexpr bool is_owning = W == Ownership::value;

    //! Transformation type identifier
    static CELER_CONSTEXPR_FUNCTION TransformType transform_type()
    {
        return TransformType::transformation;
    }

  public:
    // Construct by inverting a parent-to-daughter transformation
    static OwningT from_inverse(Mat3 const& rot, Real3 const& trans);

    //// CONSTRUCTORS ////

    //! Construct from a record (copy or reference, depending on policy)
    template<class R, class = std::enable_if_t<std::is_same_v<R, RecordT>>>
    explicit CELER_FUNCTION Transformation(R const& record) : data_{record}
    {
    }

    // Construct and check the input (owning only)
    Transformation(Mat3 const& rot, Real3 const& trans);

    // Construct from an identity transformation + translation (owning only)
    Transformation();

    // Promote from a translation (owning only)
    explicit Transformation(Translation<real_type, Ownership::value> const&);

    // Promote from a rotation (owning only)
    explicit Transformation(Rotation<real_type, Ownership::value> const&);

    //// ACCESSORS ////

    //! Rotation matrix (reference if owning, loaded value otherwise)
    CELER_FORCEINLINE_FUNCTION decltype(auto) rotation() const
    {
        if constexpr (W == Ownership::value)
        {
            return (data_.record().rotation.rotation);
        }
        else
        {
            return data_.sub(&RecordT::rotation).get(&RotationRecord<T>::rotation);
        }
    }

    //! Translation vector (reference if owning, loaded value otherwise)
    CELER_FORCEINLINE_FUNCTION decltype(auto) translation() const
    {
        if constexpr (W == Ownership::value)
        {
            return (data_.record().translation.translation);
        }
        else
        {
            return data_.sub(&RecordT::translation).get(&TranslationRecord<T>::translation);
        }
    }

    //! Rotation component: references this object's record, no extra storage
    CELER_FORCEINLINE_FUNCTION Rotation<real_type, Ownership::const_reference>
    rotation_part() const
    {
        return Rotation<real_type, Ownership::const_reference>{
            data_.sub(&RecordT::rotation)};
    }

    //! Translation component: references this object's record
    CELER_FORCEINLINE_FUNCTION
    Translation<real_type, Ownership::const_reference>
    translation_part() const
    {
        return Translation<real_type, Ownership::const_reference>{
            data_.sub(&RecordT::translation)};
    }

    //! Get the record for type-deleted storage (owning only)
    CELER_FUNCTION RecordT const& record() const
    {
        static_assert(is_owning, "only owning transforms can export records");
        return data_.record();
    }

    //// CALCULATION ////

    // Transform from daughter to parent
    [[nodiscard]] inline CELER_FUNCTION Real3 transform_up(
        Real3 const& pos) const;

    // Transform from parent to daughter
    [[nodiscard]] inline CELER_FUNCTION Real3 transform_down(
        Real3 const& parent_pos) const;

    // Rotate from daughter to parent
    [[nodiscard]] inline CELER_FUNCTION Real3 rotate_up(Real3 const& dir) const;

    // Rotate from parent to daughter
    [[nodiscard]] inline CELER_FUNCTION Real3 rotate_down(
        Real3 const& parent_dir) const;

    // Calculate the inverse during preprocessing
    OwningT calc_inverse() const;

    // Calculate properties about the matrix
    Properties calc_properties() const;

    //!@{
    //! Host-only comparators
    friend bool operator==(Transformation const& a, Transformation const& b)
    {
        return a.rotation() == b.rotation()
               && a.translation() == b.translation();
    }
    friend bool operator!=(Transformation const& a, Transformation const& b)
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
 *
 * Apply the rotation matrix, add the translation.
 */
template<class T, Ownership W>
CELER_FUNCTION auto Transformation<T, W>::transform_up(Real3 const& pos) const
    -> Real3
{
    // Load the record data once (a by-value copy if using ldg)
    auto&& rot = this->rotation();
    auto&& tra = this->translation();
    return gemv(real_type{1}, rot, pos, real_type{1}, tra);
}

//---------------------------------------------------------------------------//
/*!
 * Transform from parent to daughter.
 *
 * Subtract the translation, then apply the inverse of the rotation matrix (its
 * transpose).
 */
template<class T, Ownership W>
CELER_FUNCTION auto Transformation<T, W>::transform_down(Real3 const& pos) const
    -> Real3
{
    auto&& rot = this->rotation();
    auto&& tra = this->translation();
    return gemv(matrix::transpose, rot, pos - tra);
}

//---------------------------------------------------------------------------//
/*!
 * Rotate from daughter to parent.
 */
template<class T, Ownership W>
CELER_FUNCTION auto Transformation<T, W>::rotate_up(Real3 const& d) const
    -> Real3
{
    return gemv(this->rotation(), d);
}

//---------------------------------------------------------------------------//
/*!
 * Rotate from parent to daughter.
 */
template<class T, Ownership W>
CELER_FUNCTION auto Transformation<T, W>::rotate_down(Real3 const& d) const
    -> Real3
{
    return gemv(matrix::transpose, this->rotation(), d);
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
