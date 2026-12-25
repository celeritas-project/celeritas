//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/Rotation.hh
//---------------------------------------------------------------------------//
#pragma once

#include <type_traits>

#include "corecel/Macros.hh"
#include "corecel/cont/Array.hh"
#include "corecel/data/RecordPolicy.hh"
#include "geocel/Types.hh"
#include "orange/MatrixUtils.hh"
#include "orange/OrangeTypes.hh"

#include "TransformData.hh"
#include "TransformFwd.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Apply a rotation and/or reflection about the origin (no translation).
 *
 * This is the rotation part of a \c Transformation : the daughter-to-parent
 * operation is
 * \f[
   \mathbf{r}_p = \mathbf{R}\mathbf{r}_d \:,
 * \f]
 * and the inverse is applied with the transpose of \b R . The rotation matrix
 * is indexed with C ordering, [i][j]. It should be orthonormal with a
 * determinant of 1 if not reflecting (proper) or -1 if reflecting (improper).
 *
 * The precision \c T and ownership \c W (see \c RecordPolicy and
 * \ref orange_transform_data ) selects the precision and whether the instance
 * owns a copy of the data or references a record in params data. Only owning
 * instances can be constructed from values, exported, compared, or inverted.
 * The \c RotationVal alias is the owning type with the default real type.
 * Out-of-line setup functions are explicitly instantiated for \c float and
 * \c double in \c Rotation.cc .
 *
 * \todo Scaling is not yet implemented correctly.
 */
template<class T, Ownership W>
class Rotation
{
  public:
    //!@{
    //! \name Type aliases
    using real_type = T;
    using Real3 = Array<real_type, 3>;
    using Mat3 = SquareMatrix<real_type, 3>;
    using RecordT = RotationRecord<real_type>;
    using OwningT = Rotation<real_type, Ownership::value>;
    //!@}

    //! Calculated properties about the rotation
    struct Properties
    {
        bool reflects{false};  //!< Improper: applies a reflection
        bool scales{false};  //!< Applies a scale factor
    };

    //! Whether this instance owns its data
    static constexpr bool is_owning = W == Ownership::value;

    //! Transform type identifier
    static CELER_CONSTEXPR_FUNCTION TransformType transform_type()
    {
        return TransformType::rotation;
    }

  public:
    //! Construct from a record (copy or reference, depending on policy)
    template<class R, class = std::enable_if_t<std::is_same_v<R, RecordT>>>
    explicit CELER_FUNCTION Rotation(R const& record) : data_{record}
    {
    }

    //! Reference a sub-record of a composed record (reference policy only)
    template<class H,
             std::enable_if_t<std::is_same_v<H, ConstRefPolicy<RecordT>>, int> = 0>
    explicit CELER_FUNCTION Rotation(H const& policy) : data_{policy}
    {
    }

    // Construct as the identity (owning only)
    Rotation();

    // Construct and check the input (owning only)
    explicit Rotation(Mat3 const& rot);

    //// ACCESSORS ////

    //! Rotation matrix (reference if owning, loaded value otherwise)
    CELER_FORCEINLINE_FUNCTION decltype(auto) rotation() const
    {
        return data_.get(&RecordT::rotation);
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

    // Calculate the inverse (transpose) during preprocessing
    OwningT calc_inverse() const;

    // Calculate properties about the matrix
    Properties calc_properties() const;

    //!@{
    //! Host-only comparators
    friend bool operator==(Rotation const& a, Rotation const& b)
    {
        return a.rotation() == b.rotation();
    }
    friend bool operator!=(Rotation const& a, Rotation const& b)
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
 * Transform from daughter to parent (rotate only).
 */
template<class T, Ownership W>
CELER_FUNCTION auto Rotation<T, W>::transform_up(Real3 const& pos) const
    -> Real3
{
    return this->rotate_up(pos);
}

//---------------------------------------------------------------------------//
/*!
 * Transform from parent to daughter (inverse rotate only).
 */
template<class T, Ownership W>
CELER_FUNCTION auto Rotation<T, W>::transform_down(Real3 const& pos) const
    -> Real3
{
    return this->rotate_down(pos);
}

//---------------------------------------------------------------------------//
/*!
 * Rotate from daughter to parent.
 */
template<class T, Ownership W>
CELER_FUNCTION auto Rotation<T, W>::rotate_up(Real3 const& d) const -> Real3
{
    return gemv(this->rotation(), d);
}

//---------------------------------------------------------------------------//
/*!
 * Rotate from parent to daughter.
 */
template<class T, Ownership W>
CELER_FUNCTION auto Rotation<T, W>::rotate_down(Real3 const& d) const -> Real3
{
    return gemv(matrix::transpose, this->rotation(), d);
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
