//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/Transformation.cc
//---------------------------------------------------------------------------//
#include "Transformation.hh"

#include <algorithm>
#include <cmath>

#include "corecel/math/ArraySoftUnit.hh"
#include "corecel/math/SoftEqual.hh"
#include "orange/MatrixUtils.hh"

#include "Rotation.hh"
#include "Translation.hh"

namespace celeritas
{
namespace
{
//---------------------------------------------------------------------------//
//! Transpose a 3x3 matrix of any precision
template<class T>
SquareMatrix<T, 3> transpose(SquareMatrix<T, 3> const& m)
{
    SquareMatrix<T, 3> result;
    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
        {
            result[i][j] = m[j][i];
        }
    }
    return result;
}

//---------------------------------------------------------------------------//
//! Whether any element of an array is NaN
template<class T, std::size_t N>
bool has_nan(Array<T, N> const& a)
{
    return std::any_of(a.begin(), a.end(), [](T v) { return std::isnan(v); });
}

//! Whether any element of a square matrix is NaN
template<class T, std::size_t N>
bool has_nan(SquareMatrix<T, N> const& m)
{
    return std::any_of(m.begin(), m.end(), [](Array<T, N> const& row) {
        return has_nan(row);
    });
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Construct by inverting another transformation.
 */
template<class T, Ownership W>
auto Transformation<T, W>::from_inverse(Mat3 const& rot, Real3 const& trans)
    -> OwningT
{
    // Transpose the rotation
    Mat3 const rinv = transpose(rot);

    // Calculate the updated position
    Real3 tinv = gemv(real_type{-1}, rinv, trans, real_type{0}, Real3{});
    return OwningT{rinv, tinv};
}

//---------------------------------------------------------------------------//
/*!
 * Construct as an identity transform.
 */
template<class T, Ownership W>
Transformation<T, W>::Transformation()
    : Transformation{Translation<real_type, Ownership::value>{}}
{
}

//---------------------------------------------------------------------------//
/*!
 * Construct with rotation and translation.
 */
template<class T, Ownership W>
Transformation<T, W>::Transformation(Mat3 const& rot, Real3 const& trans)
    : data_{RecordT{RotationRecord<T>{rot}, TranslationRecord<T>{trans}}}
{
    static_assert(is_owning, "only owning transforms can be built by value");
    CELER_EXPECT(!has_nan(rot) && !has_nan(trans));
    if (CELER_UNLIKELY(this->calc_properties().scales))
    {
        CELER_NOT_IMPLEMENTED("transforms with scaling");
    }
}

//---------------------------------------------------------------------------//
/*!
 * Promote from a translation.
 */
template<class T, Ownership W>
Transformation<T, W>::Transformation(
    Translation<real_type, Ownership::value> const& tr)
    : data_{RecordT{RotationRecord<T>{}, tr.record()}}
{
    static_assert(is_owning, "only owning transforms can be built by value");
}

//---------------------------------------------------------------------------//
/*!
 * Promote from a rotation.
 */
template<class T, Ownership W>
Transformation<T, W>::Transformation(
    Rotation<real_type, Ownership::value> const& rot)
    : data_{RecordT{rot.record(), TranslationRecord<T>{}}}
{
    static_assert(is_owning, "only owning transforms can be built by value");
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the inverse during preprocessing.
 */
template<class T, Ownership W>
auto Transformation<T, W>::calc_inverse() const -> OwningT
{
    return Transformation::from_inverse(this->rotation(), this->translation());
}

//---------------------------------------------------------------------------//
/*!
 * Calculate properties about the matrix.
 */
template<class T, Ownership W>
auto Transformation<T, W>::calc_properties() const -> Properties
{
    Mat3 const rot = this->rotation();
    auto det = determinant(rot);

    Properties result;
    result.reflects = det < 0;
    result.scales = !std::all_of(rot.begin(), rot.end(), [](Real3 const& row) {
        return is_soft_unit_vector(row);
    });
    CELER_ENSURE(soft_equal(std::fabs(det), real_type{1}) || result.scales);
    return result;
}

//---------------------------------------------------------------------------//
// EXPLICIT INSTANTIATION
//---------------------------------------------------------------------------//

template class Transformation<float, Ownership::value>;
template class Transformation<double, Ownership::value>;

//---------------------------------------------------------------------------//
}  // namespace celeritas
