//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/Rotation.cc
//---------------------------------------------------------------------------//
#include "Rotation.hh"

#include <algorithm>
#include <cmath>

#include "corecel/math/ArraySoftUnit.hh"
#include "corecel/math/SoftEqual.hh"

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
//! Whether any element of a square matrix is NaN
template<class T, std::size_t N>
bool has_nan(SquareMatrix<T, N> const& m)
{
    return std::any_of(m.begin(), m.end(), [](Array<T, N> const& row) {
        return std::any_of(
            row.begin(), row.end(), [](T v) { return std::isnan(v); });
    });
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Construct as an identity rotation.
 */
template<class T, Ownership W>
Rotation<T, W>::Rotation() : data_{RecordT{}}
{
    static_assert(is_owning, "only owning transforms can be built by value");
}

//---------------------------------------------------------------------------//
/*!
 * Construct with a rotation matrix.
 */
template<class T, Ownership W>
Rotation<T, W>::Rotation(Mat3 const& rot) : data_{RecordT{rot}}
{
    static_assert(is_owning, "only owning transforms can be built by value");
    CELER_EXPECT(!has_nan(rot));
    if (CELER_UNLIKELY(this->calc_properties().scales))
    {
        CELER_NOT_IMPLEMENTED("transforms with scaling");
    }
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the inverse (transpose) during preprocessing.
 */
template<class T, Ownership W>
auto Rotation<T, W>::calc_inverse() const -> OwningT
{
    return OwningT{transpose(this->rotation())};
}

//---------------------------------------------------------------------------//
/*!
 * Calculate properties about the matrix.
 */
template<class T, Ownership W>
auto Rotation<T, W>::calc_properties() const -> Properties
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

template class Rotation<float, Ownership::value>;
template class Rotation<double, Ownership::value>;

//---------------------------------------------------------------------------//
}  // namespace celeritas
