//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformIO.cc
//---------------------------------------------------------------------------//
#include "TransformIO.hh"

#include <algorithm>
#include <iterator>
#include <variant>

#include "corecel/Assert.hh"
#include "corecel/cont/Array.hh"

#include "Rotation.hh"
#include "Transformation.hh"
#include "Translation.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
std::ostream& operator<<(std::ostream& os, NoTransformation const&)
{
    os << "{}";
    return os;
}

std::ostream& operator<<(std::ostream& os, TranslationVal const& tr)
{
    os << '{' << tr.translation() << '}';
    return os;
}

std::ostream& operator<<(std::ostream& os, RotationVal const& rot)
{
    os << '{' << rot.rotation() << '}';
    return os;
}

std::ostream& operator<<(std::ostream& os, TransformationVal const& tr)
{
    os << '{' << tr.rotation() << ", " << tr.translation() << '}';
    return os;
}

//---------------------------------------------------------------------------//
//---------------------------------------------------------------------------//
/*!
 * Flatten a transform into a vector of reals.
 *
 * The result is empty for \c NoTransformation , the translation vector for
 * \c TranslationVal , the rotation matrix (row-major) for \c RotationVal , and
 * the rotation matrix followed by the translation vector for
 * \c TransformationVal .
 */
std::vector<real_type> flatten_transform(VariantTransform const& vt)
{
    CELER_ASSUME(!vt.valueless_by_exception());
    std::vector<real_type> result;
    std::visit(
        [&result](auto const& tr) {
            using T = std::decay_t<decltype(tr)>;
            if constexpr (std::is_same_v<T, TranslationVal>)
            {
                auto const& t = tr.translation();
                result.insert(result.end(), t.begin(), t.end());
            }
            else if constexpr (std::is_same_v<T, RotationVal>)
            {
                for (auto const& row : tr.rotation())
                {
                    result.insert(result.end(), row.begin(), row.end());
                }
            }
            else if constexpr (std::is_same_v<T, TransformationVal>)
            {
                for (auto const& row : tr.rotation())
                {
                    result.insert(result.end(), row.begin(), row.end());
                }
                auto const& t = tr.translation();
                result.insert(result.end(), t.begin(), t.end());
            }
        },
        vt);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Reconstruct a transform from flattened data.
 *
 * \sa flatten_transform
 */
VariantTransform unflatten_transform(Span<real_type const> data)
{
    if (data.empty())
    {
        return NoTransformation{};
    }
    if (data.size() == 3)
    {
        return TranslationVal{TranslationVal::Real3{data[0], data[1], data[2]}};
    }
    if (data.size() == 9)
    {
        RotationVal::Mat3 rot;
        for (std::size_t i = 0; i < 3; ++i)
        {
            std::copy_n(data.begin() + 3 * i, 3, rot[i].begin());
        }
        return RotationVal{rot};
    }
    if (data.size() == 12)
    {
        TransformationVal::Mat3 rot;
        for (std::size_t i = 0; i < 3; ++i)
        {
            std::copy_n(data.begin() + 3 * i, 3, rot[i].begin());
        }
        return TransformationVal{
            rot, TransformationVal::Real3{data[9], data[10], data[11]}};
    }
    CELER_VALIDATE(
        false, << "invalid number of elements in transform: " << data.size());
    CELER_ASSERT_UNREACHABLE();
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
