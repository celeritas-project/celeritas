//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformInserter.cc
//---------------------------------------------------------------------------//
#include "TransformInserter.hh"

#include <variant>

#include "corecel/data/CollectionBuilder.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct with a reference to mutable host data.
 */
TransformInserter::TransformInserter(HostVal<TransformParamsData>& data)
    : data_(data)
{
}

//---------------------------------------------------------------------------//
/*!
 * Add a transform from a variant.
 */
TransformId TransformInserter::operator()(VariantTransform const& vt)
{
    CELER_ASSUME(!vt.valueless_by_exception());
    return std::visit(*this, vt);
}

//---------------------------------------------------------------------------//
/*!
 * Add an identity transform, reusing the same ID everywhere.
 */
TransformId TransformInserter::operator()(NoTransformation const&)
{
    if (!null_transform_)
    {
        null_transform_ = this->push_back(TransformType::no_transformation, 0);
    }
    return null_transform_;
}

//---------------------------------------------------------------------------//
/*!
 * Add a translation.
 */
TransformId TransformInserter::operator()(TranslationVal const& tr)
{
    auto id = CollectionBuilder{&data_.translations}.push_back(tr.record());
    return this->push_back(TransformType::translation, id.get());
}

//---------------------------------------------------------------------------//
/*!
 * Add a rotation.
 */
TransformId TransformInserter::operator()(RotationVal const& rot)
{
    auto id = CollectionBuilder{&data_.rotations}.push_back(rot.record());
    return this->push_back(TransformType::rotation, id.get());
}

/*!
 * Add a rotation and translation.
 */
TransformId TransformInserter::operator()(TransformationVal const& tr)
{
    auto id = CollectionBuilder{&data_.transformations}.push_back(tr.record());
    return this->push_back(TransformType::transformation, id.get());
}

//---------------------------------------------------------------------------//
/*!
 * Add the type and record index of a new transform.
 */
TransformId TransformInserter::push_back(TransformType type, size_type idx)
{
    auto result = CollectionBuilder{&data_.types}.push_back(type);
    CollectionBuilder{&data_.indices}.push_back(idx);

    CELER_ENSURE(data_.indices.size() == data_.types.size());
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
