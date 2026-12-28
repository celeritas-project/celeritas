//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformInserter.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"
#include "orange/OrangeTypes.hh"

#include "TransformData.hh"
#include "VariantTransform.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Help construct type-deleted transform data from setup-time transforms.
 *
 * This is a visitor of \c VariantTransform that appends each transform's
 * record to the corresponding collection in \c TransformParamsData and
 * returns an ID that can be used with \c TransformVisitor . See \ref
 * orange_transform_data for the full life cycle.
 *
 * Calling the inserter with the variant is equivalent to calling \c
 * std::visit with the inserter. Transforms are \em not deduplicated, except
 * that every \c NoTransformation maps to a single ID. (See \c
 * orangeinp::detail::TransformDeduplicator for deduplication during
 * construction.)
 *
 * \todo Add equality and hash for records and deduplicate here.
 */
class TransformInserter
{
  public:
    // Construct with a reference to mutable host data
    explicit TransformInserter(HostVal<TransformParamsData>&);

    // Add a transform from a variant
    TransformId operator()(VariantTransform const&);

    // Add a transform with a known type
    TransformId operator()(NoTransformation const&);
    TransformId operator()(TranslationVal const&);
    TransformId operator()(RotationVal const&);
    TransformId operator()(TransformationVal const&);

  private:
    HostVal<TransformParamsData>& data_;
    TransformId null_transform_;

    // Add the type and index of a new transform
    TransformId push_back(TransformType type, size_type idx);
};

//---------------------------------------------------------------------------//
}  // namespace celeritas
