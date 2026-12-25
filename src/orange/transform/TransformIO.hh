//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformIO.hh
//---------------------------------------------------------------------------//
#pragma once

#include <iosfwd>
#include <vector>

#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"

#include "TransformTypeTraits.hh"
#include "VariantTransform.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
//!@{
//! Print transforms to a stream.

std::ostream& operator<<(std::ostream&, NoTransformation const&);
std::ostream& operator<<(std::ostream&, TranslationVal const&);
std::ostream& operator<<(std::ostream&, RotationVal const&);
std::ostream& operator<<(std::ostream&, TransformationVal const&);

// Flatten a transform into 0, 3, or 12 reals (rotation by row, translation)
std::vector<real_type> flatten_transform(VariantTransform const&);

// Reconstruct a transform from flattened data
VariantTransform unflatten_transform(Span<real_type const>);

//!@}
//---------------------------------------------------------------------------//
}  // namespace celeritas
