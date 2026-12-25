//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformFwd.hh
//! \brief Forward declaration of transform classes
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
template<class T, Ownership W>
class Translation;
template<class T, Ownership W>
class Rotation;

template<class T, Ownership W>
class Transformation;
class NoTransformation;
class SignedPermutation;

//! Setup-time (owning) translation
using TranslationVal = Translation<real_type, Ownership::value>;
//! Setup-time (owning) rotation plus translation
using RotationVal = Rotation<real_type, Ownership::value>;
using TransformationVal = Transformation<real_type, Ownership::value>;

//! Runtime translation that references a record in params data
template<class T>
using TranslationCref = Translation<T, Ownership::const_reference>;
//! Runtime rotation plus translation that references a record
template<class T>
using RotationCref = Rotation<T, Ownership::const_reference>;

template<class T>
using TransformationCref = Transformation<T, Ownership::const_reference>;

//---------------------------------------------------------------------------//
}  // namespace celeritas
