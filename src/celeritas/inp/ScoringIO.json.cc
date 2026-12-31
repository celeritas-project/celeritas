//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/inp/ScoringIO.json.cc
//---------------------------------------------------------------------------//
#include "ScoringIO.json.hh"

#include "corecel/io/JsonUtils.json.hh"
#include "corecel/io/LabelIO.json.hh"

namespace celeritas
{
namespace inp
{
//---------------------------------------------------------------------------//
//!@{
//! I/O routines for JSON
//! \todo Add IO for \c GeandSd, \c OpticalDetector

void to_json(nlohmann::json& j, Scoring const&)
{
    j = nlohmann::json::object();
}

void from_json(nlohmann::json const&, Scoring&) {}

//!@}

//---------------------------------------------------------------------------//
}  // namespace inp
}  // namespace celeritas
