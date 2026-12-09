//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/detail/OnloadParams.hh
//---------------------------------------------------------------------------//
#pragma once

#include <string_view>

#include "corecel/data/AuxParams.hh"
#include "corecel/data/ParamsDataStore.hh"

#include "../OnloadData.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Manage params and per-stream state data for onloaded steps.
 *
 * The state is stored in the core state's auxiliary data and is sized to the
 * number of track slots.
 */
class OnloadParams final : public AuxParams<OnloadParamsData, OnloadStateData>
{
  public:
    // Construct with aux ID
    explicit OnloadParams(AuxId aux_id);

    //!@{
    //! \name Aux interface

    //! Short name for the aux data
    std::string_view label() const final { return "onload-steps"; }
    //! Index of this class instance in its registry
    AuxId aux_id() const final { return aux_id_; }
    //!@}

    //!@{
    //! \name Data interface

    //! Access onload properties on the host
    HostRef const& host_ref() const final { return mirror_.host_ref(); }
    //! Access onload properties on the device
    DeviceRef const& device_ref() const final { return mirror_.device_ref(); }
    //!@}

    //! Access host/device params/state ref
    using AuxParams::ref;

  private:
    AuxId aux_id_;
    ParamsDataStore<OnloadParamsData> mirror_;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
