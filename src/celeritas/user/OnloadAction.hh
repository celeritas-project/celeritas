//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/OnloadAction.hh
//! \sa test/celeritas/ext/GeantOnload.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "celeritas/ext/GeantOnload.hh"
#include "celeritas/global/ActionInterface.hh"

#include "detail/OnloadParams.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Gather onloaded tracks at the end of a step and pass them to the host.
 *
 * Tracks marked \c TrackStatus::onloaded have their post-step state gathered
 * into the \c OnloadStateData stored in the core state's auxiliary data. The
 * gathered steps are then handed to the \c GeantOnload callback, which
 * processes host steps immediately and defers device steps to its
 * thread-local \c OnloadProcessor . The callback is not invoked during
 * warm-up.
 */
class OnloadAction final : public CoreStepActionInterface
{
  public:
    //!@{
    //! \name Type aliases
    using SPConstOnloadParams = std::shared_ptr<detail::OnloadParams const>;
    using SPOnload = std::shared_ptr<GeantOnload>;
    //!@}

  public:
    // Construct with action ID, aux storage, and host callback
    OnloadAction(ActionId id, SPConstOnloadParams params, SPOnload callback);

    // Launch kernel with host data
    void step(CoreParams const&, CoreStateHost&) const final;

    // Launch kernel with device data
    void step(CoreParams const&, CoreStateDevice&) const final;

    //! ID of the action
    ActionId action_id() const final { return id_; }

    //! Short name for the action
    std::string_view label() const final { return "onload-steps"; }

    //! Name of the action (for user output)
    std::string_view description() const final
    {
        return "gather onloaded steps for host processing";
    }

    //! Dependency ordering of the action
    StepActionOrder order() const final { return StepActionOrder::user_post; }

  private:
    ActionId id_;
    SPConstOnloadParams params_;
    SPOnload callback_;
};

//---------------------------------------------------------------------------//
}  // namespace celeritas
