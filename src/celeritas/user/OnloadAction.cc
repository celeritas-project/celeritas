//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/OnloadAction.cc
//---------------------------------------------------------------------------//
#include "OnloadAction.hh"

#include <utility>

#include "corecel/Assert.hh"
#include "celeritas/global/ActionLauncher.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/global/CoreState.hh"
#include "celeritas/global/TrackExecutor.hh"

#include "OnloadData.hh"

#include "detail/OnloadExecutor.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Capture construction arguments.
 */
OnloadAction::OnloadAction(
    ActionId id, SPConstOnloadParams params, SPOnload callback)
    : id_(id), params_(std::move(params)), callback_(std::move(callback))
{
    CELER_EXPECT(id_);
    CELER_EXPECT(params_);
    CELER_EXPECT(callback_);
}

//---------------------------------------------------------------------------//
/*!
 * Gather onloaded steps from host data and process them.
 */
void OnloadAction::step(CoreParams const& params, CoreStateHost& state) const
{
    auto const& onload_params = params_->ref<MemSpace::native>();
    auto& onload_state = params_->state_ref<MemSpace::native>(state.aux());

    auto execute
        = TrackExecutor{params.ptr<MemSpace::native>(),
                        state.ptr(),
                        detail::OnloadExecutor{onload_params, onload_state}};
    launch_action(*this, params, state, execute);

    // Warmup produces no step result: don't retain data that won't be used
    if (!state.warming_up())
    {
        callback_->process_steps(
            OnloadState<MemSpace::native>{onload_state, state.stream_id()});
    }
}

//---------------------------------------------------------------------------//
#if !CELER_USE_DEVICE
void OnloadAction::step(CoreParams const&, CoreStateDevice&) const
{
    CELER_NOT_CONFIGURED("CUDA OR HIP");
}
#endif

//---------------------------------------------------------------------------//
}  // namespace celeritas
