//------------------------------ -*- cuda -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/OnloadAction.cu
//---------------------------------------------------------------------------//
#include "OnloadAction.hh"

#include "celeritas/global/ActionLauncher.device.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/global/CoreState.hh"
#include "celeritas/global/TrackExecutor.hh"

#include "OnloadData.hh"

#include "detail/OnloadExecutor.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Gather onloaded steps from device data and enqueue their transfer.
 */
void OnloadAction::step(CoreParams const& params, CoreStateDevice& state) const
{
    auto const& onload_params = params_->ref<MemSpace::native>();
    auto& onload_state = params_->state_ref<MemSpace::native>(state.aux());

    auto execute
        = TrackExecutor{params.ptr<MemSpace::native>(),
                        state.ptr(),
                        detail::OnloadExecutor{onload_params, onload_state}};
    static ActionLauncher<decltype(execute)> const launch_kernel(*this);
    launch_kernel(state, execute);

    // Warmup produces no step result: don't retain data that won't be used
    if (!state.warming_up())
    {
        callback_->process_steps(
            OnloadState<MemSpace::native>{onload_state, state.stream_id()});
    }
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
