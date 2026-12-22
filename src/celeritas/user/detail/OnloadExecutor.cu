//------------------------------ -*- cuda -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/detail/OnloadExecutor.cu
//---------------------------------------------------------------------------//
#include "OnloadExecutor.hh"

#include "celeritas/global/ActionLauncher.device.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/global/CoreState.hh"
#include "celeritas/global/TrackExecutor.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Gather the post-step state of onloaded tracks on device.
 */
void gather_onload_steps(CoreStepActionInterface const& action,
                         CoreParams const& params,
                         CoreState<MemSpace::device>& state,
                         DeviceRef<OnloadStateData>& steps)
{
    auto execute = TrackExecutor{
        params.ptr<MemSpace::native>(), state.ptr(), OnloadExecutor{steps}};
    static ActionLauncher<decltype(execute)> const launch_kernel(action);
    launch_kernel(state, execute);
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
