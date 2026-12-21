//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/detail/OnloadExecutor.cc
//---------------------------------------------------------------------------//
#include "OnloadExecutor.hh"

#include "corecel/Assert.hh"
#include "celeritas/global/ActionLauncher.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/global/CoreState.hh"
#include "celeritas/global/TrackExecutor.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Gather the post-step state of onloaded tracks on host.
 */
void gather_onload_steps(CoreStepActionInterface const& action,
                         CoreParams const& params,
                         CoreState<MemSpace::host>& state,
                         HostRef<OnloadStateData>& steps)
{
    auto execute = TrackExecutor{
        params.ptr<MemSpace::native>(), state.ptr(), OnloadExecutor{steps}};
    launch_action(action, params, state, execute);
}

//---------------------------------------------------------------------------//
#if !CELER_USE_DEVICE
void gather_onload_steps(CoreStepActionInterface const&,
                         CoreParams const&,
                         CoreState<MemSpace::device>&,
                         DeviceRef<OnloadStateData>&)
{
    CELER_NOT_CONFIGURED("CUDA OR HIP");
}
#endif

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
