//------------------------------ -*- cuda -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/LookupTableInteractionModel.cu
//---------------------------------------------------------------------------//
#include "LookupTableInteractionModel.hh"

#include "celeritas/optical/CoreParams.hh"
#include "celeritas/optical/CoreState.hh"
#include "celeritas/optical/action/ActionLauncher.device.hh"
#include "celeritas/optical/action/TrackSlotExecutor.hh"

#include "LookupTableInteractor.hh"
#include "SurfaceInteractionApplier.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Launch kernel with device data.
 */
void LookupTableInteractionModel::step(CoreParams const& params,
                                       CoreStateDevice& state) const
{
    auto execute = make_surface_physics_executor(
        params.ptr<MemSpace::native>(),
        state.ptr(),
        SurfacePhysicsOrder::interaction,
        this->surface_model_id(),
        SurfaceInteractionApplier{
            LookupTableInteractor::Executor{data_.device_ref()}});

    static ActionLauncher<decltype(execute)> const launch_kernel(*this);
    launch_kernel(state, execute);
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
