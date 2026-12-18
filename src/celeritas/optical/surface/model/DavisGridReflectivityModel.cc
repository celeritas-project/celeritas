//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/DavisGridReflectivityModel.cc
//---------------------------------------------------------------------------//
#include "DavisGridReflectivityModel.hh"

#include <algorithm>

#include "corecel/data/CollectionBuilder.hh"
#include "corecel/data/DedupeCollectionBuilder.hh"
#include "celeritas/optical/CoreParams.hh"
#include "celeritas/optical/CoreState.hh"
#include "celeritas/optical/action/ActionLauncher.hh"
#include "celeritas/optical/action/TrackSlotExecutor.hh"

#include "DavisGridReflectivityExecutor.hh"
#include "ReflectivityApplier.hh"

namespace celeritas
{
namespace optical
{
namespace
{
//---------------------------------------------------------------------------//
/*!
 * Check an input.
 */
void validate_input(inp::DavisGridReflection const& input)
{
    CELER_VALIDATE(input,
                   << "Davis grid reflectivity needs at least one incidence "
                      "angle bin");
    CELER_VALIDATE(std::all_of(input.reflectivity.begin(),
                               input.reflectivity.end(),
                               [](double r) { return 0 <= r && r <= 1; }),
                   << "Davis grid reflectivity values must be in the unit "
                      "interval [0,1]");
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Construct the model from an ID and a layer map.
 */
DavisGridReflectivityModel::DavisGridReflectivityModel(
    SurfaceModelId id, std::map<PhysSurfaceId, InputT> const& layer_map)
    : SurfaceModel(id, "davis-grid-reflectivity")
{
    // Construct surface list
    surfaces_.reserve(layer_map.size());
    std::transform(layer_map.begin(),
                   layer_map.end(),
                   std::back_inserter(surfaces_),
                   [](auto const& layer) { return layer.first; });

    data_ = ParamsDataStore<DavisGridReflectivityData>{
        build_davis_grid_reflectivity_data(layer_map)};
}

//---------------------------------------------------------------------------//
/*!
 * Validate inputs and build the data of the model.
 */
HostVal<DavisGridReflectivityData> build_davis_grid_reflectivity_data(
    std::map<PhysSurfaceId, inp::DavisGridReflection> const& layer_map)
{
    // Surfaces that share a finish store their values once
    HostVal<DavisGridReflectivityData> data;
    auto build_surfaces = CollectionBuilder{&data.surfaces};
    auto build_reals = DedupeCollectionBuilder{&data.reals};

    for (auto const& [surface, input] : layer_map)
    {
        DavisGridReflectivityRecord record;
        validate_input(input);
        record.reflectivity = build_reals.insert_back(
            input.reflectivity.begin(), input.reflectivity.end());
        build_surfaces.push_back(record);
    }

    CELER_ENSURE(data);
    CELER_ENSURE(data.surfaces.size() == layer_map.size());

    return data;
}

//---------------------------------------------------------------------------//
/*!
 * Execute model with host data.
 */
void DavisGridReflectivityModel::step(CoreParams const& params,
                                      CoreStateHost& state) const
{
    launch_action(state,
                  make_surface_physics_executor(
                      params.ptr<MemSpace::native>(),
                      state.ptr(),
                      SurfacePhysicsOrder::reflectivity,
                      this->surface_model_id(),
                      ReflectivityApplier{
                          DavisGridReflectivityExecutor{data_.host_ref()}}));
}

//---------------------------------------------------------------------------//
/*!
 * Execute the model with device data.
 */
#if !CELER_USE_DEVICE
void DavisGridReflectivityModel::step(CoreParams const&, CoreStateDevice&) const
{
    CELER_NOT_CONFIGURED("CUDA OR HIP");
}
#endif

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
