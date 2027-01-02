//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/LookupTableInteractionModel.cc
//---------------------------------------------------------------------------//
#include "LookupTableInteractionModel.hh"

#include <cmath>

#include "corecel/cont/Range.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/math/SoftEqual.hh"
#include "corecel/math/Turn.hh"
#include "celeritas/optical/CoreParams.hh"
#include "celeritas/optical/CoreState.hh"
#include "celeritas/optical/action/ActionLauncher.hh"
#include "celeritas/optical/action/TrackSlotExecutor.hh"

#include "LookupTableInteractor.hh"
#include "SurfaceInteraction.hh"
#include "SurfaceInteractionApplier.hh"

namespace celeritas
{
namespace optical
{
namespace
{
//---------------------------------------------------------------------------//
/*!
 * Check a table that is used by a surface.
 *
 * The kernel uses only the number of incident angular bins, which are uniform
 * from zero to a quarter turn. A photon that is not reflected needs a
 * transmitted direction, unless the table has no transmission data (the photon
 * is then absorbed).
 */
void validate_table(inp::SurfaceLookupTable const& table)
{
    CELER_VALIDATE(table,
                   << "look-up table '" << table.label
                   << "' has inconsistent or missing data");
    auto const& grid = table.incident_polar_grid;
    CELER_VALIDATE(
        grid.min == zero_quantity() && soft_equal(0.25, grid.max.value()),
        << "look-up table '" << table.label
        << "' incident angular bins must span zero to a quarter turn");
    for (auto i : range(table.reflectivity.size()))
    {
        double const r = table.reflectivity[i];
        CELER_VALIDATE(r >= 0 && r <= 1,
                       << "look-up table '" << table.label
                       << "' has reflectivity " << r << " in bin " << i
                       << ", outside [0, 1]");
        CELER_VALIDATE(table.transmission.empty()
                           || !table.transmission[i].empty() || r == 1,
                       << "look-up table '" << table.label
                       << "' has no transmitted direction in bin " << i
                       << " but reflectivity " << r);
    }
}

//---------------------------------------------------------------------------//
/*!
 * Check the directions of one bin.
 *
 * All values must be finite. The polar angle is measured from the normal that
 * points into the incident medium: reflected directions have a polar angle in
 * [0, 0.25) turns and transmitted directions in (0.25, 0.5]. A reflection bin
 * must have a direction (a transmission bin is checked with the
 * reflectivity).
 */
void validate_directions(std::string const& label,
                         SurfaceInteraction::Action action,
                         size_type bin,
                         inp::SurfaceLookupTable::MultisetDirection const& dirs)
{
    bool const refracted = action == SurfaceInteraction::Action::refracted;
    CELER_VALIDATE(refracted || !dirs.empty(),
                   << "look-up table '" << label
                   << "' has no reflected direction in bin " << bin);
    constexpr Turn_t<float> quarter_turn{0.25f};
    constexpr Turn_t<float> half_turn{0.5f};
    for (auto const& dir : dirs)
    {
        // The range checks below refuse a nonfinite polar angle
        CELER_VALIDATE(std::isfinite(dir.azimuth.value()),
                       << "look-up table '" << label
                       << "' has a nonfinite azimuth in bin " << bin);
        if (refracted)
        {
            CELER_VALIDATE(quarter_turn < dir.polar && dir.polar <= half_turn,
                           << "look-up table '" << label << "' has polar angle "
                           << dir.polar.value() << " turns in bin " << bin
                           << ", outside (0.25, 0.5]");
        }
        else
        {
            CELER_VALIDATE(
                dir.polar >= zero_quantity() && dir.polar < quarter_turn,
                << "look-up table '" << label << "' has polar angle "
                << dir.polar.value() << " turns in bin " << bin
                << ", outside [0, 0.25)");
        }
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert the directions of each incident angular bin of a table.
 */
ItemRange<LookupTableBin> insert_bins(
    std::string const& label,
    SurfaceInteraction::Action action,
    std::vector<inp::SurfaceLookupTable::MultisetDirection> const& bins,
    HostVal<LookupTableInteractionData>& data)
{
    auto build_bins = CollectionBuilder{&data.bins};
    auto build_directions = CollectionBuilder{&data.directions};

    std::vector<LookupTableBin> ranges;
    ranges.reserve(bins.size());
    for (auto i : range(bins.size()))
    {
        validate_directions(label, action, i, bins[i]);
        ranges.push_back(
            build_directions.insert_back(bins[i].begin(), bins[i].end()));
    }
    return build_bins.insert_back(ranges.begin(), ranges.end());
}

//---------------------------------------------------------------------------//
/*!
 * Validate and insert a table.
 */
LookupTableRecord insert_table(inp::SurfaceLookupTable const& table,
                               HostVal<LookupTableInteractionData>& data)
{
    validate_table(table);

    LookupTableRecord record;

    record.reflectivity = CollectionBuilder{&data.reals}.insert_back(
        table.reflectivity.begin(), table.reflectivity.end());

    record.reflection = insert_bins(table.label,
                                    SurfaceInteraction::Action::reflected,
                                    table.reflection,
                                    data);
    if (!table.transmission.empty())
    {
        record.transmission = insert_bins(table.label,
                                          SurfaceInteraction::Action::refracted,
                                          table.transmission,
                                          data);
    }
    return record;
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Construct the model from an ID, a layer map, and the shared tables.
 */
LookupTableInteractionModel::LookupTableInteractionModel(
    SurfaceModelId id,
    std::map<PhysSurfaceId, InputT> const& layer_map,
    VecTable const& tables)
    : SurfaceModel(id, "lookup-table-interaction")
{
    HostVal<LookupTableInteractionData> data;
    auto build_table_ids = CollectionBuilder{&data.table_ids};
    auto build_tables = CollectionBuilder{&data.tables};

    // Tables are only copied if a surface uses them: map the input table
    // index to the model's table ID
    std::vector<LookupTableId> model_table_ids(tables.size());

    surfaces_.reserve(layer_map.size());
    for (auto const& [surface, input] : layer_map)
    {
        CELER_VALIDATE(input.table,
                       << "physics surface " << surface.get()
                       << " has a look-up-table interaction without a table");
        CELER_VALIDATE(input.table.get() < tables.size(),
                       << "physics surface " << surface.get()
                       << " has a look-up-table interaction with table "
                       << input.table.get() << ", but only " << tables.size()
                       << " tables are given");
        surfaces_.push_back(surface);

        LookupTableId& table_id = model_table_ids[input.table.get()];
        if (!table_id)
        {
            table_id = build_tables.push_back(
                insert_table(tables[input.table.get()], data));
        }

        build_table_ids.push_back(table_id);
    }

    CELER_ENSURE(data);
    CELER_ENSURE(data.table_ids.size() == layer_map.size());

    data_ = ParamsDataStore<LookupTableInteractionData>{std::move(data)};
}

//---------------------------------------------------------------------------//
/*!
 * Execute model with host data.
 */
void LookupTableInteractionModel::step(CoreParams const& params,
                                       CoreStateHost& state) const
{
    launch_action(state,
                  make_surface_physics_executor(
                      params.ptr<MemSpace::native>(),
                      state.ptr(),
                      SurfacePhysicsOrder::interaction,
                      this->surface_model_id(),
                      SurfaceInteractionApplier{
                          LookupTableInteractor::Executor{data_.host_ref()}}));
}

//---------------------------------------------------------------------------//
/*!
 * Execute model with device data.
 */
#if !CELER_USE_DEVICE
void LookupTableInteractionModel::step(CoreParams const&,
                                       CoreStateDevice&) const
{
    CELER_NOT_CONFIGURED("CUDA OR HIP");
}
#endif

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
