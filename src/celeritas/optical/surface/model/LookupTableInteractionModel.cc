//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/LookupTableInteractionModel.cc
//---------------------------------------------------------------------------//
#include "LookupTableInteractionModel.hh"

#include <algorithm>
#include <cmath>

#include "corecel/cont/Range.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/math/SoftEqual.hh"
#include "celeritas/Constants.hh"
#include "celeritas/optical/CoreParams.hh"
#include "celeritas/optical/CoreState.hh"
#include "celeritas/optical/action/ActionLauncher.hh"
#include "celeritas/optical/action/TrackSlotExecutor.hh"

#include "LookupTableInteractor.hh"
#include "SurfaceInteractionApplier.hh"

namespace celeritas
{
namespace optical
{
namespace
{
//---------------------------------------------------------------------------//
/*!
 * Check the incidence angle grid of a table and convert it to radians.
 */
UniformGridData validate_grid(inp::SurfaceLookupTable const& table)
{
    auto const& grid = table.incident_polar_grid;
    CELER_VALIDATE(grid,
                   << "look-up table '" << table.label
                   << "' needs at least one incidence angle bin with "
                      "increasing bounds");
    CELER_VALIDATE(grid.num == table.reflection.size() + 1,
                   << "look-up table '" << table.label << "' has "
                   << table.reflection.size() << " reflection bins but "
                   << grid.num - 1 << " incidence angle bins");

    // The first bound must be exactly zero because the grid search requires
    // that the angle is not less than the first grid point
    double const lo = native_value_from(grid.min);
    double const hi = native_value_from(grid.max);
    CELER_VALIDATE(lo == 0 && soft_equal(double{constants::pi} / 2, hi),
                   << "look-up table '" << table.label
                   << "' incidence angles must span the range from 0 to pi/2");
    return UniformGridData::from_bounds({lo, hi}, grid.num);
}

//---------------------------------------------------------------------------//
/*!
 * Check a table that is used by a surface.
 */
void validate_table(inp::SurfaceLookupTable const& table)
{
    CELER_VALIDATE(table.transmission.empty()
                       || table.transmission.size() == table.reflection.size(),
                   << "look-up table '" << table.label << "' has "
                   << table.transmission.size() << " transmission bins for "
                   << table.reflection.size() << " reflection bins");
}

//---------------------------------------------------------------------------//
/*!
 * Check the directions of one bin.
 *
 * All values must be finite, and the cosine must be in [-1, 1]. The polar
 * angle is measured from the normal that points into the incident medium:
 * reflected directions have a positive cosine and transmitted directions a
 * negative one. A bin may have no directions.
 */
void validate_directions(std::string const& label,
                         char const* name,
                         bool is_transmission,
                         size_type bin,
                         inp::SurfaceLookupTable::DirectionBin const& dirs)
{
    for (auto const& dir : dirs)
    {
        double const azimuth = dir.azimuth.value();
        double const cos_polar = dir.cos_polar;
        CELER_VALIDATE(std::isfinite(azimuth) && std::isfinite(cos_polar),
                       << "look-up table '" << label << "' has a nonfinite "
                       << name << " direction (azimuth " << azimuth
                       << " turns, cosine " << cos_polar << ") in bin " << bin);
        if (is_transmission)
        {
            CELER_VALIDATE(-1 <= cos_polar && cos_polar < 0,
                           << "look-up table '" << label
                           << "' has a transmission polar cosine " << cos_polar
                           << " in bin " << bin
                           << " outside the range [-1, 0)");
        }
        else
        {
            CELER_VALIDATE(0 < cos_polar && cos_polar <= 1,
                           << "look-up table '" << label
                           << "' has a reflection polar cosine " << cos_polar
                           << " in bin " << bin << " outside the range (0, 1]");
        }
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert the blocks of directions for each bin of a table.
 *
 * Consecutive identical blocks are stored once.
 */
ItemRange<ItemRange<LookupTableDirection>> insert_blocks(
    std::string const& label,
    char const* name,
    bool is_transmission,
    std::vector<inp::SurfaceLookupTable::DirectionBin> const& bins,
    HostVal<LookupTableInteractionData>& data)
{
    auto build_blocks = CollectionBuilder{&data.blocks};
    auto build_directions = CollectionBuilder{&data.directions};

    std::vector<ItemRange<LookupTableDirection>> ranges;
    ranges.reserve(bins.size());
    for (auto i : range(bins.size()))
    {
        validate_directions(label, name, is_transmission, i, bins[i]);
        if (i > 0
            && std::equal(bins[i].begin(),
                          bins[i].end(),
                          bins[i - 1].begin(),
                          bins[i - 1].end(),
                          [](auto const& a, auto const& b) {
                              return a.azimuth.value() == b.azimuth.value()
                                     && a.cos_polar == b.cos_polar;
                          }))
        {
            ranges.push_back(ranges.back());
        }
        else
        {
            // Device directions are single precision
            std::vector<LookupTableDirection> dirs;
            dirs.reserve(bins[i].size());
            for (auto const& dir : bins[i])
            {
                dirs.push_back({dir.azimuth.value(), dir.cos_polar});
            }
            ranges.push_back(
                build_directions.insert_back(dirs.begin(), dirs.end()));
        }
    }
    return build_blocks.insert_back(ranges.begin(), ranges.end());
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
    record.incident_polar = validate_grid(table);
    record.reflection = insert_blocks(
        table.label, "reflection", false, table.reflection, data);
    if (!table.transmission.empty())
    {
        record.transmission = insert_blocks(
            table.label, "transmission", true, table.transmission, data);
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
    : SurfaceModel(id, "interaction-lookup-table")
{
    HostVal<LookupTableInteractionData> data;
    auto build_surfaces = CollectionBuilder{&data.surfaces};
    auto build_tables = CollectionBuilder{&data.tables};

    // Tables are only copied if a surface uses them: map the input table
    // index to the model's table ID
    std::vector<LookupTableId> table_ids(tables.size());

    surfaces_.reserve(layer_map.size());
    for (auto const& [surface, input] : layer_map)
    {
        CELER_VALIDATE(input.table && input.table.get() < tables.size(),
                       << "surface " << surface.get()
                       << " has an invalid look-up table ID");
        surfaces_.push_back(surface);

        LookupTableId& table_id = table_ids[input.table.get()];
        if (!table_id)
        {
            table_id = build_tables.push_back(
                insert_table(tables[input.table.get()], data));
        }

        build_surfaces.push_back(table_id);
    }

    CELER_ENSURE(data);
    CELER_ENSURE(data.surfaces.size() == layer_map.size());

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
