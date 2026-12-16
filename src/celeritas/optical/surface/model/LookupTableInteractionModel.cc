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
#include "celeritas/grid/NonuniformGridBuilder.hh"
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
    CELER_VALIDATE(grid.num == table.reflectivity.size() + 1,
                   << "look-up table '" << table.label << "' has "
                   << table.reflectivity.size() << " reflectivities but "
                   << grid.num - 1 << " incidence angle bins");

    // The first bound must not be above zero because the grid search requires
    // that the angle is not less than the first grid point
    double const lo = native_value_from(grid.min);
    double const hi = native_value_from(grid.max);
    double const quarter = double{constants::pi} / 2;
    CELER_VALIDATE(lo <= 0 && (hi >= quarter || soft_equal(quarter, hi)),
                   << "look-up table '" << table.label
                   << "' incidence angles must cover the range from 0 to "
                      "pi/2");
    return UniformGridData::from_bounds({lo, hi}, grid.num);
}

//---------------------------------------------------------------------------//
/*!
 * Check a table that is used by a surface.
 */
void validate_table(inp::SurfaceLookupTable const& table)
{
    CELER_VALIDATE(table.reflection.size() == table.reflectivity.size(),
                   << "look-up table '" << table.label << "' has "
                   << table.reflection.size() << " reflection bins for "
                   << table.reflectivity.size() << " reflectivities");
    CELER_VALIDATE(table.transmission.empty()
                       || table.transmission.size()
                              == table.reflectivity.size(),
                   << "look-up table '" << table.label << "' has "
                   << table.transmission.size() << " transmission bins for "
                   << table.reflectivity.size() << " reflectivities");
    CELER_VALIDATE(std::all_of(table.reflectivity.begin(),
                               table.reflectivity.end(),
                               [](double r) { return 0 <= r && r <= 1; }),
                   << "look-up table '" << table.label
                   << "' has a reflectivity outside the unit interval");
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
        CELER_VALIDATE(std::isfinite(dir.weight) && dir.weight > 0,
                       << "look-up table '" << label << "' has a " << name
                       << " direction weight " << dir.weight << " in bin "
                       << bin << " that is not positive and finite");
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
 * Insert the normalized cumulative weights of a bin unless they are all equal.
 *
 * The last entry is exactly one so that a uniform sample is always below it.
 */
ItemRange<real_type> insert_cdf(
    inp::SurfaceLookupTable::DirectionBin const& dirs,
    HostVal<LookupTableInteractionData>& data)
{
    auto is_uniform = std::all_of(dirs.begin(), dirs.end(), [&](auto const& d) {
        return d.weight == dirs.front().weight;
    });
    if (dirs.empty() || is_uniform)
    {
        return {};
    }
    double total = 0;
    for (auto const& dir : dirs)
    {
        total += dir.weight;
    }
    std::vector<real_type> cdf;
    cdf.reserve(dirs.size());
    double sum = 0;
    for (auto const& dir : dirs)
    {
        sum += dir.weight;
        cdf.push_back(static_cast<real_type>(sum / total));
    }
    cdf.back() = 1;
    return CollectionBuilder{&data.reals}.insert_back(cdf.begin(), cdf.end());
}

//---------------------------------------------------------------------------//
/*!
 * Whether two bins have the same directions and weights.
 */
bool is_same_bin(inp::SurfaceLookupTable::DirectionBin const& a,
                 inp::SurfaceLookupTable::DirectionBin const& b)
{
    return std::equal(a.begin(),
                      a.end(),
                      b.begin(),
                      b.end(),
                      [](auto const& x, auto const& y) {
                          return x.azimuth.value() == y.azimuth.value()
                                 && x.cos_polar == y.cos_polar
                                 && x.weight == y.weight;
                      });
}

//---------------------------------------------------------------------------//
/*!
 * Insert the blocks of directions for each bin of a table.
 *
 * Consecutive identical blocks are stored once. The cumulative distribution
 * range of each block is appended to \c cdfs , in the order of the blocks.
 */
ItemRange<ItemRange<LookupTableDirection>> insert_blocks(
    std::string const& label,
    char const* name,
    bool is_transmission,
    std::vector<inp::SurfaceLookupTable::DirectionBin> const& bins,
    HostVal<LookupTableInteractionData>& data,
    std::vector<ItemRange<real_type>>& cdfs)
{
    auto build_blocks = CollectionBuilder{&data.blocks};
    auto build_directions = CollectionBuilder{&data.directions};

    std::vector<ItemRange<LookupTableDirection>> ranges;
    ranges.reserve(bins.size());
    for (auto i : range(bins.size()))
    {
        validate_directions(label, name, is_transmission, i, bins[i]);
        if (i > 0 && is_same_bin(bins[i], bins[i - 1]))
        {
            ranges.push_back(ranges.back());
            cdfs.push_back(cdfs.back());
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
            cdfs.push_back(insert_cdf(bins[i], data));
        }
    }
    return build_blocks.insert_back(ranges.begin(), ranges.end());
}

//---------------------------------------------------------------------------//
/*!
 * Validate and insert a table.
 */
LookupTableRecord insert_table(inp::SurfaceLookupTable const& table,
                               HostVal<LookupTableInteractionData>& data,
                               std::vector<ItemRange<real_type>>& cdfs)
{
    validate_table(table);

    LookupTableRecord record;
    record.incident_polar = validate_grid(table);
    auto build_reals = CollectionBuilder{&data.reals};
    record.reflectivity = build_reals.insert_back(table.reflectivity.begin(),
                                                  table.reflectivity.end());
    record.reflection = insert_blocks(
        table.label, "reflection", false, table.reflection, data, cdfs);
    if (!table.transmission.empty())
    {
        record.transmission = insert_blocks(
            table.label, "transmission", true, table.transmission, data, cdfs);
    }
    return record;
}

//---------------------------------------------------------------------------//
/*!
 * Insert the detection efficiency grid, if any, of a surface.
 */
NonuniformGridRecord insert_efficiency(
    inp::Grid const& grid, HostVal<LookupTableInteractionData>& data)
{
    if (!grid)
    {
        return {};
    }
    CELER_VALIDATE(std::all_of(grid.y.begin(),
                               grid.y.end(),
                               [](double y) { return 0 <= y && y <= 1; }),
                   << "efficiency grid values must be within the unit "
                      "interval [0, 1]");
    return NonuniformGridBuilder{&data.reals}(grid);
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
    // Cumulative distribution of each block, stored only if any is weighted
    std::vector<ItemRange<real_type>> cdfs;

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
                insert_table(tables[input.table.get()], data, cdfs));
        }

        LookupTableSurfaceRecord record;
        record.table = table_id;
        record.efficiency = insert_efficiency(input.efficiency, data);
        build_surfaces.push_back(record);
    }

    CELER_ASSERT(cdfs.size() == data.blocks.size());
    if (std::any_of(cdfs.begin(), cdfs.end(), [](auto const& r) {
            return !r.empty();
        }))
    {
        CollectionBuilder{&data.block_cdfs}.insert_back(cdfs.begin(),
                                                        cdfs.end());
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
