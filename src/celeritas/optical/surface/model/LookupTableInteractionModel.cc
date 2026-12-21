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
#include "corecel/math/PdfUtils.hh"
#include "corecel/math/SoftEqual.hh"
#include "corecel/math/Turn.hh"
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
//! Whether a list of directions is for reflection or transmission
enum class Section
{
    reflection,
    transmission,
};

//! Get a human-readable label for the section
char const* to_cstring(Section section)
{
    return section == Section::reflection ? "reflection" : "transmission";
}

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

    // The first bound must not be above zero because the grid search requires
    // that the angle is not less than the first grid point
    double const lo = native_value_from(grid.min);
    double const hi = native_value_from(grid.max);
    double const quarter = native_value_from(Turn_t<double>{0.25});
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
 * All values must be finite. The polar angle is measured from the normal that
 * points into the incident medium: reflected directions have a polar angle in
 * [0, 0.25) turns and transmitted directions in (0.25, 0.5]. A reflection bin
 * must have a direction; a transmission bin may have none.
 */
void validate_directions(std::string const& label,
                         Section section,
                         size_type bin,
                         inp::SurfaceLookupTable::DirectionBin const& dirs)
{
    CELER_VALIDATE(section == Section::transmission || !dirs.empty(),
                   << "look-up table '" << label << "' has an empty "
                   << to_cstring(section) << " list in bin " << bin);
    for (auto const& dir : dirs)
    {
        double const azimuth = dir.azimuth.value();
        double const polar = dir.polar.value();
        CELER_VALIDATE(std::isfinite(azimuth) && std::isfinite(polar),
                       << "look-up table '" << label << "' has a nonfinite "
                       << to_cstring(section) << " direction (azimuth "
                       << azimuth << " turns, polar angle " << polar
                       << " turns) in bin " << bin);
        CELER_VALIDATE(std::isfinite(dir.weight) && dir.weight > 0,
                       << "look-up table '" << label << "' has a "
                       << to_cstring(section) << " direction weight "
                       << dir.weight << " in bin " << bin
                       << " that is not positive and finite");
        if (section == Section::transmission)
        {
            CELER_VALIDATE(0.25 < polar && polar <= 0.5,
                           << "look-up table '" << label
                           << "' has a transmission polar angle " << polar
                           << " turns in bin " << bin
                           << " outside the range (0.25, 0.5]");
        }
        else
        {
            CELER_VALIDATE(0 <= polar && polar < 0.25,
                           << "look-up table '" << label
                           << "' has a reflection polar angle " << polar
                           << " turns in bin " << bin
                           << " outside the range [0, 0.25)");
        }
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert the normalized cumulative weights of a bin unless they are all equal.
 *
 * The cumulative sum is normalized so that the last entry is exactly one and
 * a uniform sample is always below it.
 */
ItemRange<real_type> insert_cdf(
    inp::SurfaceLookupTable::DirectionBin const& dirs,
    HostVal<LookupTableInteractionData>& data)
{
    auto is_uniform = std::all_of(dirs.begin(), dirs.end(), [&](auto const& d) {
        return d.weight == dirs.front().weight;
    });
    if (is_uniform)
    {
        return {};
    }
    std::vector<real_type> cdf;
    cdf.reserve(dirs.size());
    double sum = 0;
    for (auto const& dir : dirs)
    {
        sum += dir.weight;
        cdf.push_back(static_cast<real_type>(sum));
    }
    normalize_cdf(make_span(cdf));
    return CollectionBuilder{&data.reals}.insert_back(cdf.begin(), cdf.end());
}

//---------------------------------------------------------------------------//
/*!
 * Insert the lists of directions for each bin of a table.
 */
ItemRange<LookupTableList> insert_lists(
    std::string const& label,
    Section section,
    std::vector<inp::SurfaceLookupTable::DirectionBin> const& bins,
    HostVal<LookupTableInteractionData>& data)
{
    auto build_lists = CollectionBuilder{&data.lists};
    auto build_directions = CollectionBuilder{&data.directions};

    std::vector<LookupTableList> lists;
    lists.reserve(bins.size());
    for (auto i : range(bins.size()))
    {
        validate_directions(label, section, i, bins[i]);

        // Device directions are single precision
        std::vector<LookupTableDirection> dirs;
        dirs.reserve(bins[i].size());
        for (auto const& dir : bins[i])
        {
            dirs.push_back({dir.azimuth.value(), dir.polar.value()});
        }
        LookupTableList list;
        list.directions
            = build_directions.insert_back(dirs.begin(), dirs.end());
        list.cdf = insert_cdf(bins[i], data);
        lists.push_back(list);
    }
    return build_lists.insert_back(lists.begin(), lists.end());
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
    record.reflection = insert_lists(
        table.label, Section::reflection, table.reflection, data);
    if (!table.transmission.empty())
    {
        record.transmission = insert_lists(
            table.label, Section::transmission, table.transmission, data);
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
        // The table ID is validated with the surface physics input
        CELER_EXPECT(input.table && input.table.get() < tables.size());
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
