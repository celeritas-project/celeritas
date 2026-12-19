//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/LookupTableInteractionModel.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/optical/surface/model/LookupTableInteractionModel.hh"

#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "corecel/Assert.hh"
#include "celeritas/Constants.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace optical
{
namespace test
{
//---------------------------------------------------------------------------//

class LookupTableInteractionModelTest : public ::celeritas::test::Test
{
  protected:
    using DirectionBin = inp::SurfaceLookupTable::DirectionBin;
    using VecTable = LookupTableInteractionModel::VecTable;
    using LayerMap = std::map<PhysSurfaceId, inp::LookupTableInteraction>;

    //! Invalid direction value
    static constexpr float nan = std::numeric_limits<float>::quiet_NaN();

    //! Set the incidence angle grid (bounds in turns, number of points)
    static void set_grid(
        inp::SurfaceLookupTable& table, double lo, double hi, size_type n)
    {
        table.incident_polar_grid.min = Turn_t<double>{lo};
        table.incident_polar_grid.max = Turn_t<double>{hi};
        table.incident_polar_grid.num = n;
    }

    //! Build a valid table with two bins, optionally with transmission
    static inp::SurfaceLookupTable make_table(bool transmission = true)
    {
        inp::SurfaceLookupTable table;
        table.label = "test_table";
        set_grid(table, 0, 0.25, 3);
        // Polar angles in turns: reflected below 0.25, transmitted above
        table.reflection
            = {DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.08f}}},
               DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.1f}},
                            {Turn_t<float>{0.25f}, Turn_t<float>{0.11f}}}};
        if (transmission)
        {
            table.transmission
                = {DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.4f}}},
                   DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.45f}}}};
        }
        return table;
    }

    //! Surfaces 0 and 3 use the given table
    static LayerMap make_layers(unsigned int table = 0)
    {
        inp::LookupTableInteraction input;
        input.table = LookupTableId{table};
        return {{PhysSurfaceId{0}, input}, {PhysSurfaceId{3}, input}};
    }

    //! Construct the model and return the error message (empty if none)
    static std::string build_error(VecTable const& tables,
                                   LayerMap const& layers = make_layers())
    {
        try
        {
            LookupTableInteractionModel model(
                SurfaceModelId{0}, layers, tables);
        }
        catch (RuntimeError const& e)
        {
            return e.details().what;
        }
        return {};
    }

    //! Check that the message contains the substring (and the table label)
    static void expect_message(std::string const& msg, std::string const& sub)
    {
        EXPECT_NE(std::string::npos, msg.find(sub)) << msg;
    }

    //! Expect an error from a table that the given function has changed
    template<class F>
    static void expect_table_error(std::string const& sub, F&& modify)
    {
        auto table = make_table();
        modify(table);
        auto const msg = build_error({table});
        expect_message(msg, "'test_table'");
        expect_message(msg, sub);
    }
};

//---------------------------------------------------------------------------//
// Surfaces sharing a table construct a model, and unused tables are ignored
TEST_F(LookupTableInteractionModelTest, shared_tables)
{
    // The table that is not used by any surface is invalid
    auto unused = make_table();
    unused.incident_polar_grid = {};
    VecTable tables{make_table(), unused, make_table(false)};

    auto layers = make_layers(0);
    inp::LookupTableInteraction other;
    other.table = LookupTableId{2};
    layers.emplace(PhysSurfaceId{5}, other);

    LookupTableInteractionModel model(SurfaceModelId{0}, layers, tables);
    EXPECT_EQ(3, model.get_surfaces().size());
    EXPECT_EQ(std::string{"interaction-lookup-table"}, model.label());
}

//---------------------------------------------------------------------------//
TEST_F(LookupTableInteractionModelTest, valid)
{
    EXPECT_EQ("", build_error({make_table()}));
    EXPECT_EQ("", build_error({make_table(false)}));

    // A transmission bin without directions is valid (a bin that never
    // transmits), but a reflection bin without directions is not
    auto table = make_table();
    table.transmission[1].clear();
    EXPECT_EQ("", build_error({table}));
    table.reflection[0].clear();
    auto const msg = build_error({table});
    expect_message(msg, "empty reflection list in bin 0");
    expect_message(msg, "'test_table'");
}

//---------------------------------------------------------------------------//
// Each surface gets its own table, and the incidence angle grid is converted
// from turns to radians
TEST_F(LookupTableInteractionModelTest, surface_table_map)
{
    // Table 0: two bins; table 1: three bins, no transmission, distinct
    // reflection directions
    auto big = make_table(false);
    set_grid(big, 0, 0.25, 4);
    big.reflection = {DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.05f}}},
                      DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.1f}}},
                      DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.15f}}}};
    VecTable tables{make_table(), big};

    // Surface 0 uses table 1, surface 3 uses table 0, surface 5 table 1
    inp::LookupTableInteraction first;
    first.table = LookupTableId{1};
    inp::LookupTableInteraction second;
    second.table = LookupTableId{0};
    LayerMap layers{{PhysSurfaceId{0}, first},
                    {PhysSurfaceId{3}, second},
                    {PhysSurfaceId{5}, first}};
    LookupTableInteractionModel model(SurfaceModelId{0}, layers, tables);

    ASSERT_EQ(3, model.get_surfaces().size());
    EXPECT_EQ(PhysSurfaceId{0}, model.get_surfaces()[0]);
    EXPECT_EQ(PhysSurfaceId{3}, model.get_surfaces()[1]);
    EXPECT_EQ(PhysSurfaceId{5}, model.get_surfaces()[2]);

    auto const& data = model.host_ref();
    // Tables are stored once, in the order they are first used
    ASSERT_EQ(2, data.tables.size());
    ASSERT_EQ(3, data.surfaces.size());
    auto const surf_table
        = [&](size_type i) { return data.surfaces[SubModelId{i}]; };
    EXPECT_EQ(surf_table(0), surf_table(2));
    EXPECT_NE(surf_table(0), surf_table(1));

    // Surface 0 (big table): three bins, four grid points, first direction
    // from the big table, no transmission
    auto const& big_record = data.tables[surf_table(0)];
    EXPECT_EQ(4, big_record.incident_polar.size);
    EXPECT_EQ(3, big_record.reflection.size());
    EXPECT_TRUE(big_record.transmission.empty());
    EXPECT_FLOAT_EQ(
        0.05f,
        data.directions[data.lists[big_record.reflection][0].directions][0][1]);
    // Surface 3 (small table): two bins with transmission
    auto const& small_record = data.tables[surf_table(1)];
    EXPECT_EQ(3, small_record.incident_polar.size);
    EXPECT_EQ(2, small_record.reflection.size());
    EXPECT_EQ(2, small_record.transmission.size());
    EXPECT_FLOAT_EQ(
        0.08f,
        data.directions[data.lists[small_record.reflection][0].directions][0][1]);

    // The grid bounds in turns (0 to 0.25) are stored in radians
    for (auto const& record : {big_record, small_record})
    {
        EXPECT_EQ(0, record.incident_polar.front);
        EXPECT_SOFT_EQ(constants::pi / 2, record.incident_polar.back);
    }
    EXPECT_SOFT_EQ(constants::pi / 6, big_record.incident_polar.delta);
    EXPECT_SOFT_EQ(constants::pi / 4, small_record.incident_polar.delta);
}

//---------------------------------------------------------------------------//
// Incidence angle grid
TEST_F(LookupTableInteractionModelTest, invalid_grid)
{
    expect_table_error("at least one incidence angle bin", [](auto& t) {
        t.reflection.clear();
        t.transmission.clear();
        set_grid(t, 0, 0.25, 1);
    });
    expect_table_error("at least one incidence angle bin",
                       [](auto& t) { set_grid(t, 0.25, 0, 3); });
    expect_table_error("incidence angle bins",
                       [](auto& t) { set_grid(t, 0, 0.25, 4); });
    expect_table_error("from 0 to pi/2",
                       [](auto& t) { set_grid(t, 0.1, 0.25, 3); });
    expect_table_error("from 0 to pi/2",
                       [](auto& t) { set_grid(t, 0, 0.2, 3); });
    // The first bound must not be above zero, even by a little
    expect_table_error("from 0 to pi/2",
                       [](auto& t) { set_grid(t, 1e-12, 0.25, 3); });
    // Bins may extend beyond the range, as for the LBNL tables
    auto table = make_table();
    set_grid(table, -0.25 / 90, 0.25 + 0.25 / 90, 3);
    EXPECT_EQ("", build_error({table}));
}

//---------------------------------------------------------------------------//
// Azimuth and polar angle of the directions
TEST_F(LookupTableInteractionModelTest, invalid_directions)
{
    constexpr float inf = std::numeric_limits<float>::infinity();

    expect_table_error("nonfinite reflection direction", [](auto& t) {
        t.reflection[1][1].azimuth = Turn_t<float>{nan};
    });
    expect_table_error("nonfinite reflection direction", [](auto& t) {
        t.reflection[0][0].polar = Turn_t<float>{inf};
    });
    expect_table_error("nonfinite transmission direction", [](auto& t) {
        t.transmission[1][0].azimuth = Turn_t<float>{-inf};
    });
    expect_table_error("nonfinite transmission direction", [](auto& t) {
        t.transmission[0][0].polar = Turn_t<float>{nan};
    });

    // Reflected directions must stay in the incident medium
    expect_table_error(
        "reflection polar angle -0.1 turns in bin 1",
        [](auto& t) { t.reflection[1][1].polar = Turn_t<float>{-0.1f}; });
    expect_table_error(
        "reflection polar angle 0.4 turns in bin 0",
        [](auto& t) { t.reflection[0][0].polar = Turn_t<float>{0.4f}; });
    // A direction in the surface plane belongs to neither medium
    expect_table_error(
        "reflection polar angle 0.25 turns in bin 0",
        [](auto& t) { t.reflection[0][0].polar = Turn_t<float>{0.25f}; });

    // Transmitted directions must enter the next medium
    expect_table_error(
        "transmission polar angle 0 turns in bin 0",
        [](auto& t) { t.transmission[0][0].polar = Turn_t<float>{0.f}; });
    expect_table_error(
        "transmission polar angle 0.25 turns in bin 1",
        [](auto& t) { t.transmission[1][0].polar = Turn_t<float>{0.25f}; });
    expect_table_error(
        "transmission polar angle 0.6 turns in bin 1",
        [](auto& t) { t.transmission[1][0].polar = Turn_t<float>{0.6f}; });

    // Weights must be positive and finite
    expect_table_error("reflection direction weight 0 in bin 1",
                       [](auto& t) { t.reflection[1][1].weight = 0.f; });
    expect_table_error("reflection direction weight -1 in bin 0",
                       [](auto& t) { t.reflection[0][0].weight = -1.f; });
    expect_table_error("transmission direction weight nan in bin 0",
                       [](auto& t) { t.transmission[0][0].weight = nan; });
    expect_table_error("reflection direction weight inf in bin 0", [](auto& t) {
        t.reflection[0][0].weight = std::numeric_limits<float>::infinity();
    });
}

//---------------------------------------------------------------------------//
// Cumulative distributions are stored only for lists with unequal weights
TEST_F(LookupTableInteractionModelTest, weights)
{
    auto build_model = [](inp::SurfaceLookupTable const& table) {
        return LookupTableInteractionModel(
            SurfaceModelId{0}, make_layers(), {table});
    };
    auto count_weighted = [](LookupTableInteractionModel const& model) {
        auto const& ref = model.host_ref();
        size_type result = 0;
        for (auto i : range(ref.lists.size()))
        {
            result += !ref.lists[ItemId<LookupTableList>{i}].cdf.empty();
        }
        return result;
    };

    // Equal weights, including different values that are equal
    EXPECT_EQ(0, count_weighted(build_model(make_table())));
    {
        auto table = make_table();
        table.reflection[1][0].weight = 3.f;
        table.reflection[1][1].weight = 3.f;
        EXPECT_EQ(0, count_weighted(build_model(table)));
    }

    // One bin with weights 1 and 3: cumulative distribution 1/4, 1
    auto table = make_table();
    table.reflection[1][1].weight = 3.f;
    auto model = build_model(table);
    EXPECT_EQ(1, count_weighted(model));
    auto const& ref = model.host_ref();
    for (auto i : range(ref.lists.size()))
    {
        auto const cdf_range = ref.lists[ItemId<LookupTableList>{i}].cdf;
        if (cdf_range.empty())
        {
            continue;
        }
        auto const cdf = ref.reals[cdf_range];
        ASSERT_EQ(2, cdf.size());
        EXPECT_DOUBLE_EQ(0.25, cdf[0]);
        EXPECT_EQ(real_type{1}, static_cast<real_type>(cdf[1]));
    }
}

//---------------------------------------------------------------------------//
// Reflection and transmission data
TEST_F(LookupTableInteractionModelTest, invalid_data)
{
    expect_table_error("reflection bins",
                       [](auto& t) { t.reflection.pop_back(); });
    expect_table_error("transmission bins",
                       [](auto& t) { t.transmission.pop_back(); });
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
