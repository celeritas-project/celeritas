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
        table.reflectivity = {0.25, 0.75};
        table.reflection = {DirectionBin{{Turn_t<float>{0.f}, 0.5f}},
                            DirectionBin{{Turn_t<float>{0.f}, 0.6f},
                                         {Turn_t<float>{0.25f}, 0.7f}}};
        if (transmission)
        {
            table.transmission = {DirectionBin{{Turn_t<float>{0.f}, -0.5f}},
                                  DirectionBin{{Turn_t<float>{0.f}, -0.6f}}};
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
    other.efficiency.x = {1e-9, 1e-3};
    other.efficiency.y = {0.5, 0.5};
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

    // Bins without directions are valid
    auto table = make_table();
    table.reflection[0].clear();
    table.transmission[1].clear();
    EXPECT_EQ("", build_error({table}));
}

//---------------------------------------------------------------------------//
// Table IDs must be valid and refer to an existing table
TEST_F(LookupTableInteractionModelTest, invalid_table_id)
{
    VecTable tables{make_table()};
    expect_message(build_error(tables, make_layers(1)),
                   "invalid look-up table");

    LayerMap layers{{PhysSurfaceId{0}, inp::LookupTableInteraction{}}};
    expect_message(build_error(tables, layers), "invalid look-up table");
}

//---------------------------------------------------------------------------//
// Incidence angle grid
TEST_F(LookupTableInteractionModelTest, invalid_grid)
{
    expect_table_error("at least one incidence angle bin", [](auto& t) {
        t.reflectivity.clear();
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
// Azimuth and polar cosine of the directions
TEST_F(LookupTableInteractionModelTest, invalid_directions)
{
    constexpr float inf = std::numeric_limits<float>::infinity();

    expect_table_error("nonfinite reflection direction", [](auto& t) {
        t.reflection[1][1].azimuth = Turn_t<float>{nan};
    });
    expect_table_error("nonfinite reflection direction",
                       [](auto& t) { t.reflection[0][0].cos_polar = inf; });
    expect_table_error("nonfinite transmission direction", [](auto& t) {
        t.transmission[1][0].azimuth = Turn_t<float>{-inf};
    });
    expect_table_error("nonfinite transmission direction",
                       [](auto& t) { t.transmission[0][0].cos_polar = nan; });

    // Reflected directions must stay in the incident medium
    expect_table_error("reflection polar cosine -0.5 in bin 1",
                       [](auto& t) { t.reflection[1][1].cos_polar = -0.5f; });
    expect_table_error("reflection polar cosine 1.5 in bin 0",
                       [](auto& t) { t.reflection[0][0].cos_polar = 1.5f; });
    expect_table_error("reflection polar cosine 0 in bin 0",
                       [](auto& t) { t.reflection[0][0].cos_polar = 0.f; });

    // Transmitted directions must enter the next medium
    expect_table_error("transmission polar cosine 1 in bin 0",
                       [](auto& t) { t.transmission[0][0].cos_polar = 1.f; });
    expect_table_error("transmission polar cosine 0 in bin 1",
                       [](auto& t) { t.transmission[1][0].cos_polar = 0.f; });
    expect_table_error("transmission polar cosine -1.5 in bin 1", [](auto& t) {
        t.transmission[1][0].cos_polar = -1.5f;
    });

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
// Cumulative distributions are stored only for bins with unequal weights
TEST_F(LookupTableInteractionModelTest, weights)
{
    auto build_model = [](inp::SurfaceLookupTable const& table) {
        return LookupTableInteractionModel(
            SurfaceModelId{0}, make_layers(), {table});
    };

    // Equal weights, including different values that are equal
    {
        auto model = build_model(make_table());
        EXPECT_TRUE(model.host_ref().block_cdfs.empty());
    }
    {
        auto table = make_table();
        table.reflection[1][0].weight = 3.f;
        table.reflection[1][1].weight = 3.f;
        auto model = build_model(table);
        EXPECT_TRUE(model.host_ref().block_cdfs.empty());
    }

    // One bin with weights 1 and 3: cumulative distribution 1/4, 1
    auto table = make_table();
    table.reflection[1][1].weight = 3.f;
    auto model = build_model(table);
    auto const& ref = model.host_ref();
    ASSERT_EQ(ref.blocks.size(), ref.block_cdfs.size());
    size_type num_weighted = 0;
    for (size_type i = 0; i < ref.block_cdfs.size(); ++i)
    {
        auto const cdf_range = ref.block_cdfs[ItemId<ItemRange<real_type>>{i}];
        if (cdf_range.empty())
        {
            continue;
        }
        ++num_weighted;
        auto const cdf = ref.reals[cdf_range];
        ASSERT_EQ(2, cdf.size());
        EXPECT_DOUBLE_EQ(0.25, cdf[0]);
        EXPECT_EQ(1.0, cdf[1]);
    }
    EXPECT_EQ(1, num_weighted);
}

//---------------------------------------------------------------------------//
// Reflection, transmission, and reflectivity data
TEST_F(LookupTableInteractionModelTest, invalid_data)
{
    expect_table_error("reflection bins",
                       [](auto& t) { t.reflection.pop_back(); });
    expect_table_error("transmission bins",
                       [](auto& t) { t.transmission.pop_back(); });
    expect_table_error("unit interval",
                       [](auto& t) { t.reflectivity[1] = 1.5; });
    expect_table_error("unit interval",
                       [](auto& t) { t.reflectivity[0] = -0.1; });
}

//---------------------------------------------------------------------------//
// Efficiency must be a probability
TEST_F(LookupTableInteractionModelTest, invalid_efficiency)
{
    auto layers = make_layers();
    layers.begin()->second.efficiency.x = {1e-9, 1e-3};
    layers.begin()->second.efficiency.y = {0.5, 1.5};
    expect_message(build_error({make_table()}, layers), "unit interval");
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
