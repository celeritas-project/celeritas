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
    using MultisetDirection = inp::SurfaceLookupTable::MultisetDirection;
    using VecTable = LookupTableInteractionModel::VecTable;
    using LayerMap = std::map<PhysSurfaceId, inp::LookupTableInteraction>;

    //! Whether a table has transmission data
    enum class Transmission
    {
        absent,
        present,
    };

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
    static inp::SurfaceLookupTable make_table(
        Transmission transmission = Transmission::present)
    {
        inp::SurfaceLookupTable table;
        table.label = "test_table";
        set_grid(table, 0, 0.25, 3);
        table.reflectivity = {0.3, 0.6};
        // Polar angles in turns: reflected below 0.25, transmitted above
        table.reflection = {
            MultisetDirection{{Turn_t<float>{0.f}, Turn_t<float>{0.08f}}},
            MultisetDirection{{Turn_t<float>{0.f}, Turn_t<float>{0.1f}},
                              {Turn_t<float>{0.25f}, Turn_t<float>{0.11f}}}};
        if (transmission == Transmission::present)
        {
            table.transmission = {
                MultisetDirection{{Turn_t<float>{0.f}, Turn_t<float>{0.4f}}},
                MultisetDirection{{Turn_t<float>{0.f}, Turn_t<float>{0.45f}}}};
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
    VecTable tables{make_table(), unused, make_table(Transmission::absent)};

    auto layers = make_layers(0);
    inp::LookupTableInteraction other;
    other.table = LookupTableId{2};
    layers.emplace(PhysSurfaceId{5}, other);

    LookupTableInteractionModel model(SurfaceModelId{0}, layers, tables);
    EXPECT_EQ(3, model.get_surfaces().size());
    EXPECT_EQ(std::string{"lookup-table-interaction"}, model.label());
}

//---------------------------------------------------------------------------//
TEST_F(LookupTableInteractionModelTest, valid)
{
    EXPECT_EQ("", build_error({make_table()}));
    EXPECT_EQ("", build_error({make_table(Transmission::absent)}));

    // A transmission bin without directions is valid where every photon is
    // reflected, but a reflection bin without directions is not
    auto table = make_table();
    table.transmission[1].clear();
    table.reflectivity[1] = 1;
    EXPECT_EQ("", build_error({table}));
    table.reflection[0].clear();
    auto const msg = build_error({table});
    expect_message(msg, "no reflected direction in bin 0");
    expect_message(msg, "'test_table'");
}

//---------------------------------------------------------------------------//
// Each surface gets its own table with its reflectivity and directions
TEST_F(LookupTableInteractionModelTest, surface_table_map)
{
    // Table 0: two bins; table 1: three bins, no transmission, distinct
    // reflection directions
    auto big = make_table(Transmission::absent);
    set_grid(big, 0, 0.25, 4);
    big.reflection
        = {MultisetDirection{{Turn_t<float>{0.f}, Turn_t<float>{0.05f}}},
           MultisetDirection{{Turn_t<float>{0.f}, Turn_t<float>{0.1f}}},
           MultisetDirection{{Turn_t<float>{0.f}, Turn_t<float>{0.15f}}}};
    big.reflectivity = {0.125, 0.25, 0.5};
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
    ASSERT_EQ(3, data.table_ids.size());
    auto const surf_table
        = [&](size_type i) { return data.table_ids[SubModelId{i}]; };
    EXPECT_EQ(surf_table(0), surf_table(2));
    EXPECT_NE(surf_table(0), surf_table(1));

    // Surface 0 (big table): three bins, first direction from the big table,
    // no transmission
    auto const& big_record = data.tables[surf_table(0)];
    EXPECT_EQ(3, big_record.reflection.size());
    EXPECT_TRUE(big_record.transmission.empty());
    EXPECT_FLOAT_EQ(
        0.05f,
        data.directions[data.bins[big_record.reflection][0]][0].polar.value());
    // Surface 3 (small table): two bins with transmission
    auto const& small_record = data.tables[surf_table(1)];
    EXPECT_EQ(2, small_record.reflection.size());
    EXPECT_EQ(2, small_record.transmission.size());
    EXPECT_FLOAT_EQ(
        0.08f,
        data.directions[data.bins[small_record.reflection][0]][0].polar.value());

    // Reflectivity of each bin (values exact in single precision too)
    ASSERT_EQ(3, big_record.reflectivity.size());
    EXPECT_REAL_EQ(0.125, data.reals[big_record.reflectivity][0]);
    EXPECT_REAL_EQ(0.5, data.reals[big_record.reflectivity][2]);
    ASSERT_EQ(2, small_record.reflectivity.size());
    EXPECT_REAL_EQ(static_cast<real_type>(0.6),
                   data.reals[small_record.reflectivity][1]);
}

//---------------------------------------------------------------------------//
// Incident angular bins
TEST_F(LookupTableInteractionModelTest, invalid_grid)
{
    expect_table_error("inconsistent or missing data", [](auto& t) {
        t.reflection.clear();
        t.transmission.clear();
        set_grid(t, 0, 0.25, 1);
    });
    expect_table_error("inconsistent or missing data",
                       [](auto& t) { set_grid(t, 0.25, 0, 3); });
    expect_table_error("inconsistent or missing data",
                       [](auto& t) { set_grid(t, 0, 0.25, 4); });
    expect_table_error("span zero to a quarter turn",
                       [](auto& t) { set_grid(t, 0.1, 0.25, 3); });
    expect_table_error("span zero to a quarter turn",
                       [](auto& t) { set_grid(t, 0, 0.2, 3); });
    // A last bound that is only close to a quarter turn is not accepted
    expect_table_error("span zero to a quarter turn",
                       [](auto& t) { set_grid(t, 0, 0.2500001, 3); });
    // The first bound must be exactly zero, not just close to it
    expect_table_error("span zero to a quarter turn",
                       [](auto& t) { set_grid(t, 1e-12, 0.25, 3); });
}

//---------------------------------------------------------------------------//
// Azimuth and polar angle of the directions
TEST_F(LookupTableInteractionModelTest, invalid_directions)
{
    constexpr float inf = std::numeric_limits<float>::infinity();

    expect_table_error("nonfinite azimuth in bin 1", [](auto& t) {
        t.reflection[1][1].azimuth = Turn_t<float>{nan};
    });
    expect_table_error(
        "polar angle inf turns in bin 0, outside [0, 0.25)",
        [](auto& t) { t.reflection[0][0].polar = Turn_t<float>{inf}; });
    expect_table_error("nonfinite azimuth in bin 1", [](auto& t) {
        t.transmission[1][0].azimuth = Turn_t<float>{-inf};
    });
    expect_table_error(
        "polar angle nan turns in bin 0, outside (0.25",
        [](auto& t) { t.transmission[0][0].polar = Turn_t<float>{nan}; });

    // Reflected directions must stay in the incident medium
    expect_table_error(
        "polar angle -0.1 turns in bin 1, outside [0, 0.25)",
        [](auto& t) { t.reflection[1][1].polar = Turn_t<float>{-0.1f}; });
    expect_table_error(
        "polar angle 0.4 turns in bin 0, outside [0, 0.25)",
        [](auto& t) { t.reflection[0][0].polar = Turn_t<float>{0.4f}; });
    // A direction in the surface plane belongs to neither medium
    expect_table_error(
        "polar angle 0.25 turns in bin 0, outside [0, 0.25)",
        [](auto& t) { t.reflection[0][0].polar = Turn_t<float>{0.25f}; });

    // Transmitted directions must enter the next medium
    expect_table_error(
        "polar angle 0 turns in bin 0, outside (0.25",
        [](auto& t) { t.transmission[0][0].polar = Turn_t<float>{0.f}; });
    expect_table_error(
        "polar angle 0.25 turns in bin 1, outside (0.25",
        [](auto& t) { t.transmission[1][0].polar = Turn_t<float>{0.25f}; });
    expect_table_error(
        "polar angle 0.6 turns in bin 1, outside (0.25",
        [](auto& t) { t.transmission[1][0].polar = Turn_t<float>{0.6f}; });
}

//---------------------------------------------------------------------------//
// Reflection and transmission data
TEST_F(LookupTableInteractionModelTest, invalid_data)
{
    expect_table_error("inconsistent or missing data",
                       [](auto& t) { t.reflection.pop_back(); });
    expect_table_error("inconsistent or missing data",
                       [](auto& t) { t.transmission.pop_back(); });
    expect_table_error("inconsistent or missing data",
                       [](auto& t) { t.reflectivity.pop_back(); });
    expect_table_error("reflectivity 1.5 in bin 1",
                       [](auto& t) { t.reflectivity[1] = 1.5; });
    expect_table_error("reflectivity -0.5 in bin 0",
                       [](auto& t) { t.reflectivity[0] = -0.5; });
    // A photon that is not reflected would have no direction
    expect_table_error(
        "no transmitted direction in bin 1 but reflectivity 0.6",
        [](auto& t) { t.transmission[1].clear(); });
}

//---------------------------------------------------------------------------//
// Each surface must refer to a table
TEST_F(LookupTableInteractionModelTest, invalid_table_id)
{
    LayerMap const null_table{{PhysSurfaceId{0}, {}}};
    auto msg = build_error({make_table()}, null_table);
    expect_message(msg, "physics surface 0");
    expect_message(msg, "without a table");

    msg = build_error({make_table()}, make_layers(1));
    expect_message(msg, "physics surface 0");
    expect_message(msg, "with table 1, but only 1 tables are given");
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
