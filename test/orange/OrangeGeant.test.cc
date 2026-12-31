//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/OrangeGeant.test.cc
//---------------------------------------------------------------------------//
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "corecel/Config.hh"

#include "corecel/OpaqueIdUtils.hh"
#include "corecel/ScopedLogStorer.hh"
#include "corecel/StringSimplifier.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Range.hh"
#include "corecel/io/Logger.hh"
#include "corecel/io/StreamUtils.hh"
#include "corecel/io/StringUtils.hh"
#include "geocel/GenericGeoParameterizedTest.hh"
#include "geocel/GeoTests.hh"
#include "geocel/Types.hh"
#include "geocel/UnitUtils.hh"
#include "geocel/VolumeParams.hh"
#include "geocel/rasterize/SafetyImager.hh"
#include "orange/Debug.hh"
#include "orange/OrangeTypes.hh"

#include "OrangeTestBase.hh"
#include "TestMacros.hh"
#include "celeritas_test.hh"
#include "gtest/gtest.h"

namespace celeritas
{
namespace test
{
namespace
{
//! Avoid relying on integer size assumptions and overflow
int vluint_to_int(vol_level_uint vl)
{
    if (vl == static_cast<vol_level_uint>(-1))
        return -1;

    return vl;
}

}  // namespace

//---------------------------------------------------------------------------//

class GeantOrangeTest : public OrangeTestBase
{
  protected:
    void SetUp() final { this->geometry(); }

    //! Check log messages
    SPConstGeo build_geometry() const final
    {
        ScopedLogStorer scoped_log_{&celeritas::world_logger(),
                                    LogLevel::error};
        auto result = OrangeTestBase::build_geometry();
        // Ignore messages emitted from Geant4 loader
        scoped_log_.remove_if_contains("Geant4 error:");
        EXPECT_TRUE(scoped_log_.empty()) << scoped_log_;
        return result;
    }

    //! Some shapes have larger errors with single precision
    GenericGeoTrackingTolerance tracking_tol() const override
    {
        auto result = OrangeTestBase::tracking_tol();

        if (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
        {
            result.distance = 1e-5;
        }
        return result;
    }
};

//---------------------------------------------------------------------------//

using AtlasHgtdTest
    = GenericGeoParameterizedTest<GeantOrangeTest, AtlasHgtdGeoTest>;

TEST_F(AtlasHgtdTest, trace)
{
    this->impl().test_trace();
}

TEST_F(AtlasHgtdTest, volume_stack)
{
    this->impl().test_volume_stack();
}

TEST_F(AtlasHgtdTest, detailed_track)
{
    this->impl().test_detailed_tracking();
}

//---------------------------------------------------------------------------//
using FourLevelsTest
    = GenericGeoParameterizedTest<GeantOrangeTest, FourLevelsGeoTest>;

TEST_F(FourLevelsTest, accessors)
{
    this->impl().test_accessors();
}

TEST_F(FourLevelsTest, consecutive_compute)
{
    this->impl().test_consecutive_compute();
}

TEST_F(FourLevelsTest, detailed_track)
{
    this->impl().test_detailed_tracking();
}

TEST_F(FourLevelsTest, locate_point)
{
    this->impl().test_locate_point();
}

TEST_F(FourLevelsTest, TEST_IF_CELERITAS_DOUBLE(pico_step))
{
    this->impl().test_pico_step();
}

TEST_F(FourLevelsTest, reentrant)
{
    this->impl().test_reentrant();
}

TEST_F(FourLevelsTest, reentrant_normal)
{
    ScopedLogStorer scoped_log_{&self_logger(), LogLevel::warning};
    this->impl().test_reentrant_normal();

    static char const* const expected_log_messages[] = {
        R"(track direction cannot change to {0,1,0} which is perpendicular to the current surface normal)"};
    EXPECT_VEC_EQ(expected_log_messages, scoped_log_.messages());
    static char const* const expected_log_levels[] = {"error"};
    EXPECT_VEC_EQ(expected_log_levels, scoped_log_.levels());
}

TEST_F(FourLevelsTest, safety)
{
    this->impl().test_safety();
}

TEST_F(FourLevelsTest, TEST_IF_CELERITAS_DOUBLE(small_steps))
{
    this->impl().test_small_steps();
}

TEST_F(FourLevelsTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
using LarSphereTest
    = GenericGeoParameterizedTest<GeantOrangeTest, LarSphereGeoTest>;

TEST_F(LarSphereTest, trace)
{
    this->impl().test_trace();
}

TEST_F(LarSphereTest, volume_stack)
{
    this->impl().test_volume_stack();
}

//---------------------------------------------------------------------------//
class MultiLevelTest
    : public GenericGeoParameterizedTest<GeantOrangeTest, MultiLevelGeoTest>
{
};

// Test the stack/volume points to see what universe and local volume they
// translate to
TEST_F(MultiLevelTest, univ_levels)
{
    std::vector<int> univ_levels;
    std::vector<int> univ_ids;
    std::vector<int> local_volumes;
    for (auto xy : this->impl().get_test_points())
    {
        auto geo = this->make_geo_track_view().track_view();
        geo = this->make_initializer({xy[0], xy[1], 0}, {0, 0, 1});
        univ_levels.push_back(id_to_int(geo.univ_level()));
        auto lsa = geo.make_lsa();
        local_volumes.push_back(id_to_int(lsa.vol()));
        univ_ids.push_back(id_to_int(lsa.univ()));
    }
    // clang-format off
    static int const expected_univ_levels[] = {0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,};
    static int const expected_univ_id[] = {0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1,};
    static int const expected_local_volumes[] = {6, 5, 1, 4, 3, 2, 1, 4, 3, 2, 3, 2, 1, 4, 4, 2, 1, 3,};
    // clang-format on
    EXPECT_VEC_EQ(expected_univ_levels, univ_levels);
    EXPECT_VEC_EQ(expected_univ_id, univ_ids);
    EXPECT_VEC_EQ(expected_local_volumes, local_volumes);
}

// Check the explicit "local volume level" and "parent" for each impl volume
TEST_F(MultiLevelTest, manual_volumes)
{
    auto const& universe_labels = this->geometry()->universes();
    auto const& impl_volumes = this->geometry()->impl_volumes();
    TrackerVisitor visit_tracker{this->geometry()->host_ref()};

    std::vector<std::vector<int>> local_level;
    std::vector<std::vector<int>> local_parent;
    std::vector<std::vector<std::string>> volume_names;
    ImplVolumeId global_vol{0};
    for (auto uid : range(UnivId{universe_labels.size()}))
    {
        auto num_local_vols = visit_tracker(
            [](auto const& t) { return t.num_volumes(); }, uid);

        std::vector<int> cur_local_level;
        std::vector<int> cur_local_parent;
        std::vector<std::string> cur_volume_names;
        for (auto lv_id : range(LocalVolumeId{num_local_vols}))
        {
            cur_local_level.push_back(vluint_to_int(visit_tracker(
                [lv_id](auto const& t) { return t.local_vol_level(lv_id); },
                uid)));
            cur_local_parent.push_back(id_to_int(visit_tracker(
                [lv_id](auto const& t) { return t.local_parent(lv_id); },
                uid)));
            cur_volume_names.push_back(impl_volumes.at(global_vol++).name);
        }
        local_level.emplace_back(std::move(cur_local_level));
        local_parent.emplace_back(std::move(cur_local_parent));
        volume_names.emplace_back(std::move(cur_volume_names));
    }
    static std::vector<int> const expected_local_level[]
        = {{-1, 1, 1, 1, 1, 1, 0}, {-1, 1, 1, 1, 0}, {-1, 1, 1, 1, 0}};
    static std::vector<int> const expected_local_parent[]
        = {{-1, 6, 6, 6, 6, 6, -1}, {-1, 4, 4, 4, -1}, {-1, 4, 4, 4, -1}};
    static std::vector<std::string> const expected_volume_names[]
        = {{"[EXTERIOR]", "box", "box", "box", "box_refl", "sph", "world"},
           {"[EXTERIOR]", "sph", "sph", "tri", "box"},
           {"[EXTERIOR]", "sph_refl", "sph_refl", "tri_refl", "box_refl"}};
    EXPECT_VEC_EQ(expected_local_level, local_level);
    EXPECT_VEC_EQ(expected_local_parent, local_parent);
    EXPECT_VEC_EQ(expected_volume_names, volume_names);
}

// Test using VolumePathAccumulator with foreach_volume_path
TEST_F(MultiLevelTest, unique_instance)
{
    this->impl().test_unique_instance();
}

// Test that the reconstructed total levels are correct
TEST_F(MultiLevelTest, volume_level)
{
    this->impl().test_volume_level();
}

// Test that the reconstructed volume instance hierarchy is correct
TEST_F(MultiLevelTest, volume_stack)
{
    this->impl().test_volume_stack();
}

TEST_F(MultiLevelTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//

class PincellTest : public GeantOrangeTest
{
    std::string_view gdml_basename() const final { return "pincell"; }
};

TEST_F(PincellTest, imager)
{
    SafetyImager write_image{this->geometry()};

    ImageInput inp;
    inp.lower_left = from_cm({-12, -12, 0});
    inp.upper_right = from_cm({12, 12, 0});
    inp.rightward = {1.0, 0.0, 0.0};
    inp.vertical_pixels = 16;

    write_image(ImageParams{inp}, "org-pincell-xy-mid.jsonl");

    inp.lower_left[2] = inp.upper_right[2] = from_cm(-5.5);
    write_image(ImageParams{inp}, "org-pincell-xy-lo.jsonl");

    inp.lower_left = from_cm({-12, 0, -12});
    inp.upper_right = from_cm({12, 0, 12});
    write_image(ImageParams{inp}, "org-pincell-xz-mid.jsonl");
}

//---------------------------------------------------------------------------//
using PolyhedraTest
    = GenericGeoParameterizedTest<GeantOrangeTest, PolyhedraGeoTest>;

TEST_F(PolyhedraTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
class ReplicaTest
    : public GenericGeoParameterizedTest<GeantOrangeTest, ReplicaGeoTest>
{
  public:
    //! Transforms cause slight disagreement from G4
    GenericGeoTrackingTolerance tracking_tol() const override
    {
        auto result = GeantOrangeTest::tracking_tol();

        if (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
        {
            // 2e-5 error during midpoint reinitialize in
            // world_PV/fSecondArmPhys/chamber2@0
            result.distance = 1e-4;
        }
        else
        {
            result.distance = 1e-11;
        }

        return result;
    }
};

TEST_F(ReplicaTest, trace)
{
    this->impl().test_trace();
}

TEST_F(ReplicaTest, volume_stack)
{
    this->impl().test_volume_stack();
}

//---------------------------------------------------------------------------//
using SimpleCmsTest
    = GenericGeoParameterizedTest<GeantOrangeTest, SimpleCmsGeoTest>;

TEST_F(SimpleCmsTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
using CmseTest = GenericGeoParameterizedTest<GeantOrangeTest, CmseGeoTest>;

TEST_F(CmseTest, trace)
{
    this->impl().test_trace();
}

TEST_F(CmseTest, reentrant_bump)
{
    this->impl().test_reentrant_bump();
}

//---------------------------------------------------------------------------//
class SolidsTest
    : public GenericGeoParameterizedTest<GeantOrangeTest, SolidsGeoTest>
{
};

TEST_F(SolidsTest, accessors)
{
    TestImpl(this).test_accessors();
}

TEST_F(SolidsTest, trace)
{
    TestImpl(this).test_trace();
}

TEST_F(SolidsTest, reflected_vol)
{
    auto geo = this->make_geo_track_view({-480, -125, 0}, {0, 1, 0});
    auto const& label
        = this->geometry()->impl_volumes().at(geo.impl_volume_id());
    EXPECT_EQ("trd3_refl", label.name);
    EXPECT_FALSE(ends_with(label.ext, "_refl"));
}

TEST_F(SolidsTest, DISABLED_imager)
{
    SafetyImager write_image{this->geometry()};

    ImageInput inp;
    inp.lower_left = from_cm({-550, -250, 5});
    inp.upper_right = from_cm({550, 250, 5});
    inp.rightward = {1.0, 0.0, 0.0};
    inp.vertical_pixels = 8;

    write_image(ImageParams{inp}, "org-solids-xy-hi.jsonl");

    inp.lower_left[2] = inp.upper_right[2] = from_cm(-5);
    write_image(ImageParams{inp}, "org-solids-xy-lo.jsonl");
}

//---------------------------------------------------------------------------//
using TestEm3Test
    = GenericGeoParameterizedTest<GeantOrangeTest, TestEm3GeoTest>;

TEST_F(TestEm3Test, trace)
{
    this->impl().test_trace();
}

// Load a JSON geometry whose volume names mostly differ from Geant4's
TEST_F(TestEm3Test, from_json)
{
    auto const& volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    std::string const filename
        = this->test_data_path("orange", "testem3.org.json");

    {
        ScopedLogStorer scoped_log_{&celeritas::world_logger(),
                                    LogLevel::warning};
        auto geo = OrangeParams::from_json(filename, volumes);
        ASSERT_EQ(1, scoped_log_.messages().size()) << scoped_log_;
        auto const& msg = scoped_log_.messages().front();
        EXPECT_TRUE(starts_with(
            msg,
            "ORANGE volumes do not correspond to any canonical volume: "
            "pair_0, pair_1, "))
            << msg;
        EXPECT_TRUE(ends_with(msg, "pair_49, gap, absorber")) << msg;

        // Only the world matches a canonical volume
        auto const& impl_vols = geo->impl_volumes();
        auto world = impl_vols.find_unique("world");
        ASSERT_TRUE(world);
        EXPECT_EQ(volumes->world(), geo->volume_id(world));
        EXPECT_EQ(volumes->world_instance(), geo->volume_instance_id(world));
        for (auto name : {"pair_0", "gap", "absorber"})
        {
            auto iv_id = impl_vols.find_unique(name);
            ASSERT_TRUE(iv_id) << name;
            EXPECT_FALSE(geo->volume_id(iv_id)) << name;
            EXPECT_FALSE(geo->volume_instance_id(iv_id)) << name;
        }
    }
    {
        SCOPED_TRACE("Volume with multiple placements");
        std::string contents;
        {
            std::ifstream infile(filename);
            std::ostringstream os;
            os << infile.rdbuf();
            contents = os.str();
        }
        std::string const old_name = R"("pair_0")";
        auto pos = contents.find(old_name);
        ASSERT_NE(std::string::npos, pos);
        contents.replace(pos, old_name.size(), R"("layer")");
        auto const modified = this->make_unique_filename(".org.json");
        std::ofstream(modified) << contents;

        ScopedLogStorer scoped_log_{&celeritas::world_logger(),
                                    LogLevel::warning};
        try
        {
            OrangeParams::from_json(modified, volumes);
            FAIL() << "expected a runtime error";
        }
        catch (RuntimeError const& e)
        {
            EXPECT_TRUE(std::string{e.what()}.find(
                            "cannot map ORANGE volume 'layer' to a canonical "
                            "volume instance: it has 50 placements")
                        != std::string::npos)
                << e.what();
        }
    }
}

//---------------------------------------------------------------------------//
using TestEm3FlatTest
    = GenericGeoParameterizedTest<GeantOrangeTest, TestEm3FlatGeoTest>;

TEST_F(TestEm3FlatTest, trace)
{
    this->impl().test_trace();
}

// Load the equivalent JSON geometry, whose volumes are in a different order
TEST_F(TestEm3FlatTest, from_json)
{
    auto const& g4_geo = *this->geometry();
    auto const& volumes = g4_geo.volumes();
    ASSERT_TRUE(volumes);

    ScopedLogStorer scoped_log_{&celeritas::world_logger(), LogLevel::warning};
    auto json_geo = OrangeParams::from_json(
        this->test_data_path("geocel", "testem3-flat.org.json"), volumes);
    EXPECT_TRUE(scoped_log_.empty()) << scoped_log_;
    EXPECT_EQ(volumes.get(), json_geo->volumes().get());

    auto to_string = [&volumes](VolumeInstanceId vi_id) -> std::string {
        if (!vi_id)
        {
            return "---";
        }
        return volumes->volume_instance_labels().at(vi_id).name;
    };

    // Scan along the layers: lengths in the JSON file are in native units
    std::set<VolumeInstanceId> found;
    std::vector<std::string> mismatched;
    for (auto i : range(480))
    {
        Real3 const pos{static_cast<real_type>(-23.95 + 0.1 * i), 0, 0};
        auto expected = g4_geo.find_volume_instance_at(from_cm(pos));
        auto actual = json_geo->find_volume_instance_at(pos);
        if (actual != expected)
        {
            std::ostringstream os;
            os << pos[0] << ": " << to_string(actual) << " (expected "
               << to_string(expected) << ")";
            mismatched.push_back(os.str());
        }
        found.insert(actual);
    }
    EXPECT_EQ(std::vector<std::string>{}, mismatched);
    // World and 50 pairs of layers
    EXPECT_EQ(101, found.size());
}

//---------------------------------------------------------------------------//
class TilecalPlugTest : public GeantOrangeTest
{
    std::string_view gdml_basename() const final { return "tilecal-plug"; }
};

TEST_F(TilecalPlugTest, trace)
{
    {
        SCOPED_TRACE("lo x");
        auto result = this->track({5.75, 0.01, -40}, {0, 0, 1});
        static char const* const expected_volumes[] = {
            "Tile_ITCModule",
            "Tile_Plug1Module",
            "Tile_Absorber",
            "Tile_Plug1Module",
        };
        EXPECT_VEC_EQ(expected_volumes, result.volumes);
        static real_type const expected_distances[] = {22.9425, 0.115, 42, 37};
        EXPECT_VEC_SOFT_EQ(expected_distances, result.distances);
    }
    {
        SCOPED_TRACE("hi x");
        auto result = this->track({6.25, 0.01, -40}, {0, 0, 1});
        static char const* const expected_volumes[]
            = {"Tile_ITCModule", "Tile_Absorber", "Tile_Plug1Module"};
        EXPECT_VEC_EQ(expected_volumes, result.volumes);
        static real_type const expected_distances[] = {23.0575, 42, 37};
        EXPECT_VEC_SOFT_EQ(expected_distances, result.distances);
    }
}

//---------------------------------------------------------------------------//
using TransformedBoxTest
    = GenericGeoParameterizedTest<GeantOrangeTest, TransformedBoxGeoTest>;

TEST_F(TransformedBoxTest, accessors)
{
    this->impl().test_accessors();
}

TEST_F(TransformedBoxTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//

//! Use a construction tolerance smaller than the gap between the boxes
class TinyGapTest
    : public GenericGeoParameterizedTest<GeantOrangeTest, TinyGapGeoTest>
{
  public:
    TinyGapTest()
    {
        // The test is skipped (and the tolerance invalid) in single precision
        if (CELERITAS_REAL_TYPE != CELERITAS_REAL_TYPE_DOUBLE)
            return;

        // Use a tolerance (warns as very small) below the 1e-9 cm gap. Write
        // options read by the Geant4-to-ORANGE conversion, which
        // happens in SetUp
        options_file_ = this->make_unique_filename(".json");
        std::ofstream out(options_file_);
        CELER_VALIDATE(out, << "failed to open '" << options_file_ << "'");
        out << R"json({"tol": {"rel": 1e-10, "abs": 1e-10}})json";
        out.close();
        CELER_VALIDATE(setenv("G4ORG_OPTIONS", options_file_.c_str(), 1) == 0,
                       << "failed to set environment variable");
    }

    ~TinyGapTest() override
    {
        if (!options_file_.empty())
        {
            unsetenv("G4ORG_OPTIONS");
            std::remove(options_file_.c_str());
        }
    }

  private:
    std::string options_file_;
};

TEST_F(TinyGapTest, reflect_after_push)
{
    this->impl().test_reflect_after_push();
}

//---------------------------------------------------------------------------//

class TwoBoxesTest
    : public GenericGeoParameterizedTest<GeantOrangeTest, TwoBoxesGeoTest>
{
};

TEST_F(TwoBoxesTest, accessors)
{
    this->impl().test_accessors();
}

TEST_F(TwoBoxesTest, reentrant)
{
    this->impl().test_reentrant();
}

TEST_F(TwoBoxesTest, reentrant_undo)
{
    this->impl().test_reentrant_undo();
}

TEST_F(TwoBoxesTest, substep_retry)
{
    this->impl().test_substep_retry();
}

TEST_F(TwoBoxesTest, substep_retry_backscatter)
{
    this->impl().test_substep_retry_backscatter();
}

TEST_F(TwoBoxesTest, tangent)
{
    this->impl().test_tangent();
}

TEST_F(TwoBoxesTest, track)
{
    this->impl().test_detailed_tracking();
}

//---------------------------------------------------------------------------//
using ZnenvTest = GenericGeoParameterizedTest<GeantOrangeTest, ZnenvGeoTest>;

TEST_F(ZnenvTest, trace)
{
    this->impl().test_trace();
}

TEST_F(ZnenvTest, debug)
{
    auto geo = this->make_geo_track_view();
    geo = GeoTrackInitializer{{0.1, 0.0001, 0}, {1, 0, 0}};
    if (CELERITAS_UNITS == CELERITAS_UNITS_CGS)
    {
        EXPECT_JSON_EQ(
            R"json({"levels":[
{"dir":[1.0,0.0,0.0],"pos":[0.1,1e-4,0.0],"universe":"World","volume":{"canonical":"ZNTX","impl":"ZNTX","instance":"ZNTX_PV@1","local":2}},
{"dir":[1.0,0.0,0.0],"pos":[-1.66,1e-4,0.0],"universe":"ZNTX","volume":{"canonical":"ZN1","impl":"ZN1","instance":"ZN1_PV@1","local":2}},
{"dir":[1.0,0.0,0.0],"pos":[-1.66,-1.76,0.0],"universe":"ZN1","volume":{"canonical":"ZNSL","impl":"ZNSL","instance":"ZNSL_PV@0","local":1}},
{"dir":[1.0,0.0,0.0],"pos":[-1.66,-0.160,0.0],"universe":"ZNSL","volume":{"canonical":"ZNST","impl":"ZNST","instance":"ZNST_PV@0","local":1}},
{"dir":[1.0,0.0,0.0],"pos":[-0.0600,-0.160,0.0],"universe":"ZNST","volume":{"canonical":"ZNST","impl":"ZNST","instance":null,"local":5}}],
"surface":null})json",
            StringSimplifier{3}(to_json_string(geo.track_view())));
    }
    else
    {
        GTEST_SKIP() << "no gold results for this unit system";
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
