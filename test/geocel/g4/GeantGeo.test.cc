//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/g4/GeantGeo.test.cc
//! \note Most of the tests in this file actually live in GeoTests.cc
//---------------------------------------------------------------------------//
#include <regex>
#include <string_view>
#include <G4LogicalVolume.hh>
#include <G4StateManager.hh>
#include <G4VSensitiveDetector.hh>
#include <G4Version.hh>

#include "corecel/Config.hh"

#include "corecel/ScopedLogStorer.hh"
#include "corecel/cont/Span.hh"
#include "corecel/io/ColorUtils.hh"
#include "corecel/io/Logger.hh"
#include "corecel/io/StringUtils.hh"
#include "corecel/sys/Version.hh"
#include "geocel/GeantGeoParams.hh"
#include "geocel/GenericGeoParameterizedTest.hh"
#include "geocel/GenericGeoResults.hh"
#include "geocel/GeoParamsOutput.hh"
#include "geocel/GeoTests.hh"
#include "geocel/ScopedGeantExceptionHandler.hh"
#include "geocel/ScopedGeantLogger.hh"
#include "geocel/UnitUtils.hh"
#include "geocel/VolumeParams.hh"  // IWYU pragma: keep
#include "geocel/g4/GeantGeoTrackView.hh"  // IWYU pragma: keep
#include "geocel/inp/Model.hh"  // IWYU pragma: keep
#include "geocel/rasterize/SafetyImager.hh"

#include "GeantGeoTestBase.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
namespace
{
constexpr auto geant4_version
    = celeritas::Version::from_dec_xyz(G4VERSION_NUMBER);

}  // namespace

//---------------------------------------------------------------------------//

class GeantGeoTest : public GeantGeoTestBase
{
  public:
    using SpanStringView = Span<std::string_view const>;

    static void SetUpTestSuite()
    {
        // Print version number for verification on CI systems etc.
        static bool const have_printed_ = [] {
            cout << color_code('x') << "Using Geant4 v" << geant4_version
                 << " (" << ::celeritas::config::geant4_options << ")";
            if (CELERITAS_GEANT4_USOLIDS)
            {
                cout << " with VecGeom " << Version::from_package("VecGeom")
                     << " solids";
            }

            cout << color_code(' ') << endl;
            return true;
        }();
        EXPECT_TRUE(have_printed_);
    }

    SPConstGeantGeo build_geant_geo(std::string const& filename) const final
    {
        ScopedLogStorer scoped_log_{&celeritas::world_logger(),
                                    LogLevel::warning};
        auto result = GeantGeoParams::from_gdml(filename);
        EXPECT_TRUE(scoped_log_.empty()) << scoped_log_;
        return result;
    }

    GenericGeoModelInp summarize_model()
    {
        return GenericGeoModelInp::from_model_input(
            this->geometry()->make_model_input());
    }

    ScopedGeantExceptionHandler exception_handler;
    std::optional<ScopedGeantLogger> logger{std::in_place,
                                            celeritas::world_logger()};

    void SetUp() override
    {
        // Load the geometry
        ASSERT_TRUE(this->geometry());

        auto* sm = G4StateManager::GetStateManager();
        CELER_ASSERT(sm);
        // Have ScopedGeantExceptionHandler treat tracking errors like runtime
        EXPECT_TRUE(sm->SetNewState(G4ApplicationState::G4State_EventProc));

        // Use *local* logger during tracking
        logger.emplace(celeritas::self_logger());
    }

    void TearDown() override
    {
        ASSERT_TRUE(this->geometry());

        // Use global logger during teardown
        logger.emplace(celeritas::world_logger());

        // Restore G4 state just in case it matters
        auto* sm = G4StateManager::GetStateManager();
        EXPECT_TRUE(sm->SetNewState(G4ApplicationState::G4State_PreInit));
        GeantGeoTestBase::TearDown();
    }

    CheckedGeoTrackView make_checked_track_view() override
    {
        auto result = GeantGeoTestBase::make_checked_track_view();

        // FIXME:
        // Safety check with normals produce bizarre behavior in raytrace
        // tests for G4 < 11.2, and we get midpoint "zero safety" errors
        // for 11.2 and greater at some spots
        result.check_next_safety(false);

        return result;
    }
};

//---------------------------------------------------------------------------//
using AtlasHgtdTest
    = GenericGeoParameterizedTest<GeantGeoTest, AtlasHgtdGeoTest>;

TEST_F(AtlasHgtdTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(
        R"json({
"children": [ [], [ 3, 4, 5, 6, 7, 8, 9, 10 ], [ 2 ], [ 1 ] ], "instance_to_volume": [ 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0 ],
"volume_instances": [ "Atlas_PV", "ITK", "HGTD", "SPlate_4@0", "SPlate_5@0", "SPlate_6@0", "SPlate_7@0", "SPlate_4@1", "SPlate_5@1", "SPlate_6@1", "SPlate_7@1" ],
"volumes": [ "SPlate", "HGTD", "ITK", "Atlas" ],
"world": 3
})json"

        ,
        stream_to_string(*volumes));
}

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
using CmseTest = GenericGeoParameterizedTest<GeantGeoTest, CmseGeoTest>;

TEST_F(CmseTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(
        R"json({
"children": [ [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 ], [ 1 ] ],
"instance_to_volume": [ 19, 18, 0, 0, 1, 1, 2, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 14, 15, 15, 16, 16, 17, 17 ],
"volume_instances": [ "OCMS_PV", "CMSE", "CMStoZDC@0", "CMStoZDC@1", "ZDCtoFP420@0", "ZDCtoFP420@1", "Tracker", "CALO", "MUON", "BEAM@0", "BEAM@1", "BEAM1@0", "BEAM1@1", "BEAM2@0", "BEAM2@1", "BEAM3@0", "BEAM3@1", "TrackerPixelNose@0", "TrackerPixelNose@1", "VCAL@0", "VCAL@1", "TotemT1@0", "TotemT1@1", "TotemT2@0", "TotemT2@1", "CastorF", "CastorB", "OQUA@0", "OQUA@1", "BSC2@0", "BSC2@1", "ZDC@0", "ZDC@1" ],
"volumes": [ "CMStoZDC", "ZDCtoFP420", "Tracker", "CALO", "MUON", "BEAM", "BEAM1", "BEAM2", "BEAM3", "TrackerPixelNose", "VCAL", "TotemT1", "TotemT2", "CastorF", "CastorB", "OQUA", "BSC2", "ZDC", "CMSE", "OCMS" ],
"world": 19
})json"

        ,
        stream_to_string(*volumes));
}

TEST_F(CmseTest, trace)
{
    this->impl().test_trace();
}

TEST_F(CmseTest, reentrant_bump)
{
    this->impl().test_reentrant_bump();
}

TEST_F(CmseTest, imager)
{
    SafetyImager write_image{this->geometry()};

    ImageInput inp;
    inp.lower_left = from_cm({-550, 0, -4000});
    inp.upper_right = from_cm({550, 0, 2000});
    inp.rightward = {0.0, 0.0, 1.0};
    inp.vertical_pixels = 8;

    std::string prefix = "g4";

    write_image(ImageParams{inp}, prefix + "-cmse.jsonl");
}

//---------------------------------------------------------------------------//
using CmsEeBackDeeTest
    = GenericGeoParameterizedTest<GeantGeoTest, CmsEeBackDeeGeoTest>;

TEST_F(CmsEeBackDeeTest, accessors)
{
    this->impl().test_accessors();
}

TEST_F(CmsEeBackDeeTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [], [ 2, 3 ], [ 1, 4 ], [ 5, 6 ], [], [] ],
"instance_to_volume": [ 3, 2, 0, 1, 4, 5, 6 ],
"volume_instances": [ "EEBackDee_PV", "EEBackQuad@0", "EEBackPlate@0", "EESRing@0", "EEBackQuad@1", "EEBackPlate@1", "EESRing@1" ],
"volumes": [ "EEBackPlate", "EESRing", "EEBackQuad", "EEBackDee", "EEBackQuad_refl", "EEBackPlate_refl", "EESRing_refl" ],
"world": 3
})json",
        stream_to_string(*volumes));
}

TEST_F(CmsEeBackDeeTest, model)
{
    auto result = this->summarize_model();
    GenericGeoModelInp ref;
    ref.detector.labels = {"ee_back_plate", "ee_s_ring"};
    ref.detector.volumes = {{0, 5}, {1, 6}};
    EXPECT_REF_EQ(ref, result);
}

TEST_F(CmsEeBackDeeTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
using DuneCryostatTest
    = GenericGeoParameterizedTest<GeantGeoTest, DuneCryostatGeoTest>;

TEST_F(DuneCryostatTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(
        R"json({
"children": [ [], [], [], [], [], [], [ 2, 3, 4, 5, 6, 7 ], [ 1 ] ],
"instance_to_volume": [ 7, 6, 0, 1, 2, 3, 4, 5 ],
"volume_instances": [ "volDetEnclosure_PV", "volCryostat_PV", "volGaseousArgon_PV", "volArapuca_0-0_PV", "volOpDetSensitive_0-0-0_PV", "volOpDetSensitive_0-0-1_PV", "volOpDetSensitive_0-0-2_PV", "volOpDetSensitive_0-0-3_PV" ],
"volumes": [ "volGaseousArgon", "volArapuca_0-0", "volOpDetSensitive_0-0-0", "volOpDetSensitive_0-0-1", "volOpDetSensitive_0-0-2", "volOpDetSensitive_0-0-3", "volCryostat", "volDetEnclosure" ],
"world": 7
})json"

        ,
        stream_to_string(*volumes));
}

TEST_F(DuneCryostatTest, model)
{
    auto result = this->summarize_model();
    GenericGeoModelInp ref;
    ref.surface.labels = {
        "volOpDetSensitive_0-0-0_Surface",
        "volOpDetSensitive_0-0-1_Surface",
        "volOpDetSensitive_0-0-2_Surface",
        "volOpDetSensitive_0-0-3_Surface",
    };
    ref.surface.volumes = {"2", "3", "4", "5"};
    ref.detector.labels = {"PhotonDetector"};
    ref.detector.volumes = {{2, 3, 4, 5}};
    EXPECT_REF_EQ(ref, result);
}

TEST_F(DuneCryostatTest, locate_point)
{
    this->impl().test_locate_point();
}

//---------------------------------------------------------------------------//
using FourLevelsTest
    = GenericGeoParameterizedTest<GeantGeoTest, FourLevelsGeoTest>;

TEST_F(FourLevelsTest, accessors)
{
    this->impl().test_accessors();
}

TEST_F(FourLevelsTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [ 3 ], [ 2 ], [ 1, 4, 5, 6, 7, 8, 9, 10 ] ],
"instance_to_volume": [ 3, 2, 1, 0, 2, 2, 2, 2, 2, 2, 2 ],
"volume_instances": [ "World_PV", "env1", "Shape1", "Shape2", "env2", "env3", "env4", "env5", "env6", "env7", "env8" ],
"volumes": [ "Shape2", "Shape1", "Envelope", "World" ],
"world": 3
})json",
        stream_to_string(*volumes));
}

TEST_F(FourLevelsTest, model)
{
    auto result = this->summarize_model();
    GenericGeoModelInp ref;
    ref.region.labels = {"envelope_region"};
    ref.region.volumes = {{0, 1, 2}};
    EXPECT_REF_EQ(ref, result);
}

TEST_F(FourLevelsTest, consecutive_compute)
{
    this->impl().test_consecutive_compute();
}

TEST_F(FourLevelsTest, detailed_track)
{
    ScopedLogStorer scoped_log_{&self_logger()};
    this->impl().test_detailed_tracking();

    // "Finding next step up to ... when previous step 4 was already
    // calculated"
    static char const* const expected_log_levels[] = {"warning", "warning"};
    EXPECT_VEC_EQ(expected_log_levels, scoped_log_.levels()) << scoped_log_;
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
    ScopedLogStorer scoped_log_{&self_logger()};
    this->impl().test_reentrant_normal();

    static char const* const expected_log_messages[] = {
        R"(track direction cannot change to {0,1,0} which is perpendicular to the current surface normal)"};
    EXPECT_VEC_EQ(expected_log_messages, scoped_log_.messages());
    static char const* const expected_log_levels[] = {"error"};
    EXPECT_VEC_EQ(expected_log_levels, scoped_log_.levels());
}

TEST_F(FourLevelsTest, safety)
{
    ScopedLogStorer scoped_log_{&self_logger()};
    this->impl().test_safety();
    // Don't test messages, which are unit system-dependent (they come from the
    // CheckedGeoTrackView)
    static char const* const expected_log_levels[]
        = {"warning", "warning", "warning", "warning", "warning", "warning"};
    EXPECT_VEC_EQ(expected_log_levels, scoped_log_.levels());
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
    = GenericGeoParameterizedTest<GeantGeoTest, LarSphereGeoTest>;

TEST_F(LarSphereTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [], [], [ 2, 3 ], [ 1, 4 ] ],
"instance_to_volume": [ 4, 3, 1, 2, 0 ],
"volume_instances": [ "world_PV", "detshell_PV", "detshell_top_PV", "detshell_bot_PV", "sphere_PV" ],
"volumes": [ "sphere", "detshell_top", "detshell_bot", "detshell", "world" ],
"world": 4
})json",
        stream_to_string(*volumes));
}

TEST_F(LarSphereTest, model)
{
    auto result = this->summarize_model();

    GenericGeoModelInp ref;
    ref.detector.labels = {"detshell"};
    ref.detector.volumes = {{1, 2}};
    EXPECT_REF_EQ(ref, result);
}

TEST_F(LarSphereTest, trace)
{
    this->impl().test_trace();
}

TEST_F(LarSphereTest, trace_coincident)
{
    this->impl().test_trace_coincident();
}

//! A track along the seam between two volumes always takes positive steps
TEST_F(LarSphereTest, coincident_step)
{
    auto geo = this->make_checked_track_view();
    geo = this->make_initializer({0, 0, 0}, {1, 0, 0});

    std::vector<std::string> volumes;
    std::vector<real_type> distances;
    for (int i = 0; i < 10 && !geo.is_outside(); ++i)
    {
        volumes.push_back(this->volume_name(geo));
        auto next = geo.find_next_step(from_cm(1000));
        ASSERT_TRUE(next.boundary);
        EXPECT_GT(next.distance, 0);
        distances.push_back(to_cm(next.distance));
        geo.move_to_boundary();
        geo.cross_boundary();
    }
    EXPECT_TRUE(geo.is_outside());

    if (!CELERITAS_GEANT4_USOLIDS)
    {
        // After one bump and a push off the sphere, the track runs along the
        // faces of both half shells without entering either
        static char const* const expected_volumes[]
            = {"sphere", "detshell_bot", "detshell", "world"};
        EXPECT_VEC_EQ(expected_volumes, volumes);
        static double const expected_distances[] = {100, 5e-13, 10 - 1e-9, 890};
        EXPECT_VEC_SOFT_EQ(expected_distances, distances);
    }
}

//! The bump for a zero-distance hit cannot be longer than the requested step
TEST_F(LarSphereTest, coincident_step_limited)
{
    if (CELERITAS_GEANT4_USOLIDS)
    {
        GTEST_SKIP() << "VecGeom solids do not give a zero distance here";
    }
    auto geo = this->make_checked_track_view();
    geo = this->make_initializer({0, 0, 0}, {1, 0, 0});
    geo.find_next_step(from_cm(1000));
    geo.move_to_boundary();
    geo.cross_boundary();

    real_type const tiny_step = from_cm(1e-14);
    auto next = geo.find_next_step(tiny_step);
    EXPECT_TRUE(next.boundary);
    EXPECT_EQ(tiny_step, next.distance);
}

//! A track that touches the sphere on the seam must not go back and forth
TEST_F(LarSphereTest, tangent_seam)
{
    auto geo = this->make_checked_track_view();
    geo = this->make_initializer(
        {80.1259365, 0, 59.8317165},
        {0.59831716542131241, 0, -0.80125936472668202});

    std::vector<std::string> volumes;
    std::vector<real_type> distances;
    for (int i = 0; i < 20 && !geo.is_outside(); ++i)
    {
        volumes.push_back(this->volume_name(geo));
        auto next = geo.find_next_step(from_cm(1000));
        ASSERT_TRUE(next.boundary);
        EXPECT_GT(next.distance, 0);
        distances.push_back(to_cm(next.distance));
        geo.move_to_boundary();
        geo.cross_boundary();
    }
    EXPECT_TRUE(geo.is_outside());

    if (!CELERITAS_GEANT4_USOLIDS)
    {
        static char const* const expected_volumes[]
            = {"sphere", "detshell_bot", "detshell_top", "world"};
        EXPECT_VEC_EQ(expected_volumes, volumes);
        static double const expected_distances[] = {
            0.00081333638351576,
            5e-13,
            45.824943569282,
            949.16168015018,
        };
        EXPECT_VEC_SOFT_EQ(expected_distances, distances);
    }
}

//! A track that touches the sphere away from the seam must leave it
TEST_F(LarSphereTest, tangent_sphere)
{
    auto geo = this->make_checked_track_view();
    geo = this->make_initializer(
        {-21.4954084, 77.6336163, 59.2534306},
        {-0.15811361860962359, 0.5710490237520347, -0.80554521665889034});

    std::vector<std::string> volumes;
    std::vector<real_type> distances;
    for (int i = 0; i < 20 && !geo.is_outside(); ++i)
    {
        volumes.push_back(this->volume_name(geo));
        auto next = geo.find_next_step(from_cm(1000));
        ASSERT_TRUE(next.boundary);
        EXPECT_GT(next.distance, 0);
        distances.push_back(to_cm(next.distance));
        geo.move_to_boundary();
        geo.cross_boundary();
    }
    EXPECT_TRUE(geo.is_outside());

    if (!CELERITAS_GEANT4_USOLIDS)
    {
        static char const* const expected_volumes[]
            = {"sphere", "detshell_top", "world"};
        EXPECT_VEC_EQ(expected_volumes, volumes);
        static double const expected_distances[]
            = {5e-13, 45.825756935302, 949.16168015672};
        EXPECT_VEC_SOFT_EQ(expected_distances, distances);
    }
}

//! A track along a curved surface cannot be pushed off it: after the first
//! push, Geant4 must resolve the remaining zero distances as it does alone
TEST_F(LarSphereTest, tangent_outer)
{
    if (CELERITAS_DEBUG)
    {
        GTEST_SKIP() << "The tangent start fails a debug assertion";
    }
    auto geo = this->make_checked_track_view();
    geo = this->make_initializer(
        {-27.1300404, 106.4534435, 5.6236354},
        {-0.9476146768193151, -0.25187960671072884, 0.19642578242143716});

    std::vector<std::string> volumes;
    std::vector<real_type> distances;
    for (int i = 0; i < 20 && !geo.is_outside(); ++i)
    {
        volumes.push_back(this->volume_name(geo));
        auto next = geo.find_next_step(from_cm(1000));
        ASSERT_TRUE(next.boundary);
        EXPECT_GT(next.distance, 0);
        distances.push_back(to_cm(next.distance));
        geo.move_to_boundary();
        geo.cross_boundary();
    }
    EXPECT_TRUE(geo.is_outside());

    if (!CELERITAS_GEANT4_USOLIDS)
    {
        static char const* const expected_volumes[]
            = {"detshell_top", "detshell", "world"};
        EXPECT_VEC_EQ(expected_volumes, volumes);
        static double const expected_distances[]
            = {5e-13, 5e-13, 993.93158721437};
        EXPECT_VEC_SOFT_EQ(expected_distances, distances);
    }
}

//! A push is forgotten once the track moves: turning around at the next
//! boundary must not move the track
TEST_F(LarSphereTest, coincident_step_then_reflect)
{
    if (CELERITAS_GEANT4_USOLIDS)
    {
        GTEST_SKIP() << "VecGeom solids do not give a zero distance here";
    }
    auto geo = this->make_checked_track_view();
    geo = this->make_initializer({0, 0, 0}, {1, 0, 0});
    for (int i = 0; i < 2; ++i)
    {
        geo.find_next_step(from_cm(1000));
        geo.move_to_boundary();
        geo.cross_boundary();
    }
    geo.find_next_step(from_cm(1000));
    geo.move_to_boundary();
    auto const pos = geo.pos();

    geo.set_dir({-1, 0, 0});
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    EXPECT_VEC_EQ(pos, geo.pos());
}

//! Turning around after a push must neither push the track again nor cross back
TEST_F(LarSphereTest, coincident_step_reversed)
{
    if (CELERITAS_GEANT4_USOLIDS)
    {
        GTEST_SKIP() << "VecGeom solids do not give a zero distance here";
    }
    auto geo = this->make_checked_track_view();
    geo = this->make_initializer({0, 0, 0}, {1, 0, 0});
    for (int i = 0; i < 2; ++i)
    {
        geo.find_next_step(from_cm(1000));
        geo.move_to_boundary();
        geo.cross_boundary();
    }
    EXPECT_EQ("detshell", this->volume_name(geo));
    auto const pos = geo.pos();

    // Turning around, as in an optical reflection, puts the track back on
    // the surface and takes it back across
    geo.set_dir({-1, 0, 0});
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    EXPECT_SOFT_EQ(100, to_cm(geo.pos()[0]));
    geo.cross_boundary();
    EXPECT_EQ("sphere", this->volume_name(geo));

    // It then crosses the whole sphere
    auto next = geo.find_next_step(from_cm(1000));
    EXPECT_TRUE(next.boundary);
    EXPECT_SOFT_EQ(200, to_cm(next.distance));
}

TEST_F(LarSphereTest, volume_stack)
{
    this->impl().test_volume_stack();
}

//---------------------------------------------------------------------------//
using MultiLevelTest
    = GenericGeoParameterizedTest<GeantGeoTest, MultiLevelGeoTest>;

TEST_F(MultiLevelTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [], [ 2, 3, 4 ], [ 1, 5, 6, 7, 8 ], [ 9, 10, 11 ], [], [] ],
"instance_to_volume": [ 3, 2, 0, 0, 1, 0, 2, 2, 4, 5, 5, 6 ],
"volume_instances": [ "world_PV", "topbox1", "boxsph1@0", "boxsph2@0", "boxtri@0", "topsph1", "topbox2", "topbox3", "topbox4", "boxsph1@1", "boxsph2@1", "boxtri@1" ],
"volumes": [ "sph", "tri", "box", "world", "box_refl", "sph_refl", "tri_refl" ],
"world": 3
})json",
        stream_to_string(*volumes));
}

TEST_F(MultiLevelTest, model)
{
    auto result = this->summarize_model();
    GenericGeoModelInp ref;
    ref.detector.labels = {"sph_sd"};
    ref.detector.volumes = {{0, 5}};
    ref.region.labels = {"sph_region", "tri_region", "box_region"};
    ref.region.volumes = {{0, 5}, {1, 6}, {2, 4}};
    EXPECT_REF_EQ(ref, result);
}

TEST_F(MultiLevelTest, sd_creation)
{
    auto const& geo = *this->geometry();

    auto* lv = geo.id_to_geant(VolumeId{0});  // sph; see model above
    auto* sd = lv->GetSensitiveDetector();
    ASSERT_TRUE(sd);
    EXPECT_EQ("sph_sd", sd->GetName());

    auto* lv2 = geo.id_to_geant(VolumeId{5});  // sph_refl
    auto* sd2 = lv2->GetSensitiveDetector();
    ASSERT_TRUE(sd2);
    EXPECT_EQ(sd, sd2);
}

TEST_F(MultiLevelTest, trace)
{
    this->impl().test_trace();
}

TEST_F(MultiLevelTest, unique_instance)
{
    this->impl().test_unique_instance();
}

TEST_F(MultiLevelTest, volume_level)
{
    this->impl().test_volume_level();
}

TEST_F(MultiLevelTest, volume_stack)
{
    this->impl().test_volume_stack();
}

//---------------------------------------------------------------------------//
using OpticalSurfacesTest
    = GenericGeoParameterizedTest<GeantGeoTest, OpticalSurfacesGeoTest>;

TEST_F(OpticalSurfacesTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [], [], [], [ 1, 2, 3, 4, 5 ] ],
"instance_to_volume": [ 4, 0, 1, 3, 2, 3 ],
"volume_instances": [ "world_PV", "lar_pv", "death_pv", "tube2_below_pv", "tube1_mid_pv", "tube2_above_pv" ],
"volumes": [ "lar_sphere", "death", "tube1_mid", "tube2", "world" ],
"world": 4
})json",
        stream_to_string(*volumes));
}

TEST_F(OpticalSurfacesTest, model)
{
    auto result = this->summarize_model();
    GenericGeoModelInp ref;
    ref.surface.labels = {
        "sphere_skin",
        "tube2_skin",
        "below_to_1",
        "mid_to_below",
        "mid_to_above",
    };
    ref.surface.volumes = {"0", "3", "3->4", "4->3", "4->5"};
    EXPECT_REF_EQ(ref, result);
}

TEST_F(OpticalSurfacesTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
class PincellTest : public GeantGeoTest
{
    std::string_view gdml_basename() const override { return "pincell"; }
};

TEST_F(PincellTest, imager)
{
    SafetyImager write_image{this->geometry()};

    ImageInput inp;
    inp.lower_left = from_cm({-12, -12, 0});
    inp.upper_right = from_cm({12, 12, 0});
    inp.rightward = {1.0, 0.0, 0.0};
    inp.vertical_pixels = 8;

    write_image(ImageParams{inp}, "g4-pincell-xy-mid.jsonl");

    inp.lower_left[2] = inp.upper_right[2] = from_cm(-5.5);
    write_image(ImageParams{inp}, "g4-pincell-xy-lo.jsonl");

    inp.lower_left = from_cm({-12, 0, -12});
    inp.upper_right = from_cm({12, 0, 12});
    write_image(ImageParams{inp}, "g4-pincell-xz-mid.jsonl");
}

//---------------------------------------------------------------------------//

using PolyhedraTest
    = GenericGeoParameterizedTest<GeantGeoTest, PolyhedraGeoTest>;

TEST_F(PolyhedraTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 ] ],
"instance_to_volume": [ 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 ],
"volume_instances": [ "world_PV", "tri0_pv", "tri30_pv", "tri60_pv", "tri90_pv", "quad0_pv", "quad30_pv", "quad60_pv", "quad90_pv", "penta0_pv", "penta30_pv", "penta60_pv", "penta90_pv", "hex0_pv", "hex30_pv", "hex60_pv", "hex90_pv" ],
"volumes": [ "tri", "tri_third", "tri_half", "tri_full", "quad", "quad_third", "quad_half", "quad_full", "penta", "penta_third", "penta_half", "penta_full", "hex", "hex_third", "hex_half", "hex_full", "world" ],
"world": 16
})json",
        stream_to_string(*volumes));
}

TEST_F(PolyhedraTest, trace)
{
    TestImpl(this).test_trace();
}

//---------------------------------------------------------------------------//
class ReplicaTest
    : public GenericGeoParameterizedTest<GeantGeoTest, ReplicaGeoTest>
{
  public:
    //! Half-distance is off by ~2e-12
    GenericGeoTrackingTolerance tracking_tol() const override
    {
        auto result = GeantGeoTest::tracking_tol();
        result.distance = 1e-11;
        return result;
    }

    //! Use multiple track slots to test shared replica state
    size_type num_track_slots() const override { return 2; }
};

TEST_F(ReplicaTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [], [], [ 19 ], [ 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23 ], [], [], [ 51 ], [], [ 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136 ], [], [ 170 ], [ 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169 ], [ 148, 149 ], [ 138, 139, 140, 141, 142, 143, 144, 145, 146, 147 ], [ 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 53, 54, 55, 56, 137 ], [ 1, 2, 24 ] ],
"instance_to_volume": [ 16, 0, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 2, 3, 3, 3, 3, 15, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 7, 6, 7, 7, 7, 7, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 14, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 12, 12, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 10 ],
"volume_instances": [ "world_PV", "magnetic", "firstArm", "hodoscope1@0", "hodoscope1@1", "hodoscope1@2", "hodoscope1@3", "hodoscope1@4", "hodoscope1@5", "hodoscope1@6", "hodoscope1@7", "hodoscope1@8", "hodoscope1@9", "hodoscope1@10", "hodoscope1@11", "hodoscope1@12", "hodoscope1@13", "hodoscope1@14", "chamber1@0", "wirePlane1", "chamber1@1", "chamber1@2", "chamber1@3", "chamber1@4", "fSecondArmPhys", "hodoscope2@0", "hodoscope2@1", "hodoscope2@2", "hodoscope2@3", "hodoscope2@4", "hodoscope2@5", "hodoscope2@6", "hodoscope2@7", "hodoscope2@8", "hodoscope2@9", "hodoscope2@10", "hodoscope2@11", "hodoscope2@12", "hodoscope2@13", "hodoscope2@14", "hodoscope2@15", "hodoscope2@16", "hodoscope2@17", "hodoscope2@18", "hodoscope2@19", "hodoscope2@20", "hodoscope2@21", "hodoscope2@22", "hodoscope2@23", "hodoscope2@24", "chamber2@0", "wirePlane2", "chamber2@1", "chamber2@2", "chamber2@3", "chamber2@4", "EMcalorimeter", "cell_param@0", "cell_param@1", "cell_param@2", "cell_param@3", "cell_param@4", "cell_param@5", "cell_param@6", "cell_param@7", "cell_param@8", "cell_param@9", "cell_param@10", "cell_param@11", "cell_param@12", "cell_param@13", "cell_param@14", "cell_param@15", "cell_param@16", "cell_param@17", "cell_param@18", "cell_param@19", "cell_param@20", "cell_param@21", "cell_param@22", "cell_param@23", "cell_param@24", "cell_param@25", "cell_param@26", "cell_param@27", "cell_param@28", "cell_param@29", "cell_param@30", "cell_param@31", "cell_param@32", "cell_param@33", "cell_param@34", "cell_param@35", "cell_param@36", "cell_param@37", "cell_param@38", "cell_param@39", "cell_param@40", "cell_param@41", "cell_param@42", "cell_param@43", "cell_param@44", "cell_param@45", "cell_param@46", "cell_param@47", "cell_param@48", "cell_param@49", "cell_param@50", "cell_param@51", "cell_param@52", "cell_param@53", "cell_param@54", "cell_param@55", "cell_param@56", "cell_param@57", "cell_param@58", "cell_param@59", "cell_param@60", "cell_param@61", "cell_param@62", "cell_param@63", "cell_param@64", "cell_param@65", "cell_param@66", "cell_param@67", "cell_param@68", "cell_param@69", "cell_param@70", "cell_param@71", "cell_param@72", "cell_param@73", "cell_param@74", "cell_param@75", "cell_param@76", "cell_param@77", "cell_param@78", "cell_param@79", "HadCalorimeter", "HadCalColumn_PV@0", "HadCalColumn_PV@1", "HadCalColumn_PV@2", "HadCalColumn_PV@3", "HadCalColumn_PV@4", "HadCalColumn_PV@5", "HadCalColumn_PV@6", "HadCalColumn_PV@7", "HadCalColumn_PV@8", "HadCalColumn_PV@9", "HadCalCell_PV@0", "HadCalCell_PV@1", "HadCalLayer_PV@0", "HadCalLayer_PV@1", "HadCalLayer_PV@2", "HadCalLayer_PV@3", "HadCalLayer_PV@4", "HadCalLayer_PV@5", "HadCalLayer_PV@6", "HadCalLayer_PV@7", "HadCalLayer_PV@8", "HadCalLayer_PV@9", "HadCalLayer_PV@10", "HadCalLayer_PV@11", "HadCalLayer_PV@12", "HadCalLayer_PV@13", "HadCalLayer_PV@14", "HadCalLayer_PV@15", "HadCalLayer_PV@16", "HadCalLayer_PV@17", "HadCalLayer_PV@18", "HadCalLayer_PV@19", "HadCalScinti" ],
"volumes": [ "magnetic", "hodoscope1", "wirePlane1", "chamber1", "firstArm", "hodoscope2", "wirePlane2", "chamber2", "cell", "EMcalorimeter", "HadCalScinti", "HadCalLayer", "HadCalCell", "HadCalColumn", "HadCalorimeter", "secondArm", "world" ],
"world": 16
})json",
        stream_to_string(*volumes));
}

TEST_F(ReplicaTest, trace)
{
    this->impl().test_trace();
}

TEST_F(ReplicaTest, volume_stack)
{
    this->impl().test_volume_stack();
}

//! Navigating one track must not change another track's replica instances
TEST_F(ReplicaTest, multiple_tracks)
{
    auto geo_a = this->make_geo_track_view(TrackSlotId{0});
    auto geo_b = this->make_geo_track_view(TrackSlotId{1});
    geo_a = this->make_initializer({-400, 0.1, 650}, {0, 0, 1});
    geo_b = this->make_initializer({-458.7, 0.1, 644.5}, {0, 0, 1});

    auto const& labels = this->volumes()->volume_instance_labels();
    auto get_stack = [&labels](auto const& geo) {
        std::vector<VolumeInstanceId> inst_ids(geo.volume_level().get() + 1);
        geo.volume_instance_id(make_span(inst_ids));
        return GenericGeoVolumeStackResult::from_span(labels,
                                                      make_span(inst_ids));
    };
    auto get_inst = [&labels](auto const& geo) {
        return to_string(labels.at(geo.volume_instance_id()));
    };

    GenericGeoVolumeStackResult ref_a;
    ref_a.volume_instances = {
        "world_PV",
        "fSecondArmPhys",
        "HadCalorimeter",
        "HadCalColumn_PV@4",
        "HadCalCell_PV@1",
        "HadCalLayer_PV@2",
    };
    GenericGeoVolumeStackResult ref_b;
    ref_b.volume_instances = {
        "world_PV",
        "fSecondArmPhys",
        "HadCalorimeter",
        "HadCalColumn_PV@2",
        "HadCalCell_PV@1",
        "HadCalLayer_PV@7",
    };

    // Track B was initialized last so the replica PVs reflect its state
    EXPECT_REF_EQ(ref_b, get_stack(geo_b));
    EXPECT_REF_EQ(ref_a, get_stack(geo_a));
    EXPECT_EQ("HadCalLayer_PV@2", get_inst(geo_a));
    EXPECT_EQ("HadCalLayer_PV@7", get_inst(geo_b));
}

//---------------------------------------------------------------------------//

class SimpleCmsTest
    : public GenericGeoParameterizedTest<GeantGeoTest, SimpleCmsGeoTest>
{
  protected:
    size_type num_track_slots() const override { return 2; }
};

//! Reusing a parent's track slot must not move its secondary
TEST_F(SimpleCmsTest, reused_parent_slot)
{
    auto parent = this->make_geo_track_view(TrackSlotId{0});
    auto secondary = this->make_geo_track_view(TrackSlotId{1});
    auto const& labels = this->volumes()->volume_labels();
    auto get_volume = [&labels](auto const& geo) {
        return to_string(labels.at(geo.volume_id()));
    };

    parent = this->make_initializer({50, 0, 0}, {1, 0, 0});
    EXPECT_EQ("si_tracker", get_volume(parent));

    auto init = this->make_initializer({50, 0, 0}, {0, 1, 0});
    init.parent = TrackSlotId{0};
    secondary = init;
    EXPECT_EQ("si_tracker", get_volume(secondary));

    // Start a new primary in the parent's slot
    parent = this->make_initializer({0, 0, 0}, {1, 0, 0});
    EXPECT_EQ("vacuum_tube", get_volume(parent));
    EXPECT_EQ("si_tracker", get_volume(secondary));

    // The next primary starts directly in the world volume
    parent = this->make_initializer({0, 0, 900}, {1, 0, 0});
    EXPECT_FALSE(parent.is_outside());
    EXPECT_EQ("world", get_volume(parent));
    EXPECT_EQ("si_tracker", get_volume(secondary));
}

TEST_F(SimpleCmsTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [], [], [], [], [], [ 1, 2, 3, 4, 5, 6 ] ],
"instance_to_volume": [ 6, 0, 1, 2, 3, 4, 5 ],
"volume_instances": [ "world_PV", "vacuum_tube_pv", "si_tracker_pv", "em_calorimeter_pv", "had_calorimeter_pv", "sc_solenoid_pv", "iron_muon_chambers_pv" ],
"volumes": [ "vacuum_tube", "si_tracker", "em_calorimeter", "had_calorimeter", "sc_solenoid", "fe_muon_chambers", "world" ],
"world": 6
})json",
        stream_to_string(*volumes));
}

TEST_F(SimpleCmsTest, model)
{
    auto result = this->summarize_model();
    GenericGeoModelInp ref;
    ref.detector.labels = {"si_tracker_sd", "em_calorimeter_sd"};
    ref.detector.volumes = {{1}, {2}};
    EXPECT_REF_EQ(ref, result);
}

TEST_F(SimpleCmsTest, trace)
{
    this->impl().test_trace();
}

TEST_F(SimpleCmsTest, detailed_track)
{
    ScopedLogStorer scoped_log_{&self_logger()};
    this->impl().test_detailed_tracking();
    EXPECT_TRUE(scoped_log_.empty()) << scoped_log_;
}

//---------------------------------------------------------------------------//
class SolidsTest
    : public GenericGeoParameterizedTest<GeantGeoTest, SolidsGeoTest>
{
};

TEST_F(SolidsTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(

        R"json({
"children": [ [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 ], [] ],
"instance_to_volume": [ 24, 0, 1, 2, 3, 4, 5, 6, 7, 25, 9, 10, 11, 16, 12, 18, 17, 15, 22, 21, 14, 19, 20, 13, 23 ],
"volume_instances": [ "World_PV", "box500_PV", "cone1_PV", "para1_PV", "sphere1_PV", "parabol1_PV", "trap1_PV", "trd1_PV", "reflNormal", "reflected@0", "reflected@1", "tube100_PV", "boolean1_PV", "orb1_PV", "polycone1_PV", "hype1_PV", "polyhedr1_PV", "tetrah1_PV", "arb8a_PV", "arb8b_PV", "ellipsoid1_PV", "elltube1_PV", "ellcone1_PV", "genPocone1_PV", "xtru1_PV" ],
"volumes": [ "box500", "cone1", "para1", "sphere1", "parabol1", "trap1", "trd1", "trd2", "", "trd3_also", "tube100", "boolean1", "polycone1", "genPocone1", "ellipsoid1", "tetrah1", "orb1", "polyhedr1", "hype1", "elltube1", "ellcone1", "arb8b", "arb8a", "xtru1", "World", "trd3_refl" ],
"world": 24
})json",
        stream_to_string(*volumes));
}

TEST_F(SolidsTest, output)
{
    GeoParamsOutput out(this->geometry());
    EXPECT_EQ("geometry", out.label());

    if (CELERITAS_UNITS == CELERITAS_UNITS_CGS)
    {
        auto actual = to_string(out);
        std::regex pattern(R"("",)");
        actual = std::regex_replace(actual, pattern, "");
        EXPECT_JSON_EQ(
            R"json({"_category":"internal","_label":"geometry","bbox":[[-600.0,-300.0,-75.0],[600.0,300.0,75.0]],"num_impl_volumes":26,"supports_safety":true})json",
            actual);
    }
}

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
    EXPECT_EQ(25, geo.impl_volume_id().unchecked_get());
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

    write_image(ImageParams{inp}, "g4-solids-xy-hi.jsonl");

    inp.lower_left[2] = inp.upper_right[2] = from_cm(-5);
    write_image(ImageParams{inp}, "g4-solids-xy-lo.jsonl");
}

//---------------------------------------------------------------------------//
using TilecalPlugTest
    = GenericGeoParameterizedTest<GeantGeoTest, TilecalPlugGeoTest>;

TEST_F(TilecalPlugTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(
        R"json({
"children": [ [], [ 2 ], [ 1 ] ],
"instance_to_volume": [ 2, 1, 0 ],
"volume_instances": [ "Tile_ITCModule_PV", "Tile_Plug1Module", "Tile_Absorber" ],
"volumes": [ "Tile_Absorber", "Tile_Plug1Module", "Tile_ITCModule" ],
"world": 2
})json"

        ,
        stream_to_string(*volumes));
}

TEST_F(TilecalPlugTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
using TransformedBoxTest
    = GenericGeoParameterizedTest<GeantGeoTest, TransformedBoxGeoTest>;

TEST_F(TransformedBoxTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(
        R"json({
"children": [ [], [], [ 3 ], [ 1, 2, 4 ] ],
"instance_to_volume": [ 3, 0, 2, 1, 0 ],
"volume_instances": [ "world_PV", "transrot", "default", "rot", "trans" ],
"volumes": [ "simple", "tiny", "enclosing", "world" ],
"world": 3
})json"

        ,
        stream_to_string(*volumes));
}

TEST_F(TransformedBoxTest, accessors)
{
    this->impl().test_accessors();
}

TEST_F(TransformedBoxTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
// Tiny gap is elided by construction
using TinyGapTest = GenericGeoParameterizedTest<GeantGeoTest, TinyGapGeoTest>;

TEST_F(TinyGapTest, reflect_after_push)
{
    this->impl().test_reflect_after_push();
}

//---------------------------------------------------------------------------//

using TwoBoxesTest = GenericGeoParameterizedTest<GeantGeoTest, TwoBoxesGeoTest>;

TEST_F(TwoBoxesTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(
        R"json({
"children": [ [], [ 1 ] ],
"instance_to_volume": [ 1, 0 ],
"volume_instances": [ "world_PV", "inner_PV" ],
"volumes": [ "inner", "world" ],
"world": 1
})json"

        ,
        stream_to_string(*volumes));
}

TEST_F(TwoBoxesTest, accessors)
{
    this->impl().test_accessors();
}

TEST_F(TwoBoxesTest, detailed_tracking)
{
    this->impl().test_detailed_tracking();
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

TEST_F(TwoBoxesTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
using ZnenvTest = GenericGeoParameterizedTest<GeantGeoTest, ZnenvGeoTest>;

TEST_F(ZnenvTest, volumes)
{
    auto volumes = this->geometry()->volumes();
    ASSERT_TRUE(volumes);
    EXPECT_JSON_EQ(
        R"json({
"children": [ [], [ 30 ], [], [ 32 ], [], [ 34 ], [], [ 36 ], [ 29, 31, 33, 35 ], [ 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 ], [ 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 ], [ 5, 6 ], [ 3, 4 ], [ 2 ], [ 1 ] ], "instance_to_volume": [ 14, 13, 12, 11, 11, 10, 10, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 1, 0, 3, 2, 5, 4, 7, 6 ],
"volume_instances": [ "World_PV", "WorldBoxPV", "ZNEU_1", "ZNTX_PV@0", "ZNTX_PV@1", "ZN1_PV@0", "ZN1_PV@1", "ZNSL_PV@0", "ZNSL_PV@1", "ZNSL_PV@2", "ZNSL_PV@3", "ZNSL_PV@4", "ZNSL_PV@5", "ZNSL_PV@6", "ZNSL_PV@7", "ZNSL_PV@8", "ZNSL_PV@9", "ZNSL_PV@10", "ZNST_PV@0", "ZNST_PV@1", "ZNST_PV@2", "ZNST_PV@3", "ZNST_PV@4", "ZNST_PV@5", "ZNST_PV@6", "ZNST_PV@7", "ZNST_PV@8", "ZNST_PV@9", "ZNST_PV@10", "ZNG1_1", "ZNF1_1", "ZNG2_1", "ZNF2_1", "ZNG3_1", "ZNF3_1", "ZNG4_1", "ZNF4_1" ],
"volumes": [ "ZNF1", "ZNG1", "ZNF2", "ZNG2", "ZNF3", "ZNG3", "ZNF4", "ZNG4", "ZNST", "ZNSL", "ZN1", "ZNTX", "ZNEU", "ZNENV", "World" ],
"world": 14
})json"

        ,
        stream_to_string(*volumes));
}

TEST_F(ZnenvTest, trace)
{
    this->impl().test_trace();
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
