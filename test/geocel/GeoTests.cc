//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/GeoTests.cc
//---------------------------------------------------------------------------//
#include "GeoTests.hh"

#include <algorithm>
#include <cmath>
#include <string_view>

#include "corecel/Config.hh"

#include "corecel/OpaqueIdUtils.hh"
#include "corecel/ScopedLogStorer.hh"
#include "corecel/cont/Range.hh"
#include "corecel/io/Logger.hh"
#include "corecel/io/StreamUtils.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/Turn.hh"
#include "corecel/sys/Version.hh"
#include "geocel/BoundingBox.hh"
#include "geocel/CheckedGeoTrackView.hh"
#include "geocel/GeoParamsInterface.hh"
#include "geocel/Types.hh"
#include "geocel/UniqueVolumeToString.hh"
#include "geocel/VolumeParams.hh"
#include "geocel/VolumePathAccumulator.hh"

#include "GenericGeoResults.hh"
#include "GenericGeoTestInterface.hh"
#include "TestMacros.hh"
#include "UnitUtils.hh"
#include "gtest/gtest-spi.h"

using namespace celeritas::literals;

/*!
 * Allow a statement to skip the test when using a certain geometry.
 *
 * Run \c STATEMENT. If and only if \c COND is true, the statement should
 * throw a CheckedGeoError.
 */
#define SHOULD_FAIL_WHEN(STATEMENT, COND) \
    do \
    { \
        bool threw_{false}; \
        try \
        { \
            STATEMENT; \
        } \
        catch (::celeritas::CheckedGeoError const& e) \
        { \
            threw_ = true; \
            if (COND) \
            { \
                CELER_LOG(debug) \
                    << "Ignored expected failure: " << e.details().what; \
            } \
            else \
            { \
                ADD_FAILURE() << "'" << #STATEMENT \
                              << "' failed unexpectedly: " << e.what(); \
            } \
        } \
        catch (std::exception const& e) \
        { \
            threw_ = true; \
            FAIL() << "'" << #STATEMENT \
                   << "' failed unexpectedly: " << e.what(); \
        } \
\
        EXPECT_EQ(COND, threw_); \
    } while (0)

namespace celeritas
{
namespace test
{
namespace
{
//---------------------------------------------------------------------------//
Version vecgeom_version()
{
    static auto const result = Version::from_package("vecgeom");
    return result;
}
Version geant4_version()
{
    static auto const result = Version::from_package("geant4");
    return result;
}

BoundingBox<> calc_expected_bbox(std::string_view geo_type, Real3 lo, Real3 hi)
{
    if (geo_type == "VecGeom")
    {
        // VecGeom bumps bounding boxes
        lo -= 0.001;
        hi += 0.001;
    }
    return BoundingBox<>{lo, hi};
}

void fixup_orange(GenericGeoTestInterface const& interface,
                  GenericGeoTrackingResult& ref,
                  GenericGeoTrackingResult& result,
                  std::string_view world_name = "world")
{
    if (interface.geometry_type() != "ORANGE")
        return;

    // Delete within-world safeties
    Array const sizes{ref.volumes.size(),
                      result.volumes.size(),
                      result.halfway_safeties.size(),
                      ref.halfway_safeties.size()};
    for (auto i : range(*std::min_element(sizes.begin(), sizes.end())))
    {
        if (ref.volumes[i] == world_name)
        {
            result.halfway_safeties[i] = 0;
            ref.halfway_safeties[i] = 0;
        }
    }
}

void delete_orange_safety(GenericGeoTestInterface const& interface,
                          GenericGeoTrackingResult& ref,
                          GenericGeoTrackingResult& result)
{
    if (interface.geometry_type() != "ORANGE")
        return;

    ref.halfway_safeties.clear();
    result.halfway_safeties.clear();
}

bool is_g4_usolid(std::string_view geo_type)
{
    return CELERITAS_GEANT4_USOLIDS && geo_type == "Geant4";
}

bool uses_vg_solids(std::string_view geo_type)
{
    return is_g4_usolid(geo_type) || geo_type == "VecGeom";
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
// ATLAS HGTD
//---------------------------------------------------------------------------//
void AtlasHgtdGeoTest::test_trace() const
{
    auto tol = test_->tracking_tol();
    if (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
    {
        // Tracking errors at most distances: 5e-6 ~ 2e-4
        tol.distance = 5e-4;
    }
    {
        SCOPED_TRACE("+z");
        auto result = test_->track({12.5, 0, -2600}, {0, 0, 1}, tol, 50);
        GenericGeoTrackingResult ref;
        ref.volumes = {
            "Atlas",  "HGTD",   "SPlate", "HGTD", "SPlate", "HGTD",   "SPlate",
            "HGTD",   "SPlate", "HGTD",   "ITK",  "HGTD",   "SPlate", "HGTD",
            "SPlate", "HGTD",   "SPlate", "HGTD", "SPlate", "HGTD",   "Atlas",
        };
        ref.volume_instances = {
            "Atlas_PV",   "HGTD", "SPlate_7@1", "HGTD", "SPlate_6@1", "HGTD",
            "SPlate_5@1", "HGTD", "SPlate_4@1", "HGTD", "ITK",        "HGTD",
            "SPlate_4@0", "HGTD", "SPlate_5@0", "HGTD", "SPlate_6@0", "HGTD",
            "SPlate_7@0", "HGTD", "Atlas_PV",
        };
        ref.distances = {
            2245.5, 6.75, 0.1, 0.6, 0.1, 1.7, 0.1, 0.6, 0.1,  2.45,   684,
            2.45,   0.1,  0.6, 0.1, 1.7, 0.1, 0.6, 0.1, 6.75, 2250.1,
        };
        ref.halfway_safeties = {
            771.8918204645,
            1.5,
            0.05,
            0.3,
            0.05,
            0.85,
            0.05,
            0.3,
            0.05,
            1.225,
            9.62,
            1.225,
            0.05,
            0.3,
            0.05,
            0.85,
            0.05,
            0.3,
            0.05,
            1.5,
            769.72940862358,
        };
        ref.bumps = {};
        delete_orange_safety(*test_, ref, result);

        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("+z near trouble");
        auto result = test_->track({24, 18, 300}, {0, 0, 1}, tol, 50);
        GenericGeoTrackingResult ref;
        ref.volumes = {
            "ITK",
            "HGTD",
            "SPlate",
            "HGTD",
            "SPlate",
            "HGTD",
            "SPlate",
            "HGTD",
            "SPlate",
            "HGTD",
            "Atlas",
        };
        ref.volume_instances = {
            "ITK",
            "HGTD",
            "SPlate_4@0",
            "HGTD",
            "SPlate_5@0",
            "HGTD",
            "SPlate_6@0",
            "HGTD",
            "SPlate_7@0",
            "HGTD",
            "Atlas_PV",
        };
        ref.distances = {
            42,  // enter HGTD at z=342
            2.45,  // enter HGTDSupportPlate at z=344.45
            0.1,  // leave into HGTD at z=344.55
            0.6,
            0.1,
            1.7,
            0.1,
            0.6,
            0.1,
            6.75,
            2250.1,
        };
        ref.halfway_safeties = {
            21,
            1.225,
            0.05,
            0.3,
            0.05,
            0.85,
            0.05,
            0.3,
            0.05,
            3.375,
            763.93626206641,
        };
        ref.bumps = {};
        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }

    {
        // See https://github.com/celeritas-project/celeritas/issues/1902
        // in HGTD::HGTDSupportPlate, on boundary, taking small step
        SCOPED_TRACE("tangent at far away point");

        auto tol = test_->tracking_tol();
        tol.distance = 1e-7;

        Real3 pos{24.097769534015998, 17.956803215217408, 344.45};
        Real3 dir{
            0.5784236876658104, 0.8157365000698582, -9.290358099212079e-7};
        axpy(-1_r, dir, &pos);

        // With single precision, the ~1e-6 offset above the SPlate's lower
        // face (z=344.45) is lost, so ORANGE initializes exactly on that face
        // heading downward (out of SPlate)
        bool const starts_on_face = test_->geometry_type() == "ORANGE"
                                    && CELERITAS_REAL_TYPE
                                           == CELERITAS_REAL_TYPE_FLOAT;
        if (starts_on_face)
        {
            auto up_view = test_->make_geo_track_view_interface();
            *up_view = test_->make_initializer(pos, dir);
            EXPECT_EQ(GeoStatus::boundary_out, up_view->geo_status());
            // Distances are only accurate to a few float ULP
            tol = test_->tracking_tol();
        }

        auto result = test_->track(pos, dir, tol, /* max steps = */ 10);

        GenericGeoTrackingResult ref;
        ref.volumes = {"SPlate", "HGTD", "ITK", "Atlas"};
        ref.volume_instances = {"SPlate_4@0", "HGTD", "ITK", "Atlas_PV"};
        ref.distances = {
            1.0000000238587, 81.021892625066, 4.8164185705351, 1305.6446868933};
        ref.halfway_safeties = {
            4.6451791604341e-07,
            2.4499623638801,
            2.3998244128449,
            652.50340341824,
        };
        ref.dot_normal
            = {9.2903580992121e-07, 0.99644211932289, 0.99673389979137};
        ref.bumps = {};
        if (starts_on_face)
        {
            // Track never enters SPlate: first distance is SPlate + HGTD
            ref.volumes = {"HGTD", "ITK", "Atlas"};
            ref.volume_instances = {"HGTD", "ITK", "Atlas_PV"};
            ref.distances = {82.021892648925, 4.8164185705351, 1305.6446868933};
            ref.dot_normal = {0.99644211932289, 0.99673389979137};
        }
        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
void AtlasHgtdGeoTest::test_volume_stack() const
{
    std::vector<std::string> all_stacks;

    Real3 const dir{
        0.5784236876658104, 0.8157365000698582, -9.290358099212079e-7};

    for (real_type dx : {-1.0, -1e-3, -1e-5, 1e-5, 1e-3, 1.0})
    {
        // Near z=344.45 is inside HGTDSupportPlate
        Real3 pos{24.097769534015998, 17.956803215217408, 344.45};
        axpy(dx, dir, &pos);

        auto result = test_->volume_stack(pos);
        all_stacks.emplace_back(to_string(join(result.volume_instances.begin(),
                                               result.volume_instances.end(),
                                               ",")));
    }

    // NOTE: Geant4 returns SPlate for dx=1e-6, whereas VecGeom returns HGTD
    std::vector<std::string> expected_all_stacks = {
        "Atlas_PV,ITK,HGTD,SPlate_4@0",
        "Atlas_PV,ITK,HGTD,SPlate_4@0",
        "Atlas_PV,ITK,HGTD,SPlate_4@0",
        "Atlas_PV,ITK,HGTD",
        "Atlas_PV,ITK,HGTD",
        "Atlas_PV,ITK,HGTD",
    };
    if (test_->geometry_type() == "Geant4")
    {
        // Geant4 navigation (probably "skin" checks) overpredicts the
        // volume extents
        expected_all_stacks[3] = expected_all_stacks.front();
    }
    if (test_->geometry_type() == "VecGeom")
    {
        expected_all_stacks[3] = expected_all_stacks.front();
        expected_all_stacks[4] = expected_all_stacks.front();
    }
    if (test_->geometry_type() == "ORANGE"
        && CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
    {
        // With single precision, every point rounds to exactly z=344.45, the
        // lower face of SPlate; heading +z puts each one inside SPlate
        std::fill(expected_all_stacks.begin(),
                  expected_all_stacks.end(),
                  expected_all_stacks.front());
    }

    EXPECT_VEC_EQ(expected_all_stacks, all_stacks);
}

void AtlasHgtdGeoTest::test_detailed_tracking() const
{
    if (test_->geometry_type() == "ORANGE"
        && CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
    {
        GTEST_SKIP() << "Starting point inside SPlate rounds onto its lower "
                        "face with single precision";
    }

    {
        // See https://github.com/celeritas-project/celeritas/issues/1902
        SCOPED_TRACE("almost tangent at large Z");
        auto geo = test_->make_checked_track_view();
        geo = test_->make_initializer(
            {23.51934584635, 17.141066715148, 344.45000092904},
            {0.5784236876658104, 0.8157365000698582, -9.290358099212079e-7});
        ASSERT_EQ(GeoStatus::interior, geo.geo_status());
        EXPECT_EQ("SPlate", test_->volume_name(geo));
        EXPECT_EQ(GeoStatus::interior, geo.geo_status());

        // Find next boundary
        auto next = geo.find_next_step(from_cm(2.0));
        EXPECT_SOFT_NEAR(1.0_r, to_cm(next.distance), 1e-5_r);
        EXPECT_TRUE(next.boundary);
        geo.move_to_boundary();
        EXPECT_SOFT_EQ(344.45_r, to_cm(geo.pos()[2]));
        EXPECT_EQ("SPlate", test_->volume_name(geo));
        EXPECT_TRUE(geo.is_on_boundary());
        geo.cross_boundary();
        EXPECT_EQ("HGTD", test_->volume_name(geo));
        EXPECT_TRUE(geo.is_on_boundary());

        // Suppose safety distance results in small step limit
        next = geo.find_next_step(from_cm(5e-9));
        EXPECT_SOFT_EQ(5e-9_r, to_cm(next.distance));
        geo.move_internal(from_cm(5e-9));
        EXPECT_EQ(GeoStatus::interior, geo.geo_status());
        EXPECT_EQ("HGTD", test_->volume_name(geo));

        // Should be able to continue stepping as normal
        next = geo.find_next_step(from_cm(1e-6_r));
        EXPECT_SOFT_EQ(1e-6_r, to_cm(next.distance));
        EXPECT_FALSE(next.boundary);
        EXPECT_EQ(GeoStatus::interior, geo.geo_status());
        EXPECT_EQ("HGTD", test_->volume_name(geo));
    }
}

//---------------------------------------------------------------------------//
// CMS EE
//! Test geometry accessors
void CmsEeBackDeeGeoTest::test_accessors() const
{
    auto const& geo = *test_->geometry_interface();

    auto expected_bbox = calc_expected_bbox(
        test_->geometry_type(), {0., -177.5, 359.5}, {177.5, 177.5, 399.6});
    auto const& bbox = geo.bbox();
    EXPECT_VEC_NEAR(expected_bbox.lower(), to_cm(bbox.lower()), 1e-10_r);
    EXPECT_VEC_SOFT_EQ(expected_bbox.upper(), to_cm(bbox.upper()));
}

//---------------------------------------------------------------------------//
void CmsEeBackDeeGeoTest::test_trace() const
{
    {
        SCOPED_TRACE("+z top");
        auto result = test_->track({50, 0.1, 360.1}, {0, 0, 1});

        GenericGeoTrackingResult ref;
        ref.volumes = {"EEBackPlate", "EEBackQuad"};
        ref.volume_instances = {"EEBackPlate@0", "EEBackQuad@0"};
        ref.distances = {5.4, 34.1};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {0.1, 0.1};

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("+z bottom");
        auto result = test_->track({50, -0.1, 360.1}, {0, 0, 1});

        GenericGeoTrackingResult ref;
        ref.volumes = {"EEBackPlate_refl", "EEBackQuad_refl"};
        ref.volume_instances = {"EEBackPlate@1", "EEBackQuad@1"};
        ref.distances = {5.4, 34.1};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {0.099999999999956, 0.099999999999953};

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// CMSE
//---------------------------------------------------------------------------//
void CmseGeoTest::test_trace() const
{
    // In single precision ORANGE misplaces the thin BEAM volume near z=-167.9
    // cm: reinitializing at the midpoint of the step changes the volume from
    // CMSE to BEAM, so the track has an extra "CMSE" step (16 instead of 15)
    // with different safeties. The trace helper reports that as a test
    // failure, so it can't be recorded as a reference result.
    // TODO: investigate the single-precision ORANGE tracking error
    bool const known_float_error = test_->geometry_type() == "ORANGE"
                                   && CELERITAS_REAL_TYPE
                                          == CELERITAS_REAL_TYPE_FLOAT;
    if (!known_float_error)
    {
        SCOPED_TRACE("Center +z");
        auto result = test_->track({0, 0, -4000}, {0, 0, 1});
        // clang-format off
        GenericGeoTrackingResult ref;
        ref.volumes = {"CMStoZDC", "BEAM3", "BEAM2", "BEAM1", "BEAM", "BEAM",
            "BEAM1", "BEAM2", "BEAM3", "CMStoZDC", "CMSE", "ZDC", "CMSE",
            "ZDCtoFP420", "CMSE",};
        ref.volume_instances = {"CMStoZDC@1", "BEAM3@1", "BEAM2@1", "BEAM1@1",
            "BEAM@1", "BEAM@0", "BEAM1@0", "BEAM2@0", "BEAM3@0", "CMStoZDC@0",
            "CMSE", "ZDC@0", "CMSE", "ZDCtoFP420@0", "CMSE",};
        ref.distances = {1300, 1096.95, 549.15, 403.9, 650, 650, 403.9, 549.15,
            1096.95, 11200, 10, 180, 910, 24000, 6000,};
        ref.dot_normal = {}; // All normals are along track dir
        ref.halfway_safeties = {100, 2.15, 10.302730220674, 13.023518051921,
            6.95, 6.95, 13.023518051922, 10.302730220675, 2.15, 100, 5, 8, 100,
            100, 100,};
        if (test_->geometry_type() == "ORANGE")
        {
            // ORANGE's safety is a conservative (smaller) estimate
            ref.halfway_safeties = {100, 2.15, 0.524999999999864,
                12.6104905690982, 2.87497929001819, 2.87497929001819,
                12.6104905690982, 0.524999999999864, 2.15, 100, 2.15, 8, 2.15,
                100, 2.15,};
        }
        // clang-format on

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    else
    {
        // The trace helper reports failures with GoogleTest rather than
        // throwing, so capture them and make sure that the known error is
        // still present (this will start failing when it's fixed)
        SCOPED_TRACE("Center +z (known single-precision error)");
        testing::TestPartResultArray failures;
        {
            testing::ScopedFakeTestPartResultReporter intercept{
                testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &failures};
            test_->track({0, 0, -4000}, {0, 0, 1});
        }
        EXPECT_GT(failures.size(), 0)
            << "ORANGE single-precision tracking error no longer occurs: "
               "remove the special case";
    }
    {
        SCOPED_TRACE("Offset +z");
        auto result = test_->track({30, 30, -4000}, {0, 0, 1});
        // clang-format off
        GenericGeoTrackingResult ref;
        ref.volumes = {"CMStoZDC", "OQUA", "VCAL", "OQUA", "CMSE", "TotemT1",
            "CMSE", "MUON", "CALO", "Tracker", "CALO", "MUON", "CMSE",
            "TotemT1", "CMSE", "OQUA", "VCAL", "OQUA", "CMStoZDC", "CMSE",
            "ZDCtoFP420", "CMSE",};
        ref.volume_instances = {"CMStoZDC@1", "OQUA@1", "VCAL@1", "OQUA@1",
            "CMSE", "TotemT1@1", "CMSE", "MUON", "CALO", "Tracker", "CALO",
            "MUON", "CMSE", "TotemT1@0", "CMSE", "OQUA@0", "VCAL@0", "OQUA@0",
            "CMStoZDC@0", "CMSE", "ZDCtoFP420@0", "CMSE",};
        ref.distances = {1300, 1419.95, 165.1, 28.95, 36, 300.1,
            94.858988388759, 100.94101161124, 260.9, 586.4, 260.9,
            100.94101161124, 94.858988388759, 300.1, 36, 28.95, 165.1, 1419.95,
            11200, 1100, 24000, 6000,};
        ref.dot_normal = {1, 1, 1, 1, 1, 1, 0.98776296532907, 1, 1, 1, 1,
            0.98776296532907, 1, 1, 1, 1, 1, 1, 1, 1, 1,};
        ref.halfway_safeties = {57.573593128807, 40.276406871193,
            29.931406871193, 14.475, 18, 28.702447147997, 29.363145173005,
            32.665765921596, 34.260814069425, 39.926406871193, 34.260814069425,
            32.665765921596, 29.363145173005, 28.702447147997, 18, 14.475,
            29.931406871193, 40.276406871193, 57.573593128807, 57.573593128807,
            57.573593128807, 57.573593128807,};
        if (test_->geometry_type() == "ORANGE")
        {
            // ORANGE's safety is a conservative (smaller) estimate
            ref.halfway_safeties = {57.573593128807, 9.42640687119285,
                29.931406871193, 9.42640687119285, 1.56052110445065,
                28.702447147997, 6.81599084858085, 18.6886412210286,
                19.7264068711929, 37.1281744211302, 19.7264068711929,
                18.6886412210286, 6.81599084858084, 28.702447147997,
                1.56052110445065, 9.42640687119285, 29.931406871193,
                9.42640687119285, 57.573593128807, 3.89924655263734,
                57.573593128807, 9.42640687119285,};
            if (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
            {
                // Single-precision differences
                ref.halfway_safeties[5] = 18.9933853_r;
                ref.halfway_safeties[19] = 3.89942598_r;
            }
        }
        // clang-format on
        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Across muon");
        auto result = test_->track({-1000, 0, -48.5}, {1, 0, 0});
        // clang-format off
        GenericGeoTrackingResult ref;
        ref.volumes = {"OCMS", "MUON", "CALO", "Tracker", "CMSE", "BEAM",
            "CMSE", "Tracker", "CALO", "MUON", "OCMS",};
        ref.volume_instances = {"OCMS_PV", "MUON", "CALO", "Tracker", "CMSE",
            "BEAM@1", "CMSE", "Tracker", "CALO", "MUON", "OCMS_PV",};
        ref.distances = {170, 535, 171.7, 120.8, 0.15673306650251,
            4.6865338669951, 0.15673306650247, 120.8, 171.7, 535, 920,};
        ref.dot_normal = {1, 1, 1, 1, 0.99999815098379, 0.99999815098379, 1, 1,
            1, 1,};
        ref.halfway_safeties = {85, 267.5, 85.85, 60.4, 0.078366388350267,
            2.343262600759, 0.078366388350244, 60.4, 85.85, 267.5, 460,};
        if (test_->geometry_type() == "ORANGE")
        {
            // ORANGE's safety is a conservative (smaller) estimate
            ref.halfway_safeties = {85, 267.5, 85.85, 55.4898826855437,
                0.078366388350267, 0.523861473933185, 0.078366388350244,
                55.4898826855437, 85.85, 267.5, 460,};
            if (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
            {
                // Single-precision differences
                ref.halfway_safeties[4] = 0.077098392_r;
                ref.halfway_safeties[6] = 0.077098392_r;
            }
        }
        // clang-format on
        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Differs between G4/VG");
        auto result = test_->track({0, 0, 1328.0}, {1, 0, 0});
        GenericGeoTrackingResult ref;
        ref.volumes = {"BEAM2", "OQUA", "CMSE", "OCMS"};
        ref.volume_instances = {"BEAM2@0", "OQUA@0", "CMSE", "OCMS_PV"};
        ref.distances = {12.495, 287.505, 530, 920};
        ref.dot_normal = {};  // All normals are along track dir
        ref.halfway_safeties = {6.2475, 47.95, 242, 460};
        if (test_->geometry_type() == "ORANGE")
        {
            // ORANGE's safety is a conservative (smaller) estimate
            ref.halfway_safeties = {1, 1, 1, 460};
        }
        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

/*!
 * Replicate a field propagation step that crosses a surface and then finds
 * another surface closer than the "bump" distance.
 *
 * These calls were taken from the radius-10 track of the field propagator
 * \c CmseTest.coarse test (run with \c CELER_LOG_GEO=debug ). The track
 * crosses into CMSE, changes direction (as the propagator does for every
 * substep), and finds a boundary 2e-5 cm away no matter how short the
 * substep. The propagator gives up after halving the substep and bumps the
 * track by 1e-4 cm, which doesn't increase the safety.
 *
 * \par Where the bump comes from
 * The bump is not part of the geometry: it is done by \c FieldPropagator
 * when a substep makes zero progress (\c result.distance == 0 ), by moving
 * the track \c bump_distance() along its direction and calling \c
 * move_internal . That distance is \c delta_intersection * 0.1 , where \c
 * delta_intersection is a \c FieldDriverOptions parameter. Its default is
 * 1e-4 mm, but the field propagator \c CmseTest.coarse sets it to 1e-3 cm,
 * so the 1e-4 cm bump used below is 10% of that. The geometry track view only
 * reports what happened after \c move_internal ; the checked track view
 * warns if the safety didn't increase.
 *
 * \par Known behavior
 * VecGeom's checked track view logs a warning ("Moved internally from boundary
 * but safety didn't increase") for the bump, and the field propagator needs
 * many bumps while it passes this point. Geant4's safety does increase after
 * the bump, so it doesn't warn. This is a property of the VecGeom navigation
 * near this surface, not of the boundary crossing. The reference for
 * \c FieldPropagator \c CmseTest.coarse records the resulting extra boundary
 * crossings and warnings for VecGeom.
 */
void CmseGeoTest::test_reentrant_bump() const
{
    if (CELERITAS_REAL_TYPE != CELERITAS_REAL_TYPE_DOUBLE)
    {
        GTEST_SKIP() << "Positions are only valid in double precision";
    }

    // NOTE: scoped log must precede geo track view
    ScopedLogStorer scoped_log_{&celeritas::self_logger(), LogLevel::warning};
    auto geo = test_->make_checked_track_view();
    geo.check_zero_distance(false);

    Real3 const dir_start{
        0.65442409814302316, -0.26766791435116249, 0.70716545970274136};
    Real3 const dir_cross{
        0.65646877558431371, -0.26262273170725403, 0.70716196693080957};
    Real3 const dir_after{
        0.68956090951943017, -0.14853547701659869, 0.70883211279553904};

    geo = test_->make_initializer(
        {10.215337872331704, -6.5237371559454678, 796.81396562978546},
        dir_start);
    ASSERT_FALSE(geo.is_outside());
    EXPECT_EQ(GeoStatus::interior, geo.geo_status());
    EXPECT_EQ("BEAM1", test_->volume_name(geo));

    // Move to the boundary and change to the direction at the end of the
    // substep
    auto next = geo.find_next_step(from_cm(0.155));
    ASSERT_TRUE(next.boundary);
    EXPECT_SOFT_NEAR(0.15396207321008_r, to_cm(next.distance), 1e-8_r);
    geo.move_to_boundary();
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    geo.set_dir(dir_cross);
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());

    // Cross, then start the next substep along a different direction
    geo.cross_boundary();
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    EXPECT_EQ("CMSE", test_->volume_name(geo));
    geo.set_dir(dir_after);
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());

    // Another surface is found extremely close, regardless of the substep
    // length
    for (double step :
         {3.361, 1.684, 0.8427, 0.4219, 0.1062, 0.02731, 0.001002})
    {
        next = geo.find_next_step(from_cm(step));
        EXPECT_TRUE(next.boundary) << step;
        EXPECT_SOFT_NEAR(2.2e-5_r, to_cm(next.distance), 0.05_r) << step;
    }

    // Bump along the substep direction
    EXPECT_TRUE(scoped_log_.empty()) << scoped_log_;
    geo.set_dir(dir_cross);
    Real3 pos = geo.pos();
    axpy(from_cm(1e-4), dir_cross, &pos);
    geo.move_internal(pos);
    EXPECT_EQ(GeoStatus::interior, geo.geo_status());
    if (test_->geometry_type() == "VecGeom"
        || (CELERITAS_GEANT4_USOLIDS && test_->geometry_type() == "Geant4"))
    {
        // The bump doesn't leave the surface's tolerance (for Geant4, only
        // when using VecGeom solids): the checked track view warns that the
        // safety didn't increase
        EXPECT_EQ(1, scoped_log_.messages().size()) << scoped_log_;
    }
    else
    {
        EXPECT_TRUE(scoped_log_.empty()) << scoped_log_;
    }
}

//---------------------------------------------------------------------------//
// DUNE CRYOSTAT
//---------------------------------------------------------------------------//
void DuneCryostatGeoTest::test_locate_point() const
{
    auto get_stack = [t = this->test_](Real3 const& pos) {
        auto result = t->volume_stack(pos);
        return stream_to_string(join(result.volume_instances.begin(),
                                     result.volume_instances.end(),
                                     "/"));
    };
    EXPECT_EQ("volDetEnclosure_PV/volCryostat_PV/volOpDetSensitive_0-0-0_PV",
              get_stack({-0.05, -712.31875, -535.175}));
    EXPECT_EQ("volDetEnclosure_PV/volCryostat_PV/volOpDetSensitive_0-0-1_PV",
              get_stack({-0.05, -712.31875, -486.375}));
    EXPECT_EQ("volDetEnclosure_PV/volCryostat_PV/volOpDetSensitive_0-0-2_PV",
              get_stack({-0.05, -712.31875, -423.575}));
    EXPECT_EQ("volDetEnclosure_PV/volCryostat_PV/volOpDetSensitive_0-0-3_PV",
              get_stack({-0.05, -712.31875, -374.775}));
}

//---------------------------------------------------------------------------//
// FOUR LEVELS
//---------------------------------------------------------------------------//
//! Test geometry accessors
void FourLevelsGeoTest::test_accessors() const
{
    auto const& geo = *test_->geometry_interface();

    auto expected_bbox = calc_expected_bbox(
        test_->geometry_type(), {-24., -24., -24.}, {24., 24., 24.});
    auto const& bbox = geo.bbox();
    EXPECT_VEC_SOFT_EQ(expected_bbox.lower(), to_cm(bbox.lower()));
    EXPECT_VEC_SOFT_EQ(expected_bbox.upper(), to_cm(bbox.upper()));
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_consecutive_compute() const
{
    auto geo = test_->make_checked_track_view();
    geo = test_->make_initializer({-9, -10, -10}, {1, 0, 0});
    ASSERT_EQ(GeoStatus::interior, geo.geo_status());
    ASSERT_NE(VolumeId{}, geo.volume_id());
    EXPECT_EQ("Shape2", test_->volume_name(geo));
    EXPECT_EQ(GeoStatus::interior, geo.geo_status());

    auto next = geo.find_next_step(from_cm(10.0));
    EXPECT_SOFT_EQ(4.0, to_cm(next.distance));
    EXPECT_SOFT_NEAR(4.0, to_cm(geo.find_safety()), 1e-5_r);

    next = geo.find_next_step(from_cm(10.0));
    EXPECT_SOFT_EQ(4.0, to_cm(next.distance));
    EXPECT_SOFT_NEAR(4.0, to_cm(geo.find_safety()), 1e-5_r);

    // Find safety from a freshly initialized state
    geo = {from_cm({-9, -10, -10}), {1, 0, 0}};
    EXPECT_SOFT_NEAR(4.0, to_cm(geo.find_safety()), 1e-5_r);
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_detailed_tracking() const
{
    auto geo = test_->make_checked_track_view();
    auto const& bbox = test_->geometry_interface()->bbox();
    real_type const max_distance = distance(bbox.lower(), bbox.upper());

    Propagation next;
    {
        SCOPED_TRACE("rightward along corner");
        geo = test_->make_initializer({-10, -10, -10}, {1, 0, 0});
        ASSERT_EQ(GeoStatus::interior, geo.geo_status());
        ASSERT_NE(VolumeId{}, geo.volume_id());
        EXPECT_EQ("Shape2", test_->volume_name(geo));
        EXPECT_EQ(GeoStatus::interior, geo.geo_status());

        // Check for surfaces up to a distance of 4 units away
        ASSERT_NO_THROW(next = geo.find_next_step(from_cm(4.0)));
        EXPECT_SOFT_EQ(4.0, to_cm(next.distance));
        EXPECT_FALSE(next.boundary);
        ASSERT_NO_THROW(next = geo.find_next_step(from_cm(4.0)));
        EXPECT_SOFT_EQ(4.0, to_cm(next.distance));
        EXPECT_FALSE(next.boundary);
        geo.move_internal(from_cm(3.5));
        EXPECT_EQ(GeoStatus::interior, geo.geo_status());

        // Find one a bit further, then move to it
        ASSERT_NO_THROW(next = geo.find_next_step(from_cm(4.0)));
        EXPECT_SOFT_EQ(1.5, to_cm(next.distance));
        EXPECT_TRUE(next.boundary);
        geo.move_to_boundary();
        EXPECT_TRUE(geo.is_on_boundary());
        EXPECT_EQ("Shape2", test_->volume_name(geo));
        EXPECT_VEC_SOFT_EQ((Real3{1, 0, 0}), geo.normal());
        EXPECT_TRUE(geo.is_on_boundary()) << geo.normal();

        // Now cross it
        ASSERT_NO_THROW(geo.cross_boundary());
        EXPECT_EQ("Shape1", test_->volume_name(geo));
        EXPECT_TRUE(geo.is_on_boundary());
        // TODO: fix for Geant4
        if (test_->geometry_type() != "Geant4")
        {
            EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());
            EXPECT_TRUE(geo.is_on_boundary()) << geo.normal();
        }

        // Find the next boundary and make sure that nearer distances aren't
        // accepted
        ASSERT_NO_THROW(next = geo.find_next_step(max_distance));
        EXPECT_SOFT_EQ(1.0, to_cm(next.distance));
        EXPECT_TRUE(next.boundary);
        EXPECT_TRUE(geo.is_on_boundary());
        ASSERT_NO_THROW(next = geo.find_next_step(from_cm(0.5)));
        EXPECT_SOFT_EQ(0.5, to_cm(next.distance));
        EXPECT_FALSE(next.boundary);
    }
    {
        SCOPED_TRACE("inside out");
        geo = test_->make_initializer({-23.5, 6.5, 6.5}, {-1, 0, 0});
        ASSERT_EQ(GeoStatus::interior, geo.geo_status());
        ASSERT_NE(VolumeId{}, geo.volume_id());
        EXPECT_EQ("World", test_->volume_name(geo));

        ASSERT_NO_THROW(next = geo.find_next_step(from_cm(2)));
        EXPECT_SOFT_EQ(0.5, to_cm(next.distance));
        EXPECT_TRUE(next.boundary);

        geo.move_to_boundary();
        EXPECT_FALSE(geo.is_outside());
        EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), geo.normal());
        ASSERT_NO_THROW(geo.cross_boundary());
        EXPECT_TRUE(geo.is_outside());
    }
    {
        SCOPED_TRACE("unique volume names");
        geo = test_->make_initializer({10.0, 10.0, 10.0}, {1, 0, 0});
        EXPECT_EQ("World_PV/env1/Shape1/Shape2",
                  test_->unique_volume_name(geo));
        geo.find_next_step(max_distance);
        geo.move_to_boundary();
        geo.cross_boundary();

        EXPECT_EQ("World_PV/env1/Shape1", test_->unique_volume_name(geo));
        geo.find_next_step(max_distance);
        geo.move_to_boundary();
        geo.cross_boundary();

        EXPECT_EQ("World_PV/env1", test_->unique_volume_name(geo));
        geo.find_next_step(max_distance);
        geo.move_to_boundary();
        geo.cross_boundary();

        EXPECT_EQ("World_PV", test_->unique_volume_name(geo));
        geo.find_next_step(max_distance);
        geo.move_to_boundary();
        geo.cross_boundary();

        EXPECT_EQ("[OUTSIDE]", test_->unique_volume_name(geo));
    }
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_reentrant() const
{
    auto geo = test_->make_checked_track_view();
    SCOPED_TRACE("reentrant boundary");

    // Start inside box "Shape1" in the gap outside sphere "Shape2"
    geo = test_->make_initializer({15.5, 10, 10}, {-1, 0, 0});
    ASSERT_EQ(GeoStatus::interior, geo.geo_status());
    ASSERT_NE(VolumeId{}, geo.volume_id());
    EXPECT_EQ("Shape1", test_->volume_name(geo));

    // Check for surfaces: we should hit the outside of the sphere Shape2
    Propagation next;
    ASSERT_NO_THROW(next = geo.find_next_step(from_cm(1.0)));
    EXPECT_SOFT_EQ(0.5, to_cm(next.distance));
    // Move left to the boundary but scatter perpendicularly, tangent
    // upward to the sphere (which is convex at this point)
    geo.move_to_boundary();
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());
    EXPECT_TRUE(geo.is_on_boundary());

    // Enter the sphere
    ASSERT_NO_THROW(geo.cross_boundary());
    ASSERT_EQ("Shape2", test_->volume_name(geo));
    EXPECT_TRUE(geo.is_on_boundary());

    // Make reentrant again and cross (rightward)
    geo.set_dir(Real3{1, 0, 0});
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_NO_THROW(geo.cross_boundary());
    EXPECT_TRUE(geo.is_on_boundary());
    ASSERT_EQ("Shape1", test_->volume_name(geo));

    // And do it one more time
    geo.set_dir(Real3{-1, 0, 0});
    EXPECT_TRUE(geo.is_on_boundary());
    ASSERT_NO_THROW(geo.cross_boundary());
    EXPECT_TRUE(geo.is_on_boundary());
    if (test_->geometry_type() == "Geant4")
    {
        // Seems that Geant4 rejects the previously crossed volume to avoid
        // infinite loops, and puts us inside the parent volume
        EXPECT_EQ("Envelope", test_->volume_name(geo));
        GTEST_SKIP() << "Multiple bumps at a point fail with Geant4";
    }

    ASSERT_EQ("Shape2", test_->volume_name(geo));

    // Now move just barely inside the sphere
    ASSERT_NO_THROW(next = geo.find_next_step(from_cm(1e-6)));
    EXPECT_FALSE(next.boundary);
    geo.move_internal(next.distance);
    EXPECT_EQ(GeoStatus::interior, geo.geo_status());

    // Exit the sphere after the opposite-direction bump
    geo.set_dir({1, 0, 0});
    ASSERT_NO_THROW(next = geo.find_next_step(from_cm(1)));
    EXPECT_LE(next.distance, from_cm(1e-5_r));
    geo.move_to_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());

    geo.cross_boundary();
    EXPECT_EQ("Shape1", test_->volume_name(geo));
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());
    EXPECT_EQ("Shape1", test_->volume_name(geo));

    // No crossing if direction not changed
    // TODO: this will be deleted soon
    geo.cross_boundary();
    EXPECT_EQ("Shape1", test_->volume_name(geo));

    // Test relocation without direction change on surface
    constexpr auto dx = 1_r / constants::sqrt_two;

    // Check non-reentrant direction
    geo.set_dir(Real3{dx, dx, 0});
    EXPECT_TRUE(geo.is_on_boundary());
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_reentrant_normal() const
{
    SCOPED_TRACE("normal to boundary");

    // Start same as "reentrant" test above
    auto geo = test_->make_checked_track_view();
    geo = test_->make_initializer({15.5, 10, 10}, {-1, 0, 0});
    ASSERT_EQ(GeoStatus::interior, geo.geo_status());
    ASSERT_EQ("Shape1", test_->volume_name(geo));
    Propagation next;
    ASSERT_NO_THROW(next = geo.find_next_step(from_cm(1.0)));
    EXPECT_SOFT_EQ(0.5, to_cm(next.distance));
    geo.move_to_boundary();
    EXPECT_TRUE(geo.is_on_boundary());

    // We CANNOT scatter normal to a surface: the ONLY way the geometry can
    // get the geo_status correct (except by happenstance) is to know the
    // *CONVEXITY* at the current point: the sphere curves away, so we're
    // pointed "outside". If we're on a plane and scatter exactly along it,
    // we cannot move safely because we'll still be on the surface.
    SHOULD_FAIL_WHEN(geo.set_dir({0, 1, 0}),
                     test_->geometry_type() != "VecGeom");
    if (test_->geometry_type() != "VecGeom")
    {
        EXPECT_EQ(GeoStatus::error, geo.geo_status());
    }

    if (test_->geometry_type() == "VecGeom")
    {
        EXPECT_VEC_EQ((Real3{-1, 0, 0}), geo.normal());
        geo = test_->make_initializer({15.5, 10, 10}, {-1, 0, 0});
        EXPECT_VEC_EQ((Real3{0, 0, 0}), geo.normal());
    }
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_locate_point() const
{
    std::vector<Real3> test_points{
        {10.0, 10.0, 10.0},
        {-10.0, -10.0, 4.5},
        {0.0, 0.0, 0.0},
        {1.0, 2.0, 5.0},
        {-3.0, -7.5, -4.5},
        {-7.0, 1.5, 3.7},
    };

    for (auto const& point : test_points)
    {
        // Get volume label from point lookup
        auto volume_instance
            = test_->geometry_interface()->find_volume_instance_at(
                from_cm(point));

        auto volume_label
            = volume_instance ? test_->volumes()->volume_instance_labels().at(
                                    volume_instance)
                              : "[INVALID]";

        // Get expected volume label from test chassis
        auto expected_volume_label
            = test_->volume_stack(point).volume_instances.back();

        EXPECT_EQ(expected_volume_label, volume_label);
    }
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_pico_step() const
{
    // With Geant4 usolids, the gap is within the surface tolerance
    constexpr real_type gap_cm = 1e-11;
    auto geo = test_->make_checked_track_view();
    geo = test_->make_initializer({16 - gap_cm, 10, 10}, {1, 0, 0});
    auto pos = geo.pos();
    auto const volume = geo.volume_id();
    EXPECT_EQ("Shape1", test_->volume_name(geo));

    // Repeated searches must give the same positive distance
    Propagation next;
    real_type first_distance{};
    for (int i = 0; i < 2; ++i)
    {
        SCOPED_TRACE(std::to_string(i));
        next = geo.find_next_step(from_cm(2 * gap_cm));
        ASSERT_TRUE(next.boundary);
        EXPECT_LT(next.distance, from_cm(1.5 * gap_cm));
        EXPECT_GT(next.distance, 0);
        if (test_->geometry_type() == "Geant4")
        {
            // Zero distance is replaced with a bump of 5e-12 mm
            EXPECT_SOFT_EQ(5e-13, to_cm(next.distance));
        }
        if (i == 0)
        {
            first_distance = next.distance;
        }
        EXPECT_EQ(first_distance, next.distance);
        EXPECT_EQ(GeoStatus::interior, geo.geo_status());
        EXPECT_FALSE(geo.is_on_boundary());
        EXPECT_EQ(volume, geo.volume_id());
        EXPECT_VEC_EQ(pos, geo.pos());
    }

    geo.move_to_boundary();
    real_type const moved = next.distance;
    axpy(moved, geo.dir(), &pos);
    EXPECT_VEC_EQ(pos, geo.pos());
    EXPECT_EQ(volume, geo.volume_id());
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    EXPECT_VEC_EQ((Real3{1, 0, 0}), geo.normal());
    geo.cross_boundary();
    // Geant4 pushes a track that crosses a zero-distance boundary by ten
    // times its surface tolerance (1e-9 cm)
    real_type const pushed = test_->geometry_type() == "Geant4" ? from_cm(1e-9)
                                                                : 0;
    axpy(pushed, geo.dir(), &pos);
    EXPECT_VEC_SOFT_EQ(pos, geo.pos());
    EXPECT_EQ("Envelope", test_->volume_name(geo));
    if (test_->geometry_type() != "VecGeom")
    {
        // TODO: geo status
        EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    }

    // Continue through the new volume rather than repeatedly hitting zero.
    next = geo.find_next_step(from_cm(10));
    EXPECT_TRUE(next.boundary);
    EXPECT_SOFT_EQ(1 + (gap_cm - to_cm(moved + pushed)), to_cm(next.distance));
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_safety() const
{
    auto geo = test_->make_checked_track_view();

    std::vector<real_type> safeties;
    std::vector<real_type> lim_safeties;

    for (auto i : range(11))
    {
        real_type r = 2.0 * i + 0.1;
        SCOPED_TRACE("r=" + std::to_string(r));
        geo = test_->make_initializer({r, r, r}, {1, 0, 0});
        if (!geo.is_outside())
        {
            lim_safeties.push_back(to_cm(geo.find_safety(from_cm(1.5))));
            safeties.push_back(to_cm(geo.find_safety()));
        }
    }

    std::vector<double> expected_safeties = {
        2.9,
        0.9,
        0.1,
        1.7549981495186,
        1.7091034656191,
        4.8267949192431,
        1.3626933041054,
        1.9,
        0.1,
        1.1,
        3.1,
    };
    auto tol = test_->tracking_tol();
    if (test_->geometry_type() == "VecGeom")
    {
        // IndexedBVH resolves the diagonal distance to the envelope rather
        // than its conservative box safety. At {20.1, 20.1, 20.1}, the world
        // boundary is closer: 24 - 20.1 = 3.9 cm.
        expected_safeties.back() = 3.9;
    }
    else if (test_->geometry_type() == "ORANGE")
    {
        // Inside the world, the safety is the Euclidean distance to the
        // nearest envelope's bounding box, limited by the world boundary
        expected_safeties.front() = std::sqrt(12.83);
        expected_safeties[9] = std::sqrt(1.22);
        expected_safeties.back() = 3.9;
        // Bounding boxes are bumped outward by the construction tolerance,
        // which is much larger in single precision
        tol.safety = std::max<real_type>(
            tol.safety,
            CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_DOUBLE ? 1e-6 : 2e-2);
    }
    EXPECT_VEC_NEAR(expected_safeties, safeties, tol.safety);

    std::vector<double> expected_lim_safeties = {
        2.9,
        0.9,
        0.1,
        1.7549981495186,
        1.7091034656191,
        4.8267949192431,
        1.3626933041054,
        1.9,
        0.1,
        1.1,
        3.9,
    };
    if (test_->geometry_type() == "ORANGE")
    {
        expected_lim_safeties[9] = expected_safeties[9];
    }

    if (test_->geometry_type() != "Geant4")
    {
        // Only G4 returns larger-than-requested distances
        // TODO: our tracker interface should truncate those
        for (double& s : expected_lim_safeties)
        {
            s = std::min(s, 1.5);
        }
    }

    EXPECT_VEC_NEAR(expected_lim_safeties, lim_safeties, tol.safety);
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_small_steps() const
{
    auto const tiny_step = from_cm(real_type{1e-20});
    auto geo = test_->make_checked_track_view();
    geo = test_->make_initializer({10, 10, 10}, {1, 0, 0});
    auto const start_volume = geo.volume_id();

    auto next = geo.find_next_step(tiny_step);
    EXPECT_EQ(tiny_step, next.distance);
    EXPECT_FALSE(next.boundary);
    EXPECT_EQ(start_volume, geo.volume_id());

    // A rejected lookahead must not change subsequent boundary navigation
    next = geo.find_next_step(from_cm(10));
    EXPECT_SOFT_EQ(5, to_cm(next.distance));
    EXPECT_TRUE(next.boundary);
    EXPECT_EQ(start_volume, geo.volume_id());
    geo.move_to_boundary();
    EXPECT_EQ(start_volume, geo.volume_id());
    geo.cross_boundary();
    EXPECT_NE(start_volume, geo.volume_id());
    EXPECT_TRUE(geo.is_on_boundary());

    next = geo.find_next_step(tiny_step);
    EXPECT_EQ(tiny_step, next.distance);
    EXPECT_FALSE(next.boundary);

    // A limited step on the previous boundary must preserve the next crossing
    next = geo.find_next_step(from_cm(10));
    EXPECT_SOFT_EQ(1, to_cm(next.distance));
    EXPECT_TRUE(next.boundary);

    // Initialize close to a surface, then resolve a real hit
    constexpr real_type gap = 1e-11;
    auto const box_volume = geo.volume_id();
    geo = test_->make_initializer({16 - gap, 10, 10}, {1, 0, 0});
    EXPECT_FALSE(geo.is_on_boundary());
    EXPECT_EQ(box_volume, geo.volume_id());

    next = geo.find_next_step(from_cm(gap / 2));
    if (is_g4_usolid(test_->geometry_type()))
    {
        // USolids reports the nearby surface even before the requested limit
        // reaches it, since the point is within the surface tolerance.
        EXPECT_TRUE(next.boundary);
        EXPECT_SOFT_EQ(5e-13, to_cm(next.distance));
    }
    else
    {
        EXPECT_FALSE(next.boundary);
        EXPECT_EQ(from_cm(gap / 2), next.distance);
    }

    next = geo.find_next_step(from_cm(2 * gap));
    EXPECT_TRUE(next.boundary);
    if (test_->geometry_type() == "Geant4")
    {
        // Geant4 finds a zero distance within its surface tolerance: the track
        // view replaces it with a bump of 5e-12 mm
        EXPECT_SOFT_EQ(5e-13, to_cm(next.distance));
    }
    else
    {
        EXPECT_GT(to_cm(next.distance), gap / 2);
    }
    EXPECT_LT(to_cm(next.distance), 2 * gap);
    // The latest hit must replace any previously cached step
    auto expected_pos = geo.pos();
    axpy(next.distance, geo.dir(), &expected_pos);
    geo.move_to_boundary();
    EXPECT_VEC_EQ(expected_pos, geo.pos());
    EXPECT_EQ(box_volume, geo.volume_id());
    EXPECT_TRUE(geo.is_on_boundary());
    geo.cross_boundary();
    EXPECT_NE(box_volume, geo.volume_id());
}

//---------------------------------------------------------------------------//
void FourLevelsGeoTest::test_trace() const
{
    {
        SCOPED_TRACE("Rightward");
        auto result = test_->track({-10, -10, -10}, {1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "Shape2",
            "Shape1",
            "Envelope",
            "World",
            "Envelope",
            "Shape1",
            "Shape2",
            "Shape1",
            "Envelope",
            "World",
        };
        ref.volume_instances = {
            "Shape2",
            "Shape1",
            "env8",
            "World_PV",
            "env7",
            "Shape1",
            "Shape2",
            "Shape1",
            "env7",
            "World_PV",
        };
        ref.distances = {
            5,
            1,
            1,
            6,
            1,
            1,
            10,
            1,
            1,
            7,
        };
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {
            2.5,
            0.5,
            0.5,
            3,
            0.5,
            0.5,
            5,
            0.5,
            0.5,
            3.5,
        };

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("From just inside outside edge");
        auto result = test_->track({-24 + 0.001, 10., 10.}, {1, 0, 0});

        // clang-format off
        GenericGeoTrackingResult ref;
        ref.volumes = { "World", "Envelope", "Shape1", "Shape2", "Shape1",
            "Envelope", "World", "Envelope", "Shape1", "Shape2", "Shape1",
            "Envelope", "World", };
        ref.volume_instances = { "World_PV", "env2", "Shape1", "Shape2",
            "Shape1", "env2", "World_PV", "env1", "Shape1", "Shape2", "Shape1",
            "env1", "World_PV", };
        ref.distances = { 6.999, 1, 1, 10, 1, 1, 6, 1, 1, 10, 1, 1, 7, };
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = { 3.4995, 0.5, 0.5, 5, 0.5, 0.5, 3, 0.5, 0.5, 5,
            0.5, 0.5, 3.5, };
        // clang-format on

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Leaving world");
        auto result = test_->track({-10, 10, 10}, {0, 1, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {"Shape2", "Shape1", "Envelope", "World"};
        ref.volume_instances = {"Shape2", "Shape1", "env2", "World_PV"};
        ref.distances = {5, 1, 2, 6};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {2.5, 0.5, 1, 3};

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Upward");
        auto result = test_->track({-10, 10, 10}, {0, 0, 1});

        GenericGeoTrackingResult ref;
        ref.volumes = {"Shape2", "Shape1", "Envelope", "World"};
        ref.volume_instances = {"Shape2", "Shape1", "env2", "World_PV"};
        ref.distances = {5, 1, 3, 5};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {2.5, 0.5, 1.5, 2.5};

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// LAR SPHERE
//---------------------------------------------------------------------------//
void LarSphereGeoTest::test_trace() const
{
    {
        SCOPED_TRACE("+y");
        auto result = test_->track({0, -120, 0}, {0, 1, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",
            "detshell_bot",
            "sphere",
            "detshell_top",
            "world",
        };
        ref.volume_instances = {
            "world_PV",
            "detshell_bot_PV",
            "sphere_PV",
            "detshell_top_PV",
            "world_PV",
        };
        ref.distances = {10, 10, 200, 10, 890};
        ref.halfway_safeties = {5, 5, 100, 5, 445};
        ref.bumps = {};

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
void LarSphereGeoTest::test_trace_coincident() const
{
    auto result = test_->track({0, 0, 0}, {1, 0, 0});

    GenericGeoTrackingResult ref;
    ref.volumes = {"sphere", "detshell_top", "world"};
    ref.volume_instances = {"sphere_PV", "detshell_top_PV", "world_PV"};
    ref.distances = {100, 10, 890};
    ref.halfway_safeties = {50, 0, 445};

    if (uses_vg_solids(test_->geometry_type()))
    {
        ref.volumes[1] = "detshell_bot";
        ref.volume_instances[1] = "detshell_bot_PV";
        ref.dot_normal = {1, 0.70710678118655};
    }
    else if (test_->geometry_type() == "Geant4")
    {
        // After one bump and a push off the sphere, the track runs along
        // the faces of both half shells without entering either
        ref.volumes[1] = "detshell";
        ref.volume_instances[1] = "detshell_PV";
        ref.distances[1] = 10 - 1e-9;
        ref.dot_normal = {1, 1.2246467991474e-16, 1};
        ref.bumps = {{100, 0, 0}};
    }

    EXPECT_REF_NEAR(ref, result, test_->tracking_tol());
}

//---------------------------------------------------------------------------//
void LarSphereGeoTest::test_volume_stack() const
{
    {
        auto result = test_->volume_stack({0, 0, 0});
        GenericGeoVolumeStackResult ref;
        ref.volume_instances = {"world_PV", "sphere_PV"};
        EXPECT_REF_EQ(ref, result);
    }
    {
        auto result = test_->volume_stack({0, -105, 0});
        GenericGeoVolumeStackResult ref;
        ref.volume_instances = {"world_PV", "detshell_PV", "detshell_bot_PV"};
        EXPECT_REF_EQ(ref, result);
    }
}

//---------------------------------------------------------------------------//
// MULTI-LEVEL
//---------------------------------------------------------------------------//
void MultiLevelGeoTest::test_trace() const
{
    {
        SCOPED_TRACE("high");
        auto result = test_->track({-19.9, 7.5, 0}, {1, 0, 0});

        // clang-format off
        GenericGeoTrackingResult ref;
        ref.volumes = { "world", "box", "sph", "box", "tri", "box", "world",
            "box", "sph", "box", "tri", "box", "world", };
        ref.volume_instances = { "world_PV", "topbox2", "boxsph2@0", "topbox2",
            "boxtri@0", "topbox2", "world_PV", "topbox1", "boxsph2@0",
            "topbox1", "boxtri@0", "topbox1", "world_PV", };
        ref.distances = { 2.4, 3, 4, 1.8452994616207, 2.3094010767585,
            3.8452994616207, 5, 3, 4, 1.8452994616207, 2.3094010767585,
            3.8452994616207, 6.5, };
        ref.dot_normal = { 1, 1, 1, 0.86602540378444, 0.86602540378444, 1, 1,
            1, 1, 0.86602540378444, 0.86602540378444, 1, };
        ref.halfway_safeties = { 1.2, 1.5, 2, 0.79903810567666, 1,
            1.6650635094611, 2.5, 1.5, 2, 0.79903810567666, 1, 1.6650635094611,
            3.25, };
        // clang-format on

        auto tol = test_->tracking_tol();
        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("low");
        auto result = test_->track({-19.9, -7.5, 0}, {1, 0, 0});

        // clang-format off
        GenericGeoTrackingResult ref;
        ref.volumes = { "world", "box", "sph", "box", "world", "box_refl",
            "sph_refl", "box_refl", "tri_refl", "box_refl", "world", };
        ref.volume_instances = { "world_PV", "topbox3", "boxsph2@0", "topbox3",
            "world_PV", "topbox4", "boxsph2@1", "topbox4", "boxtri@1",
            "topbox4", "world_PV", };
        ref.distances = { 2.4, 3, 4, 8, 5, 3, 4, 1.8452994616207,
            2.3094010767585, 3.8452994616207, 6.5, };
        ref.dot_normal = { 1, 1, 1, 1, 1, 1, 1, 0.86602540378444,
            0.86602540378444, 1, };
        ref.halfway_safeties = { 1.2, 1.5, 2, 3.0990195135928, 2.5, 1.5, 2,
            0.79903810567666, 1, 1.6650635094611, 3.25, };
        // clang-format on

        auto tol = test_->tracking_tol();
        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
auto MultiLevelGeoTest::get_test_points() -> VecR2
{
    // Include outer world and center sphere
    // (Cannot include *outside* world since it's invalid to initialize there)
    VecR2 points{R2{-5, 0}, R2{0, 0}};

    // Loop over outer and inner x and y signs
    for (auto signs : range(1 << 4))
    {
        auto get_sign = [signs](int i) {
            CELER_ASSERT(i < 4);
            return signs & (1 << i) ? -1 : 1;
        };
        R2 point{0, 0};
        point[0] += 2.75 * get_sign(0);
        point[1] += 2.75 * get_sign(1);
        point[0] += 10.0 * get_sign(2);
        point[1] += 10.0 * get_sign(3);
        points.push_back(point);
    }

    return points;
}

void MultiLevelGeoTest::test_unique_instance() const
{
    auto gtv = test_->make_checked_track_view();
    auto const& vols = test_->volumes();
    ASSERT_TRUE(vols);
    VolumePathAccumulator accum{vols->host_ref()};
    UniqueVolumeToString to_string_path{vols};
    auto max_uid = vols->num_unique_instances();

    std::vector<std::string> paths;

    for (auto xy : this->get_test_points())
    {
        SCOPED_TRACE(::testing::Message{} << "(x,y) = " << xy);
        gtv = test_->make_initializer({xy[0], xy[1], 0}, {0, 0, 1});

        // Accumulate all levels, *including* world
        VolumeUniqueInstanceId uid;
        gtv.foreach_volume_path(
            [&uid, accum](VolumeLevelId, VolumeInstanceId vi_id) {
                uid = accum(uid, vi_id);
            });

        if (uid < max_uid)
        {
            paths.emplace_back(to_string_path(uid));
        }
        else
        {
            paths.emplace_back("ERROR@" + stream_to_string(xy));
        }
    }

    // See MultiLevelGeoTest::test_volume_stack
    static char const* const expected_paths[] = {
        "world_PV",
        "world_PV/topsph1",
        "world_PV/topbox1/boxsph1@0",
        "world_PV/topbox1",
        "world_PV/topbox1/boxtri@0",
        "world_PV/topbox1/boxsph2@0",
        "world_PV/topbox2/boxsph1@0",
        "world_PV/topbox2",
        "world_PV/topbox2/boxtri@0",
        "world_PV/topbox2/boxsph2@0",
        "world_PV/topbox4/boxtri@1",
        "world_PV/topbox4/boxsph2@1",
        "world_PV/topbox4/boxsph1@1",
        "world_PV/topbox4",
        "world_PV/topbox3",
        "world_PV/topbox3/boxsph2@0",
        "world_PV/topbox3/boxsph1@0",
        "world_PV/topbox3/boxtri@0",
    };

    EXPECT_VEC_EQ(expected_paths, paths);
}

void MultiLevelGeoTest::test_volume_level() const
{
    std::vector<VolumeLevelId::size_type> all_levels;
    auto geo = test_->make_checked_track_view();
    for (R2 xy : this->get_test_points())
    {
        geo = test_->make_initializer({xy[0], xy[1], 0}, {0, 0, 1});
        VolumeLevelId id;
        if (!geo.is_outside())
        {
            id = geo.volume_level();
        }
        all_levels.push_back(id_to_int(id));
    }

    static int const expected_all_levels[]
        = {0, 1, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2};
    EXPECT_VEC_EQ(expected_all_levels, all_levels);
}

void MultiLevelGeoTest::test_volume_stack() const
{
    std::vector<std::string> all_stacks;
    for (R2 xy : this->get_test_points())
    {
        auto result = test_->volume_stack({xy[0], xy[1], 0});
        all_stacks.emplace_back(to_string(join(result.volume_instances.begin(),
                                               result.volume_instances.end(),
                                               ",")));
    }

    static char const* const expected_all_stacks[] = {
        "world_PV",
        "world_PV,topsph1",
        "world_PV,topbox1,boxsph1@0",
        "world_PV,topbox1",
        "world_PV,topbox1,boxtri@0",
        "world_PV,topbox1,boxsph2@0",
        "world_PV,topbox2,boxsph1@0",
        "world_PV,topbox2",
        "world_PV,topbox2,boxtri@0",
        "world_PV,topbox2,boxsph2@0",
        "world_PV,topbox4,boxtri@1",
        "world_PV,topbox4,boxsph2@1",
        "world_PV,topbox4,boxsph1@1",
        "world_PV,topbox4",
        "world_PV,topbox3",
        "world_PV,topbox3,boxsph2@0",
        "world_PV,topbox3,boxsph1@0",
        "world_PV,topbox3,boxtri@0",
    };
    EXPECT_VEC_EQ(expected_all_stacks, all_stacks);
}

//---------------------------------------------------------------------------//
// OPTICAL SURFACES
//---------------------------------------------------------------------------//
void OpticalSurfacesGeoTest::test_trace() const
{
    {
        SCOPED_TRACE("Through tubes");
        auto result = test_->track({0, 0, -21}, {0, 0, 1});

        GenericGeoTrackingResult ref;
        ref.volumes = {"world", "tube2", "tube1_mid", "tube2", "world"};
        ref.volume_instances = {
            "world_PV",
            "tube2_below_pv",
            "tube1_mid_pv",
            "tube2_above_pv",
            "world_PV",
        };
        ref.distances = {1, 10, 20, 10, 80};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {0.5, 5, 10, 5, 40};

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Across tube through lAr");
        auto result = test_->track({-11, 0, 0}, {1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {"world", "tube1_mid", "world", "lar_sphere", "world"};
        ref.volume_instances
            = {"world_PV", "tube1_mid_pv", "world_PV", "lar_pv", "world_PV"};
        ref.distances = {1, 20, 5, 10, 75};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {0.5, 10, 2.5, 5, 37.5};

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// POLYHEDRA
//---------------------------------------------------------------------------//
void PolyhedraGeoTest::test_trace() const
{
    // VecGeom polyhedra, which Geant4 also uses when built with VecGeom
    // solids, give different safety distances
    std::string_view const geo_type = test_->geometry_type();
    bool const vg_polyhedra = uses_vg_solids(geo_type);

    {
        SCOPED_TRACE("tri");
        auto result = test_->track({-6, 4.01, 0}, {1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",
            "tri",
            "world",
            "tri_third",
            "world",
            "tri_half",
            "world",
            "tri_full",
            "world",
        };
        ref.volume_instances = {
            "world_PV",
            "tri0_pv",
            "world_PV",
            "tri30_pv",
            "world_PV",
            "tri60_pv",
            "world_PV",
            "tri90_pv",
            "world_PV",
        };
        ref.distances = {
            1,
            2.9826794919243,
            0.70352222243164,
            2.3816157604626,
            0.94950303325711,
            2.9826794919243,
            2,
            2.9826794919243,
            10.017320508076,
        };
        ref.dot_normal = {
            1,
            0.5,
            0.76604444311898,
            0.93969262078591,
            0.5,
            1,
            1,
            0.5,
        };
        ref.halfway_safeties = {
            0.5,
            0.74566987298108,
            0.26946464455223,
            0.91221175947349,
            0.44612049688277,
            0.74566987298108,
            1,
            0.74566987298108,
            4.5,
        };

        auto tol = test_->tracking_tol();
        fixup_orange(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("quad");
        auto result = test_->track({-6, 0.01, 0}, {1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",
            "quad",
            "world",
            "quad_third",
            "world",
            "quad_half",
            "world",
            "quad_full",
            "world",
        };
        ref.volume_instances = {
            "world_PV",
            "quad0_pv",
            "world_PV",
            "quad30_pv",
            "world_PV",
            "quad60_pv",
            "world_PV",
            "quad90_pv",
            "world_PV",
        };
        ref.distances = {
            0.5957864376269,
            2.8084271247462,
            1.5631897491411,
            2.0705523608202,
            1.9620443276656,
            2,
            1.5957864376269,
            2.8084271247462,
            10.595786437627,
        };
        ref.dot_normal = {
            0.70710678118655,
            0.70710678118655,
            0.96592582628907,
            0.96592582628907,
            1,
            1,
            0.70710678118655,
            0.70710678118655,
        };
        ref.halfway_safeties = {
            0.28806684196341,
            0.99292893218813,
            0.75496267504288,
            0.9896472381959,
            0.94759464420809,
            0.99,
            0.78795667663408,
            0.99292893218813,
            4.5,
        };

        if (vg_polyhedra)
        {
            ref.halfway_safeties[0] = 0.21064231509248;
            ref.halfway_safeties[2] = 0.552671035949497;
            ref.halfway_safeties[6] = 0.564195705685754;
        }

        auto tol = test_->tracking_tol();
        fixup_orange(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("penta");
        auto result = test_->track({-6, -4.01, 0}, {1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",
            "penta",
            "world",
            "penta_third",
            "world",
            "penta_half",
            "world",
            "penta_full",
            "world",
        };
        ref.volume_instances = {
            "world_PV",
            "penta0_pv",
            "world_PV",
            "penta30_pv",
            "world_PV",
            "penta60_pv",
            "world_PV",
            "penta90_pv",
            "world_PV",
        };
        ref.distances = {
            1,
            2.2288025522197,
            1.6810134561273,
            2.1103990209013,
            1.7509824185319,
            2.2288025522197,
            2,
            2.2288025522197,
            10.77119744778,
        };
        ref.dot_normal = {
            1,
            0.80901699437495,
            0.9135454576426,
            0.97814760073381,
            0.80901699437495,
            1,
            1,
            0.80901699437495,
        };
        ref.halfway_safeties = {
            0.5,
            0.90156957092601,
            0.76944173562526,
            0.96397271967888,
            0.85635962580704,
            0.90156957092601,
            1,
            0.90156957092601,
            4.5,
        };

        if (vg_polyhedra)
        {
            ref.halfway_safeties[2] = 0.679984226889976;
            if (geo_type == "Geant4")
            {
                ref.halfway_safeties[4] = 0.708287266722041;
            }
        }

        auto tol = test_->tracking_tol();
        fixup_orange(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("hex");
        auto result = test_->track({-6, -8.01, 0}, {1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",
            "hex",
            "world",
            "hex_third",
            "world",
            "hex_half",
            "world",
            "hex_full",
            "world",
        };
        ref.volume_instances = {
            "world_PV",
            "hex0_pv",
            "world_PV",
            "hex30_pv",
            "world_PV",
            "hex60_pv",
            "world_PV",
            "hex90_pv",
            "world_PV",
        };
        ref.distances = {
            0.85107296431264,
            2.2978540713747,
            1.8338830826198,
            2.0308532237715,
            1.9863366579213,
            2,
            1.8510729643126,
            2.2978540713747,
            10.851072964313,
        };
        ref.dot_normal = {
            0.86602540378444,
            0.86602540378444,
            0.98480775301221,
            0.98480775301221,
            1,
            1,
            0.86602540378444,
            0.86602540378444,
        };
        ref.halfway_safeties = {
            0.41988207740847,
            0.99,
            0.90301113894096,
            0.99120614758428,
            0.97807987040665,
            0.99133974596216,
            0.9198173396894,
            0.99,
            4.5,
        };

        if (vg_polyhedra)
        {
            ref.halfway_safeties[0] = 0.368525403784439;
            ref.halfway_safeties[2] = 0.794094668559638;
            ref.halfway_safeties[6] = 0.801538105676658;
        }

        auto tol = test_->tracking_tol();
        // Bump the tolerance by 25% for safety comparisons only: this became
        // necessarily when polyhedra started using StackedExtrudedPolygons
        tol.safety *= 1.25;
        fixup_orange(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// REPLICA
//---------------------------------------------------------------------------//

void ReplicaGeoTest::test_trace() const
{
    auto tol = test_->tracking_tol();
    if (test_->geometry_type() == "Geant4")
    {
        // Replica volumes track less accurately with geant4
        tol.distance *= 10;
    }

    {
        SCOPED_TRACE("Center +z");
        auto result = test_->track({0, 0.5, -990}, {0, 0, 1}, 75);

        // clang-format off
        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",    "firstArm",   "hodoscope1", "firstArm",
            "chamber1", "wirePlane1", "chamber1",   "firstArm",
            "chamber1", "wirePlane1", "chamber1",   "firstArm",
            "chamber1", "wirePlane1", "chamber1",   "firstArm",
            "chamber1", "wirePlane1", "chamber1",   "firstArm",
            "chamber1", "wirePlane1", "chamber1",   "firstArm",
            "world",    "magnetic",   "world",      "secondArm",
            "chamber2", "wirePlane2", "chamber2",   "secondArm",
            "world",
        };
        ref.volume_instances = {
            "world_PV",   "firstArm",   "hodoscope1@7", "firstArm",
            "chamber1@0", "wirePlane1", "chamber1@0",   "firstArm",
            "chamber1@1", "wirePlane1", "chamber1@1",   "firstArm",
            "chamber1@2", "wirePlane1", "chamber1@2",   "firstArm",
            "chamber1@3", "wirePlane1", "chamber1@3",   "firstArm",
            "chamber1@4", "wirePlane1", "chamber1@4",   "firstArm",
            "world_PV",   "magnetic",   "world_PV",     "fSecondArmPhys",
            "chamber2@0", "wirePlane2", "chamber2@0",   "fSecondArmPhys",
            "world_PV",
        };
        ref.distances = { 190, 149.5, 1, 48.5, 0.99, 0.02, 0.99, 48, 0.99,
            0.02, 0.99, 48, 0.99, 0.02, 0.99, 48, 0.99, 0.02, 0.99, 48, 0.99,
            0.02, 0.99, 199, 100, 200, 73.205080756887, 114.31535329955,
            1.1431535329955, 0.023094010767585, 1.1431535329955,
            110.17016486681, 600, };
        ref.dot_normal = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 0.86602540378444, 0.86602540378444,
            0.86602540378444, 0.86602540378444, 0.86602540378444, 0.5, };
        ref.halfway_safeties = { 95, 74.75, 0.5, 24.25, 0.495, 0.01, 0.495, 24,
            0.495, 0.01, 0.495, 24, 0.495, 0.01, 0.495, 24, 0.495, 0.01, 0.495,
            24, 0.495, 0.01, 0.495, 99.5, 50, 99.5, 31.698729810778, 49.5,
            0.495, 0.01, 0.495, 22.457458783298, 150, };
        // clang-format on

        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Second arm");
        Real3 dir{0, 0, 0};
        sincos(Turn{-30.0 / 360.}, &dir[0], &dir[2]);
        auto result = test_->track({0.125, 0.5, 0.0625}, dir, 100);

        // clang-format off
        GenericGeoTrackingResult ref;
        ref.volumes = {
            "magnetic",     "world",       "secondArm",    "chamber2",
            "wirePlane2",   "chamber2",    "secondArm",    "chamber2",
            "wirePlane2",   "chamber2",    "secondArm",    "chamber2",
            "wirePlane2",   "chamber2",    "secondArm",    "chamber2",
            "wirePlane2",   "chamber2",    "secondArm",    "chamber2",
            "wirePlane2",   "chamber2",    "secondArm",    "hodoscope2",
            "secondArm",    "cell",        "secondArm",    "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "HadCalLayer",
            "HadCalScinti", "HadCalLayer", "HadCalScinti", "world",
        };
        ref.volume_instances = {
            "magnetic",          "world_PV",          "fSecondArmPhys",
            "chamber2@0",        "wirePlane2",        "chamber2@0",
            "fSecondArmPhys",    "chamber2@1",        "wirePlane2",
            "chamber2@1",        "fSecondArmPhys",    "chamber2@2",
            "wirePlane2",        "chamber2@2",        "fSecondArmPhys",
            "chamber2@3",        "wirePlane2",        "chamber2@3",
            "fSecondArmPhys",    "chamber2@4",        "wirePlane2",
            "chamber2@4",        "fSecondArmPhys",    "hodoscope2@12",
            "fSecondArmPhys",    "cell_param@42",     "fSecondArmPhys",
            "HadCalLayer_PV@0",  "HadCalScinti",      "HadCalLayer_PV@1",
            "HadCalScinti",      "HadCalLayer_PV@2",  "HadCalScinti",
            "HadCalLayer_PV@3",  "HadCalScinti",      "HadCalLayer_PV@4",
            "HadCalScinti",      "HadCalLayer_PV@5",  "HadCalScinti",
            "HadCalLayer_PV@6",  "HadCalScinti",      "HadCalLayer_PV@7",
            "HadCalScinti",      "HadCalLayer_PV@8",  "HadCalScinti",
            "HadCalLayer_PV@9",  "HadCalScinti",      "HadCalLayer_PV@10",
            "HadCalScinti",      "HadCalLayer_PV@11", "HadCalScinti",
            "HadCalLayer_PV@12", "HadCalScinti",      "HadCalLayer_PV@13",
            "HadCalScinti",      "HadCalLayer_PV@14", "HadCalScinti",
            "HadCalLayer_PV@15", "HadCalScinti",      "HadCalLayer_PV@16",
            "HadCalScinti",      "HadCalLayer_PV@17", "HadCalScinti",
            "HadCalLayer_PV@18", "HadCalScinti",      "HadCalLayer_PV@19",
            "HadCalScinti",      "world_PV",
        };
        ref.distances = { 100.00827610654, 50.000097305727, 99, 0.99, 0.02,
            0.99, 48, 0.99, 0.02, 0.99, 48, 0.99, 0.02, 0.99, 48, 0.99, 0.02,
            0.99, 48, 0.99, 0.02, 0.99, 48.5, 1, 184.5, 30, 35, 4, 1, 4, 1, 4,
            1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4,
            1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 304.61999618334, };
        ref.dot_normal = { 0.99999902694273, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, };
        ref.halfway_safeties = { 50.004040731528, 25.000029191686, 49.5, 0.495,
            0.01, 0.495, 24, 0.495, 0.01, 0.495, 24, 0.495, 0.01, 0.495, 24,
            0.495, 0.0099999999999545, 0.495, 24, 0.495, 0.01, 0.495, 24.25,
            0.5, 92.25, 0.13950317547318, 17.5, 0.13950317547321,
            0.13950317547316, 0.13950317547316, 0.13950317547321,
            0.13950317547312, 0.13950317547311, 0.13950317547311,
            0.13950317547311, 0.13950317547311, 0.13950317547316,
            0.13950317547316, 0.13950317547316, 0.13950317547316,
            0.13950317547315, 0.1395031754732, 0.1395031754732,
            0.13950317547311, 0.13950317547306, 0.13950317547311,
            0.13950317547311, 0.13950317547306, 0.13950317547306,
            0.13950317547306, 0.13950317547306, 0.13950317547306,
            0.13950317547306, 0.13950317547306, 0.13950317547306,
            0.1395031754731, 0.1395031754731, 0.1395031754731, 0.1395031754731,
            0.1395031754731, 0.13950317547305, 0.13950317547305,
            0.13950317547305, 0.13950317547305, 0.13950317547305,
            0.13950317547309, 0.13950317547309, 131.90432759775, };
        // clang-format on
        if (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
        {
            // All along the track to soft precision
            ref.clear_boring_normals();
        }

        delete_orange_safety(*test_, ref, result);
        if (test_->geometry_type() != "VecGeom")
        {
            // TODO: VecGeom returns wrong distance values
            EXPECT_REF_NEAR(ref, result, tol);
        }
    }
}

//---------------------------------------------------------------------------//
void ReplicaGeoTest::test_volume_stack() const
{
    {
        auto result = test_->volume_stack({-400, 0.1, 650});
        GenericGeoVolumeStackResult ref;
        ref.volume_instances = {
            "world_PV",
            "fSecondArmPhys",
            "HadCalorimeter",
            "HadCalColumn_PV@4",
            "HadCalCell_PV@1",
            "HadCalLayer_PV@2",
        };
        EXPECT_REF_EQ(ref, result);
    }
    {
        // Geant4 gets stuck here (it's close to a boundary)
        auto result = test_->volume_stack({-342.5, 0.1, 593.22740159234});
        GenericGeoVolumeStackResult ref;
        ref.volume_instances
            = {"world_PV", "fSecondArmPhys", "EMcalorimeter", "cell_param@42"};
        if (test_->geometry_type() == "VecGeom"
            || (test_->geometry_type() == "ORANGE"
                && (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_DOUBLE)))
        {
            // Slightly different answers
            ref.volume_instances.pop_back();
            ref.volume_instances.pop_back();
        }
        if (test_->geometry_type() != "VecGeom")
        {
            // TODO: VecGeom returns wrong volume instances
            EXPECT_REF_EQ(ref, result);
        }
    }
    {
        // A bit further along from the stuck point
        auto result = test_->volume_stack({-343, 0.1, 596});
        GenericGeoVolumeStackResult ref;
        ref.volume_instances
            = {"world_PV", "fSecondArmPhys", "EMcalorimeter", "cell_param@42"};
        EXPECT_REF_EQ(ref, result);
    }
    {
        using R2 = Array<real_type, 2>;

        static R2 const points[] = {
            {-435, 550},
            {-460, 550},
            {-400, 650},
            {-450, 650},
            {-450, 700},
        };

        std::vector<std::string> all_vol_inst;
        for (R2 xz : points)
        {
            Real3 pos{xz[0], 0.01, xz[1]};
            auto result = test_->volume_stack(pos);
            all_vol_inst.emplace_back(
                to_string(join(result.volume_instances.begin(),
                               result.volume_instances.end(),
                               ",")));
        }

        std::vector<std::string> expected_all_vol_inst = {
            "world_PV,fSecondArmPhys,EMcalorimeter,cell_param@14",
            "world_PV,fSecondArmPhys,EMcalorimeter,cell_param@6",
            R"(world_PV,fSecondArmPhys,HadCalorimeter,HadCalColumn_PV@4,HadCalCell_PV@1,HadCalLayer_PV@2)",
            R"(world_PV,fSecondArmPhys,HadCalorimeter,HadCalColumn_PV@2,HadCalCell_PV@1,HadCalLayer_PV@7)",
            R"(world_PV,fSecondArmPhys,HadCalorimeter,HadCalColumn_PV@3,HadCalCell_PV@1,HadCalLayer_PV@16)",
        };

        EXPECT_VEC_EQ(expected_all_vol_inst, all_vol_inst);
    }
}

//---------------------------------------------------------------------------//
// SOLIDS
//---------------------------------------------------------------------------//
//! Test geometry accessors
void SolidsGeoTest::test_accessors() const
{
    auto const& geo = *test_->geometry_interface();

    auto expected_bbox = calc_expected_bbox(
        test_->geometry_type(), {-600., -300., -75.}, {600., 300., 75.});
    auto const& bbox = geo.bbox();
    EXPECT_VEC_SOFT_EQ(expected_bbox.lower(), to_cm(bbox.lower()));
    EXPECT_VEC_SOFT_EQ(expected_bbox.upper(), to_cm(bbox.upper()));
}

//---------------------------------------------------------------------------//
void SolidsGeoTest::test_trace() const
{
    bool const single_orange
        = (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT)
          && (test_->geometry_type() == "ORANGE");

    if (single_orange)
    {
        // TODO: find source of distance misestimation between bool and
        // polyhedra
        auto geo = test_->make_checked_track_view();
        geo = test_->make_initializer({15, 125, 0.5}, {1, 0, 0});
        EXPECT_EQ("boolean1", test_->volume_name(geo));
        auto next = geo.find_next_step(to_cm(500));
        EXPECT_SOFT_EQ(10.0f, next.distance);
        ASSERT_TRUE(next.boundary);
        geo.move_to_boundary();
        geo.cross_boundary();
        EXPECT_EQ("World", test_->volume_name(geo));
        next = geo.find_next_step(to_cm(500));
        EXPECT_TRUE(next.boundary);
        // NOTE: this is wrong; should be 231.57
        EXPECT_SOFT_EQ(to_cm(197.9964f), next.distance);
        geo.move_internal(to_cm(1.0f));
        next = geo.find_next_step(to_cm(500));
        EXPECT_TRUE(next.boundary);
        EXPECT_SOFT_EQ(to_cm(196.9964f), next.distance);
        geo.move_internal(to_cm(25.0f));
        next = geo.find_next_step(to_cm(500));
        EXPECT_TRUE(next.boundary);
        // NOTE: this is wrong; should be 205.5712
        EXPECT_SOFT_EQ(to_cm(171.9964f), next.distance);
    }
    else
    {
        SCOPED_TRACE("Upper +x");
        auto result = test_->track({-575, 125., 0.5}, {1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "World",
            "hype1",
            "World",
            "hype1",
            "World",
            "para1",
            "World",
            "tube100",
            "World",
            "boolean1",
            "World",
            "boolean1",
            "World",
            "polyhedr1",
            "World",
            "ellcone1",
            "World",
        };
        ref.volume_instances = {
            "World_PV",
            "hype1_PV",
            "World_PV",
            "hype1_PV",
            "World_PV",
            "para1_PV",
            "World_PV",
            "tube100_PV",
            "World_PV",
            "boolean1_PV",
            "World_PV",
            "boolean1_PV",
            "World_PV",
            "polyhedr1_PV",
            "World_PV",
            "ellcone1_PV",
            "World_PV",
        };
        ref.distances = {
            175.99886751197,
            4.0003045405969,
            40.001655894868,
            4.0003045405969,
            71.165534178636,
            60,
            74.833333333333,
            4,
            116,
            12.5,
            20,
            17.5,
            231.57121767818,
            24.247440212347,
            89.231342109474,
            9.8999999999999,
            220.05,
        };
        ref.dot_normal = {
            0.99998974040889,
            0.99999451629649,
            0.99999451629649,
            0.99998974040889,
            0.83205029433784,
            0.83205029433784,
            1,
            1,
            1,
            1,
            1,
            1,
            0.99099901211188,
            0.98550051087537,
            0.99503719020999,
            0.99503719020999,
        };
        ref.halfway_safeties = {
            74.5,
            1.9994549442736,
            20.000718268824,
            1.9994549442736,
            29.606651830022,
            24.961508830135,
            31.132548513141,
            2,
            42,
            6.25,
            9.5,
            8.75,
            74.5,
            11.947932358344,
            43.968766617491,
            4.9254340915394,
            74.5,
        };

        if (test_->geometry_type() == "VecGeom")
        {
            // Unknown differences outside hyperboloid
            ref.halfway_safeties[1] = 1.99361986757606;
            ref.halfway_safeties[3] = 1.99361986757606;
        }
        delete_orange_safety(*test_, ref, result);

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Center -x");
        auto result = test_->track({575, 0, 0.50}, {-1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "World",   "ellipsoid1", "World",  "polycone1", "World",
            "sphere1", "World",      "box500", "World",     "cone1",
            "World",   "trd1",       "World",  "parabol1",  "World",
            "trd2",    "World",      "xtru1",  "World",
        };
        ref.volume_instances = {
            "World_PV", "ellipsoid1_PV", "World_PV", "polycone1_PV",
            "World_PV", "sphere1_PV",    "World_PV", "box500_PV",
            "World_PV", "cone1_PV",      "World_PV", "trd1_PV",
            "World_PV", "parabol1_PV",   "World_PV", "reflNormal",
            "World_PV", "xtru1_PV",      "World_PV",
        };
        ref.distances = {
            180.00156256104, 39.99687487792,  113.10156256104, 2,
            115.41481927853, 39.482055599395, 60.00312512208,  50,
            73.06,           53.88,           83.01,           30.1,
            88.604510136799, 42.690979726401, 88.61120889722,  30.086602479158,
            1.4328892366113, 15.880952380952, 67.642857142857,
        };
        ref.dot_normal = {
            0.99998046627013,
            0.99998046627013,
            0.98058067569092,
            0.98058067569092,
            0.69670670934717,
            0.999921871948,
            1,
            1,
            0.99287683848692,
            0.99287683848692,
            0.99503719020999,
            0.99503719020999,
            0.96698859472697,
            0.96698859472697,
            0.99503719020999,
            0.99503719020999,
            0.99549547259395,
            0.98994949366117,
        };
        ref.halfway_safeties = {
            74.5,
            0.5,
            38.236540825869,
            0.98058067569092,
            41.027453049596,
            13.753706517458,
            30.00022317033,
            24.5,
            36.269790909927,
            24.5,
            41.2093531814,
            14.97530971266,
            35.6477449316,
            14.272587510357,
            35.651094311811,
            14.968644196913,
            0.71288903993994,
            6.5489918373272,
            33.481506089183,
        };

        if (is_g4_usolid(test_->geometry_type()))
        {
            // VecGeom's solid safety can be more conservative than native G4
            ref.halfway_safeties[2] = 36.9728429405546;
        }

        if (test_->geometry_type() == "VecGeom")
        {
            // Unknown differences outside polycone and paraboloid
            ref.halfway_safeties[2] = 36.9728429405546;
            ref.halfway_safeties[12] = 42.8397753718277;
            ref.halfway_safeties[13] = 18.8833925371992;
            ref.halfway_safeties[14] = 42.8430141842906;
        }
        else if (single_orange)
        {
            // 5e-5 error
            ref.distances[16] = 1.43285f;
        }

        delete_orange_safety(*test_, ref, result);

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Lower +x");
        auto result = test_->track({-575, -125, 0.5}, {1, 0, 0});
        GenericGeoTrackingResult ref;
        ref.volumes = {
            "World",      "trd3_also", "World",    "trd3_refl", "World",
            "arb8b",      "World",     "arb8a",    "World",     "trap1",
            "World",      "tetrah1",   "World",    "orb1",      "World",
            "genPocone1", "World",     "elltube1", "World",
        };
        ref.volume_instances = {
            "World_PV", "reflected@1", "World_PV", "reflected@0",
            "World_PV", "arb8b_PV",    "World_PV", "arb8a_PV",
            "World_PV", "trap1_PV",    "World_PV", "tetrah1_PV",
            "World_PV", "orb1_PV",     "World_PV", "genPocone1_PV",
            "World_PV", "elltube1_PV", "World_PV",
        };
        ref.distances = {
            34.956698760421,
            30.086602479158,
            20,
            29.913397520842,
            45.093301239579,
            79.9,
            45.1,
            79.9,
            68.323075218214,
            33.591007606176,
            57.452189546021,
            53.886393227913,
            81.800459523757,
            79.99374975584,
            39.95312512208,
            15,
            135.05,
            40,
            205,
        };
        ref.dot_normal = {
            0.99503719020999,
            0.99503719020999,
            0.99503719020999,
            0.99503719020999,
            0.99503719020999,
            0.99503719020999,
            0.99503719020999,
            0.99503719020999,
            0.95838499854689,
            0.93313781368065,
            0.98803162409286,
            0.10907224622337,
            0.999921871948,
            0.999921871948,
            0.99503719020999,
            0.99503719020999,
            1,
            1,
        };
        ref.halfway_safeties = {
            17.391607656793,
            14.968644196913,
            9.9503719020999,
            14.882471509386,
            22.434755881362,
            39.0470100365853,
            22.438088639235,
            29.8360600858068,
            32.739905171863,
            15.672519698479,
            26.80540527207,
            2.9387549751221,
            4.4610799311799,
            39.5,
            19.877422680791,
            7.2794797676807,
            7.3110098175544,
            20,
            74.5,
        };

        if (test_->geometry_type() == "Geant4")
        {
            if (geant4_version() < Version{11, 3})
            {
                // Older versions of Geant4 have a bug in Arb8 that
                // overestimates safety distance to twisted surfaces
                ref.halfway_safeties[5] = 38.205672682313;
                ref.halfway_safeties[7] = 38.803595749271;
            }
            else if (geant4_version() < Version{11, 4}
                     && !CELERITAS_GEANT4_USOLIDS)
            {
                ref.halfway_safeties[5] = 39.751735748889;
                ref.halfway_safeties[7] = 33.070197064425;
            }
        }
        if (uses_vg_solids(test_->geometry_type()))
        {
            // VecGeom-based solids
            ref.halfway_safeties[4] = 17.4966506197896;
            ref.halfway_safeties[6] = 17.5;
            ref.halfway_safeties[8] = 29.1115376091067;
            ref.halfway_safeties[15] = 0.5;

            if (vecgeom_version() < Version{2, 2, 1})
            {
                // VecGeom before 2.2.1 uses the infinite extension of the
                // lower genPocone1 section, underestimating its safety
                ref.halfway_safeties[14] = 19.0382940808067;
            }
            ref.halfway_safeties[16] = 0.5;
        }
        delete_orange_safety(*test_, ref, result);

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("Middle +y");
        auto result = test_->track({0, -250, 0.5}, {0, 1, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "World",
            "tetrah1",
            "World",
            "box500",
            "World",
            "boolean1",
            "World",
            "boolean1",
            "World",
        };
        ref.volume_instances = {
            "World_PV",
            "tetrah1_PV",
            "World_PV",
            "box500_PV",
            "World_PV",
            "boolean1_PV",
            "World_PV",
            "boolean1_PV",
            "World_PV",
        };
        ref.distances = {
            105.03085028998,
            20.463165522069,
            99.505984187954,
            50,
            75,
            15,
            20,
            15,
            150,
        };
        ref.dot_normal = {
            0.92847669088526,
            0.70710678118655,
            1,
            1,
            1,
            1,
            1,
            1,
        };
        ref.halfway_safeties = {
            48.759348159052,
            7.2348215525988,
            35.180678093972,
            24.5,
            37.5,
            7.5,
            7.5,
            7.5,
            74.5,
        };

        delete_orange_safety(*test_, ref, result);

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// SIMPLE CMS
//---------------------------------------------------------------------------//
void SimpleCmsGeoTest::test_detailed_tracking() const
{
    auto safety_tol = test_->tracking_tol().safety;

    auto geo = test_->make_checked_track_view();
    geo = test_->make_initializer({0, 0, 0}, {0, 0, 1});
    EXPECT_EQ("vacuum_tube", test_->volume_name(geo));

    auto next = geo.find_next_step(from_cm(100));
    EXPECT_SOFT_EQ(100, to_cm(next.distance));
    EXPECT_FALSE(next.boundary);
    geo.move_internal(from_cm(20));
    EXPECT_SOFT_NEAR(30, to_cm(geo.find_safety()), safety_tol);

    geo.set_dir({1, 0, 0});
    next = geo.find_next_step(from_cm(50));
    EXPECT_SOFT_EQ(30, to_cm(next.distance));
    EXPECT_TRUE(next.boundary);

    geo.move_to_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_FALSE(geo.is_outside());
    EXPECT_VEC_SOFT_EQ((Real3{1, 0, 0}), geo.normal());

    geo.cross_boundary();
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());
    EXPECT_EQ("si_tracker", test_->volume_name(geo));
    EXPECT_VEC_SOFT_EQ(Real3({30, 0, 20}), to_cm(geo.pos()));
}

//---------------------------------------------------------------------------//
void SimpleCmsGeoTest::test_trace() const
{
    {
        SCOPED_TRACE("outward radially");
        auto result = test_->track({-75, 0, 0}, {1, 0, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "si_tracker",
            "vacuum_tube",
            "si_tracker",
            "em_calorimeter",
            "had_calorimeter",
            "sc_solenoid",
            "fe_muon_chambers",
            "world",
        };
        ref.volume_instances = {
            "si_tracker_pv",
            "vacuum_tube_pv",
            "si_tracker_pv",
            "em_calorimeter_pv",
            "had_calorimeter_pv",
            "sc_solenoid_pv",
            "iron_muon_chambers_pv",
            "world_PV",
        };
        ref.distances = {45, 60, 95, 50, 100, 100, 325, 300};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {22.5, 30, 47.5, 25, 50, 50, 162.5, 150};

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("backward along z");
        auto result = test_->track({25, 0, 701}, {0, 0, -1});

        GenericGeoTrackingResult ref;
        ref.volumes = {"world", "vacuum_tube", "world"};
        ref.volume_instances = {"world_PV", "vacuum_tube_pv", "world_PV"};
        ref.distances = {1, 1400, 1300};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {0.5, 5, 650};

        auto tol = test_->tracking_tol();
        fixup_orange(*test_, ref, result, "world");
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// TESTEM3 NESTED
//---------------------------------------------------------------------------//
void TestEm3GeoTest::test_trace() const
{
    {
        auto result = test_->track({-20.1}, {1, 0, 0}, /*max_steps=*/250);
        result.volume_instances.clear();  // boring

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world", "pb",  "lar",   "pb",  "lar", "pb",  "lar", "pb",  "lar",
            "pb",    "lar", "pb",    "lar", "pb",  "lar", "pb",  "lar", "pb",
            "lar",   "pb",  "lar",   "pb",  "lar", "pb",  "lar", "pb",  "lar",
            "pb",    "lar", "pb",    "lar", "pb",  "lar", "pb",  "lar", "pb",
            "lar",   "pb",  "lar",   "pb",  "lar", "pb",  "lar", "pb",  "lar",
            "pb",    "lar", "pb",    "lar", "pb",  "lar", "pb",  "lar", "pb",
            "lar",   "pb",  "lar",   "pb",  "lar", "pb",  "lar", "pb",  "lar",
            "pb",    "lar", "pb",    "lar", "pb",  "lar", "pb",  "lar", "pb",
            "lar",   "pb",  "lar",   "pb",  "lar", "pb",  "lar", "pb",  "lar",
            "pb",    "lar", "pb",    "lar", "pb",  "lar", "pb",  "lar", "pb",
            "lar",   "pb",  "lar",   "pb",  "lar", "pb",  "lar", "pb",  "lar",
            "pb",    "lar", "world",
        };
        ref.volume_instances = {};
        ref.distances = {
            0.1,  0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23,
            0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23,
            0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23,
            0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23,
            0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 4,
        };
        ref.halfway_safeties = {
            0.050, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115, 0.285, 2,
        };

        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// TESTEM3 FLAT
//---------------------------------------------------------------------------//
void TestEm3FlatGeoTest::test_trace() const
{
    {
        auto result = test_->track({-20.1}, {1, 0, 0}, 150);
        result.volume_instances.clear();  // boring

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",       "gap_0",  "absorber_0",  "gap_1",
            "absorber_1",  "gap_2",  "absorber_2",  "gap_3",
            "absorber_3",  "gap_4",  "absorber_4",  "gap_5",
            "absorber_5",  "gap_6",  "absorber_6",  "gap_7",
            "absorber_7",  "gap_8",  "absorber_8",  "gap_9",
            "absorber_9",  "gap_10", "absorber_10", "gap_11",
            "absorber_11", "gap_12", "absorber_12", "gap_13",
            "absorber_13", "gap_14", "absorber_14", "gap_15",
            "absorber_15", "gap_16", "absorber_16", "gap_17",
            "absorber_17", "gap_18", "absorber_18", "gap_19",
            "absorber_19", "gap_20", "absorber_20", "gap_21",
            "absorber_21", "gap_22", "absorber_22", "gap_23",
            "absorber_23", "gap_24", "absorber_24", "gap_25",
            "absorber_25", "gap_26", "absorber_26", "gap_27",
            "absorber_27", "gap_28", "absorber_28", "gap_29",
            "absorber_29", "gap_30", "absorber_30", "gap_31",
            "absorber_31", "gap_32", "absorber_32", "gap_33",
            "absorber_33", "gap_34", "absorber_34", "gap_35",
            "absorber_35", "gap_36", "absorber_36", "gap_37",
            "absorber_37", "gap_38", "absorber_38", "gap_39",
            "absorber_39", "gap_40", "absorber_40", "gap_41",
            "absorber_41", "gap_42", "absorber_42", "gap_43",
            "absorber_43", "gap_44", "absorber_44", "gap_45",
            "absorber_45", "gap_46", "absorber_46", "gap_47",
            "absorber_47", "gap_48", "absorber_48", "gap_49",
            "absorber_49", "world",
        };
        ref.distances = {
            0.1,  0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23,
            0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23,
            0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23,
            0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23,
            0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57, 0.23, 0.57,
            0.23, 0.57, 4,
        };
        ref.halfway_safeties = {
            0.0500, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115,  0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285,  0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115,  0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285,  0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115,  0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285,  0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115,  0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285,  0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115,  0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115,
            0.285,  0.115, 0.285, 0.115, 0.285, 0.115, 0.285, 0.115, 0.285,
            0.115,  0.285, 2,
        };
        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// TILECAL PLUG
//---------------------------------------------------------------------------//
void TilecalPlugGeoTest::test_trace() const
{
    {
        SCOPED_TRACE("+z lo");
        auto result = test_->track({5.75, 0.01, -40}, {0, 0, 1});
        GenericGeoTrackingResult ref;
        ref.volumes = {
            "Tile_ITCModule",
            "Tile_Plug1Module",
            "Tile_Absorber",
            "Tile_Plug1Module",
        };
        ref.volume_instances = {
            "Tile_ITCModule_PV",
            "Tile_Plug1Module",
            "Tile_Absorber",
            "Tile_Plug1Module",
        };
        ref.distances = {22.9425, 0.115, 42, 37};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {9.7, 0.0575, 9.7, 9.7};
        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        SCOPED_TRACE("+z hi");
        auto result = test_->track({6.25, 0.01, -40}, {0, 0, 1});
        GenericGeoTrackingResult ref;
        ref.volumes = {"Tile_ITCModule", "Tile_Absorber", "Tile_Plug1Module"};
        ref.volume_instances
            = {"Tile_ITCModule_PV", "Tile_Absorber", "Tile_Plug1Module"};
        ref.distances = {23.0575, 42, 37};
        // All surface normals are along track dir: ref.dot_normal = {}
        ref.halfway_safeties = {9.2, 9.2, 9.2};
        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// TINY GAP
//---------------------------------------------------------------------------//
/*!
 * A track reflected at the second box must return to the gap, not stay inside.
 */
void TinyGapGeoTest::test_reflect_after_push() const
{
    if (CELERITAS_REAL_TYPE != CELERITAS_REAL_TYPE_DOUBLE)
    {
        GTEST_SKIP() << "The gap is only resolved in double precision";
    }

    auto geo = test_->make_checked_track_view();
    geo.check_zero_distance(false);
    geo = test_->make_initializer({0, 0, -1}, {0, 0, 1});
    ASSERT_FALSE(geo.is_outside());
    EXPECT_EQ("lower", test_->volume_name(geo));

    // Leave the lower box into the gap
    auto next = geo.find_next_step(from_cm(10.0));
    ASSERT_TRUE(next.boundary);
    geo.move_to_boundary();
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    geo.cross_boundary();
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    if (test_->geometry_type() != "ORANGE")
    {
        // Gap isn't deleted by ORANGE
        EXPECT_EQ("world", test_->volume_name(geo));

        // Enter the upper box across the tiny gap
        next = geo.find_next_step(from_cm(10.0));
        ASSERT_TRUE(next.boundary);
        geo.move_to_boundary();
        EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
        geo.cross_boundary();
        EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    }
    EXPECT_EQ("upper", test_->volume_name(geo));

    // Reflect: the track is now incident on the surface it just crossed, and
    // crossing again must return to the gap
    geo.set_dir({0, 0, -1});
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    geo.cross_boundary();
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    if (test_->geometry_type() != "ORANGE")
    {
        EXPECT_EQ("world", test_->volume_name(geo));
        next = geo.find_next_step(from_cm(10.0));
        ASSERT_TRUE(next.boundary);
        geo.move_to_boundary();
        geo.cross_boundary();
    }
    EXPECT_EQ("lower", test_->volume_name(geo));
}

//---------------------------------------------------------------------------//
// TRANSFORMED BOX
//---------------------------------------------------------------------------//
//! Test geometry accessors
void TransformedBoxGeoTest::test_accessors() const
{
    auto const& geo = *test_->geometry_interface();

    auto expected_bbox = calc_expected_bbox(
        test_->geometry_type(), {-50., -50., -50.}, {50., 50., 50.});
    auto const& bbox = geo.bbox();
    EXPECT_VEC_SOFT_EQ(expected_bbox.lower(), to_cm(bbox.lower()));
    EXPECT_VEC_SOFT_EQ(expected_bbox.upper(), to_cm(bbox.upper()));
}

//---------------------------------------------------------------------------//
void TransformedBoxGeoTest::test_trace() const
{
    {
        auto result = test_->track({0, 0, -25}, {0, 0, 1});
        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",
            "simple",
            "world",
            "enclosing",
            "tiny",
            "enclosing",
            "world",
            "simple",
            "world",
        };
        ref.volume_instances = {
            "world_PV",
            "transrot",
            "world_PV",
            "default",
            "rot",
            "default",
            "world_PV",
            "trans",
            "world_PV",
        };
        ref.distances = {
            13,
            4,
            6,
            1.75,
            0.5,
            1.75,
            6,
            4,
            38,
        };
        ref.dot_normal = {
            0.5,
            0.5,
            1,
            1,
            1,
            1,
            1,
            1,
        };
        ref.halfway_safeties = {
            5.3612159321677,
            1,
            2.3301270189222,
            0.875,
            0.25,
            0.875,
            3,
            1,
            19,
        };

        auto tol = test_->tracking_tol();
        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        auto result = test_->track({0.25, 0, -25}, {0, 0, 1});
        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",
            "simple",
            "world",
            "enclosing",
            "tiny",
            "enclosing",
            "world",
            "simple",
            "world",
        };
        ref.volume_instances = {
            "world_PV",
            "transrot",
            "world_PV",
            "default",
            "rot",
            "default",
            "world_PV",
            "trans",
            "world_PV",
        };
        ref.distances = {
            12.834936490539,
            3.7320508075689,
            6.4330127018922,
            1.75,
            0.5,
            1.75,
            6,
            4,
            38,
        };
        ref.dot_normal = {
            0.86602540378444,
            0.5,
            1,
            1,
            1,
            1,
            1,
            1,
        };
        ref.halfway_safeties = {
            5.5576905283833,
            0.93301270189222,
            2.0176270189222,
            0.75,
            0.25,
            0.75,
            3,
            0.75,
            19,
        };

        auto tol = test_->tracking_tol();
        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        auto result = test_->track({0, 0.25, -25}, {0, 0, 1});

        GenericGeoTrackingResult ref;
        ref.volumes = {
            "world",
            "simple",
            "world",
            "enclosing",
            "tiny",
            "enclosing",
            "world",
            "simple",
            "world",
        };
        ref.volume_instances = {
            "world_PV",
            "transrot",
            "world_PV",
            "default",
            "rot",
            "default",
            "world_PV",
            "trans",
            "world_PV",
        };
        ref.distances = {
            13,
            4,
            6,
            1.75,
            0.5,
            1.75,
            6,
            4,
            38,
        };
        ref.dot_normal = {
            0.5,
            0.5,
            1,
            1,
            1,
            1,
            1,
            1,
        };
        ref.halfway_safeties = {
            5.3612159321677,
            1,
            2.3301270189222,
            0.875,
            0.12530113594871,
            0.875,
            3,
            1,
            19,
        };

        auto tol = test_->tracking_tol();
        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        auto result = test_->track({0.01, -20, 0.20}, {0, 1, 0});

        GenericGeoTrackingResult ref;
        ref.volumes = {"world", "enclosing", "tiny", "enclosing", "world"};
        ref.volume_instances
            = {"world_PV", "default", "rot", "default", "world_PV"};
        ref.distances
            = {18.5, 1.1250390198213, 0.75090449735279, 1.1240564828259, 48.5};
        ref.dot_normal = {1, 0.99879545620517, 0.99879545620517, 1};
        ref.halfway_safeties
            = {9.25, 0.56184193052552, 0.05, 0.56135125378224, 24.25};

        auto tol = test_->tracking_tol();
        delete_orange_safety(*test_, ref, result);
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// TRANSFORMED BOX
//---------------------------------------------------------------------------//
//! Test geometry accessors
void TwoBoxesGeoTest::test_accessors() const
{
    auto const& geo = *test_->geometry_interface();
    auto expected_bbox = calc_expected_bbox(
        test_->geometry_type(), {-500., -500., -500.}, {500., 500., 500.});
    auto const& bbox = geo.bbox();
    EXPECT_VEC_SOFT_EQ(expected_bbox.lower(), to_cm(bbox.lower()));
    EXPECT_VEC_SOFT_EQ(expected_bbox.upper(), to_cm(bbox.upper()));
}

void TwoBoxesGeoTest::test_detailed_tracking() const
{
    auto safety_tol = test_->tracking_tol().safety;

    auto geo = test_->make_checked_track_view();
    geo = test_->make_initializer({0, 0, 0}, {0, 0, 1});
    EXPECT_FALSE(geo.is_outside());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // Move along a straigiht line
    auto next = geo.find_next_step(from_cm(1.25));
    EXPECT_SOFT_EQ(1.25, to_cm(next.distance));
    EXPECT_FALSE(next.boundary);
    geo.move_internal(from_cm(1.25));
    EXPECT_VEC_EQ(from_cm(Real3{0, 0, 1.25}), geo.pos());

    // Move within the safety sphere
    real_type expected_safety = 5 - 1.25;
    EXPECT_SOFT_NEAR(expected_safety, to_cm(geo.find_safety()), safety_tol);
    geo.move_internal(from_cm(Real3{2, 1, 1.25}));
    EXPECT_VEC_EQ(from_cm(Real3{2, 1, 1.25}), geo.pos());
    EXPECT_FALSE(geo.is_on_boundary());

    // Change direction and try again (hit)
    geo.set_dir({1, 0, 0});
    next = geo.find_next_step(from_cm(50));
    EXPECT_SOFT_EQ(3, to_cm(next.distance));
    EXPECT_TRUE(next.boundary);

    geo.move_to_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_FALSE(geo.is_outside());
    EXPECT_VEC_SOFT_EQ((Real3{1, 0, 0}), geo.normal());
    geo.cross_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("world", test_->volume_name(geo));
    EXPECT_VEC_SOFT_EQ(Real3({5, 1, 1.25}), to_cm(geo.pos()));

    // Scatter to tangent along boundary
    constexpr real_type dx
        = (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_DOUBLE ? 1e-8 : 1e-4);
    geo.set_dir({dx, 1, 0});
    next = geo.find_next_step(from_cm(1000));
    EXPECT_SOFT_EQ(499, to_cm(next.distance));
    EXPECT_TRUE(next.boundary);
    geo.move_internal(from_cm(2));

    // Scatter back inside
    geo.set_dir({-1, 0, 0});
    next = geo.find_next_step(from_cm(1000));
    EXPECT_TRUE(next.boundary);
    EXPECT_SOFT_NEAR(2 * dx, to_cm(next.distance), 1e-4_r);
    geo.move_to_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), geo.normal());

    geo.cross_boundary();
    if (test_->geometry_type() != "Geant4")
    {
        // Sign changes after crossing
        EXPECT_VEC_SOFT_EQ((Real3{1, 0, 0}), geo.normal());
    }
    else
    {
        // Original normal is retained for Geant4
        EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), geo.normal());
    }

    EXPECT_FALSE(geo.is_outside());
    EXPECT_EQ("inner", test_->volume_name(geo));
    EXPECT_VEC_SOFT_EQ(Real3({5, 3, 1.25}), to_cm(geo.pos()));
}

/*!
 * Cross into a new volume and then reflect into the old.
 *
 * This is how optical physics is performed: we enter the new volume to
 * determine its characteristics, then apply the optical surface crossing,
 * which might reflect back into the original.
 */
void TwoBoxesGeoTest::test_reentrant() const
{
    auto geo = test_->make_checked_track_view();
    constexpr auto dx = 1_r / constants::sqrt_two;
    auto const& bbox = test_->geometry_interface()->bbox();
    real_type const max_distance = distance(bbox.lower(), bbox.upper());

    // Starting left of edge (-), headed down right (+,-)
    geo = test_->make_initializer({5 - dx, dx, 0}, {dx, -dx, 0});
    ASSERT_EQ(GeoStatus::interior, geo.geo_status());
    EXPECT_EQ("inner", test_->volume_name(geo));
    EXPECT_EQ(GeoStatus::interior, geo.geo_status());

    // Check for surfaces up to a distance of 4 units away
    auto next = geo.find_next_step(from_cm(4.0));
    EXPECT_SOFT_EQ(1.0, to_cm(next.distance));
    EXPECT_TRUE(next.boundary);

    // Move to boundary (-; +,-)
    geo.move_to_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // Cross into the new volume, needed for optical physics (+; +,-)
    geo.cross_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());
    EXPECT_EQ("world", test_->volume_name(geo));

    // Reflect normal to surface  (+; -,-)
    geo.set_dir(Real3{-dx, -dx, 0});
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());
    EXPECT_EQ("world", test_->volume_name(geo));
    ASSERT_NO_THROW(geo.cross_boundary());
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // Find the next boundary and make sure that nearer distances aren't
    // accepted
    next = geo.find_next_step(max_distance);
    EXPECT_SOFT_EQ(10 * dx, to_cm(next.distance));
    EXPECT_TRUE(next.boundary);
    EXPECT_TRUE(geo.is_on_boundary());
}

/*!
 * Emulate an edge case with field propagation plus MSC.
 *
 * - Propagation moves to the boundary
 * - Field momentum update points the direction back inside
 * - MSC update points the direction back out
 */
void TwoBoxesGeoTest::test_reentrant_undo() const
{
    auto geo = test_->make_checked_track_view();
    constexpr auto dx = 1_r / constants::sqrt_two;

    // Starting left of edge (-), headed down right (+,-)
    geo = test_->make_initializer({5 - dx, dx, 0}, {dx, -dx, 0});
    ASSERT_FALSE(geo.is_outside());
    ASSERT_EQ(GeoStatus::interior, geo.geo_status());
    EXPECT_EQ("inner", test_->volume_name(geo));
    EXPECT_EQ(GeoStatus::interior, geo.geo_status());

    // Check for surfaces up to a distance of 4 units away
    auto next = geo.find_next_step(from_cm(4.0));
    EXPECT_SOFT_EQ(1.0, to_cm(next.distance));
    EXPECT_TRUE(next.boundary);

    // Propagate: move to boundary (-; +,-)
    geo.move_to_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // Momentum update: point back inward (-; -,-)
    geo.set_dir(Real3{-dx, -dx, 0});
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // Scatter: point back out (-; +,-)
    geo.set_dir(Real3{dx, -dx, 0});
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // Crossing *will* change volumes (+; +,-)
    geo.cross_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("world", test_->volume_name(geo));
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());

    // Make sure we're not intersecting by accident
    next = geo.find_next_step(from_cm(10.0));
    EXPECT_SOFT_EQ(10.0, to_cm(next.distance));
    EXPECT_FALSE(next.boundary);
    EXPECT_TRUE(geo.is_on_boundary());
}

//---------------------------------------------------------------------------//
/*!
 * Approach the +x face of the inner box like the field propagator.
 *
 * Starting at x = 3 along +x: discard an intersection far from the end of the
 * curved substep and retry along the chord of a shorter one; move to the end
 * of a chord whose extended search hits the boundary past the end of the
 * step; and move to the boundary found just past the end of the last chord.
 */
CheckedGeoTrackView TwoBoxesGeoTest::approach_with_substeps() const
{
    constexpr auto dx = 1_r / constants::sqrt_two;

    auto geo = test_->make_checked_track_view();

    geo = test_->make_initializer({3, 0, 0}, {1, 0, 0});
    EXPECT_EQ("inner", test_->volume_name(geo));

    // The chord hits the boundary far from the end of the curved substep:
    // discard the intersection
    auto next = geo.find_next_step(from_cm(4.0));
    EXPECT_TRUE(next.boundary);
    EXPECT_SOFT_EQ(2.0, to_cm(next.distance));
    EXPECT_FALSE(geo.is_on_boundary());

    // Retry along the chord of a shorter substep, which stays inside
    geo.set_dir({dx, dx, 0});
    next = geo.find_next_step(from_cm(1.0));
    EXPECT_FALSE(next.boundary);
    EXPECT_SOFT_EQ(1.0, to_cm(next.distance));
    geo.move_internal(from_cm(Real3{3 + dx, dx, 0}));
    EXPECT_FALSE(geo.is_on_boundary());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // The search past the end of the next chord hits the boundary, but the
    // step ends first: move to the end of the chord instead
    geo.set_dir({1, 0, 0});
    next = geo.find_next_step(from_cm(1.25 + 0.1));
    EXPECT_TRUE(next.boundary);
    EXPECT_SOFT_EQ(2 - dx, to_cm(next.distance));
    geo.move_internal(from_cm(Real3{3 + dx + 1.25, dx, 0}));
    EXPECT_FALSE(geo.is_on_boundary());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // The search past the end of the next chord hits the boundary within the
    // step: move to the boundary
    next = geo.find_next_step(from_cm(0.04 + 0.01));
    EXPECT_TRUE(next.boundary);
    EXPECT_SOFT_EQ(0.75 - dx, to_cm(next.distance));
    geo.move_to_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("inner", test_->volume_name(geo));
    EXPECT_VEC_SOFT_EQ((Real3{5, dx, 0}), to_cm(geo.pos()));

    return geo;
}

//---------------------------------------------------------------------------//
/*!
 * Emulate the geometry calls of the field propagator's substep loop.
 *
 * The field propagator intersects the straight chord of each curved substep,
 * searching a little past its end, and only moves to a boundary that is close
 * to the end of the substep. Otherwise it discards the intersection, changes
 * direction along the chord of a shorter substep, and searches again. It
 * moves internally to the end of an accepted substep, including when the
 * boundary lies just past the end of the step.
 *
 * After crossing, a track whose chords curve back toward the surface it is on
 * finds it at (nearly) zero distance, which is also discarded; if no substep
 * can move, the track is bumped along its final direction.
 */
void TwoBoxesGeoTest::test_substep_retry() const
{
    constexpr auto dx = 1_r / constants::sqrt_two;
    auto geo = this->approach_with_substeps();

    // The final momentum still points outward
    geo.set_dir({dx, dx, 0});
    geo.cross_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("world", test_->volume_name(geo));
    EXPECT_NORMAL_EQUIV((Real3{1, 0, 0}), geo.normal());

    // The chords of the next substeps curve back toward the surface: discard
    // their (nearly) zero-distance intersections
    for (Real3 const& dir : {Real3{-dx, dx, 0}, Real3{-0.6, 0.8, 0}})
    {
        geo.set_dir(dir);
        auto next = geo.find_next_step(from_cm(1.0));
        EXPECT_TRUE(next.boundary);
        EXPECT_LT(to_cm(next.distance), 1e-6_r);
        EXPECT_TRUE(geo.is_on_boundary());
        EXPECT_EQ("world", test_->volume_name(geo));
    }

    // No substep could move: bump along the final direction
    geo.set_dir({dx, dx, 0});
    constexpr real_type bump{1e-4};
    geo.move_internal(from_cm(Real3{5 + bump * dx, dx + bump * dx, 0}));
    EXPECT_FALSE(geo.is_on_boundary());
    EXPECT_EQ("world", test_->volume_name(geo));

    // Make sure we're not intersecting by accident
    auto next = geo.find_next_step(from_cm(10.0));
    EXPECT_FALSE(next.boundary);
    EXPECT_SOFT_EQ(10.0, to_cm(next.distance));
}

//---------------------------------------------------------------------------//
/*!
 * Approach a boundary like the field propagator, then scatter back inside.
 *
 * This is the same approach as \c test_substep_retry , but the final direction
 * after moving to the boundary points back into the original volume, so
 * crossing should not change volumes.
 */
void TwoBoxesGeoTest::test_substep_retry_backscatter() const
{
    constexpr auto dx = 1_r / constants::sqrt_two;
    auto geo = this->approach_with_substeps();

    // Scattering on the boundary points the track back inside
    geo.set_dir({-dx, dx, 0_r});
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // Crossing should *not* change volumes
    geo.cross_boundary();
    EXPECT_TRUE(geo.is_on_boundary());
    EXPECT_EQ("inner", test_->volume_name(geo));

    // The next boundary is the +y face of the inner box
    auto next = geo.find_next_step(from_cm(100.0));
    EXPECT_TRUE(next.boundary);
    if ("inner" == test_->volume_name(geo))
    {
        EXPECT_SOFT_EQ((5 - dx) / dx, to_cm(next.distance));
    }
    else
    {
        // Reentrant/zero distance/bump for VecGeom
        EXPECT_LT(to_cm(next.distance), 1e-5_r);
    }
}

/*!
 * Instead of crossing into a new volume, reflect without exiting.
 *
 * This simulates a looping track almost tangent to a geometry boundary.
 * The end-of-step direction is changed to account for the momentum vector's
 * end-of-step state, and the boundary isn't actually exited when we call cross
 * boundary.
 */
void TwoBoxesGeoTest::test_tangent() const
{
    constexpr auto dx = 1_r / constants::sqrt_two;
    auto const& bbox = test_->geometry_interface()->bbox();
    real_type const max_distance = distance(bbox.lower(), bbox.upper());

    // Starting left of edge (-), headed down right (+,-)
    auto geo = test_->make_checked_track_view();
    {
        SCOPED_TRACE("in first volume");
        geo = test_->make_initializer({5_r - dx, dx, 0}, {dx, -dx, 0});
        ASSERT_FALSE(geo.is_outside());
        ASSERT_EQ(GeoStatus::interior, geo.geo_status());
        EXPECT_EQ("inner", test_->volume_name(geo));
        EXPECT_FALSE(geo.is_on_boundary());

        // Check for surfaces up to a distance of 4 units away
        auto next = geo.find_next_step(from_cm(4.0));
        EXPECT_SOFT_EQ(1.0, to_cm(next.distance));
        EXPECT_TRUE(next.boundary);

        // Move to boundary (-; +,-)
        geo.move_to_boundary();
        EXPECT_TRUE(geo.is_on_boundary());
        EXPECT_EQ("inner", test_->volume_name(geo));

        // Reflect normal to surface (-; -,-)
        geo.set_dir(Real3{-dx, -dx, 0});
        EXPECT_TRUE(geo.is_on_boundary());
    }

    // Crossing should *not* change volumes (-; -,-)
    {
        SCOPED_TRACE("trying to cross");
        ASSERT_NO_THROW(geo.cross_boundary());
        EXPECT_TRUE(geo.is_on_boundary());
        EXPECT_EQ("inner", test_->volume_name(geo));
    }

    // Find the next boundary and make sure that nearer distances aren't
    // accepted
    {
        SCOPED_TRACE("checking internal distance");
        auto next = geo.find_next_step(max_distance);
        if ("inner" == test_->volume_name(geo))
        {
            // Typical case
            EXPECT_SOFT_EQ(10.0_r * dx, to_cm(next.distance));
        }
        else
        {
            // Reentrant/zero distance/bump for VecGeom
            EXPECT_LT(to_cm(next.distance), 1e-5_r);
        }
        EXPECT_TRUE(next.boundary);
        EXPECT_TRUE(geo.is_on_boundary());
    }
}

//---------------------------------------------------------------------------//
void TwoBoxesGeoTest::test_trace() const
{
    {
        auto result = test_->track({0, 0.25, -25}, {0, 0., 1});
        GenericGeoTrackingResult ref;
        ref.volumes = {"world", "inner", "world"};
        ref.volume_instances = {"world_PV", "inner_PV", "world_PV"};
        ref.distances = {20, 10, 495};
        ref.halfway_safeties = {10, 4.75, 247.5};
        ref.bumps = {};
        auto tol = test_->tracking_tol();
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
// ZNENV
//---------------------------------------------------------------------------//
void ZnenvGeoTest::test_trace() const
{
    // NOTE: This tests the capability of the G4PVDivision conversion based on
    // an ALICE component
    GenericGeoTrackingResult ref;
    ref.volumes = {
        "World", "ZNENV", "ZNST", "ZNST",  "ZNST",  "ZNST", "ZNST",
        "ZNST",  "ZNST",  "ZNST", "ZNST",  "ZNST",  "ZNST", "ZNST",
        "ZNST",  "ZNST",  "ZNST", "ZNST",  "ZNST",  "ZNST", "ZNST",
        "ZNST",  "ZNST",  "ZNST", "ZNENV", "World",
    };
    ref.distances = {
        6.38, 0.1,  0.32, 0.32, 0.32, 0.32, 0.32, 0.32,  0.32,
        0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 0.32,  0.32,
        0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 0.1,  46.38,
    };
    {
        auto result = test_->track({-10, 0.0001, 0}, {1, 0, 0});

        ref.volume_instances = {
            "World_PV",   "WorldBoxPV", "ZNST_PV@0", "ZNST_PV@1",
            "ZNST_PV@2",  "ZNST_PV@3",  "ZNST_PV@4", "ZNST_PV@5",
            "ZNST_PV@6",  "ZNST_PV@7",  "ZNST_PV@8", "ZNST_PV@9",
            "ZNST_PV@10", "ZNST_PV@0",  "ZNST_PV@1", "ZNST_PV@2",
            "ZNST_PV@3",  "ZNST_PV@4",  "ZNST_PV@5", "ZNST_PV@6",
            "ZNST_PV@7",  "ZNST_PV@8",  "ZNST_PV@9", "ZNST_PV@10",
            "WorldBoxPV", "World_PV",
        };
        ref.halfway_safeties = {
            3.19, 0.05, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4,  1e-4,
            1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4,  1e-4,
            1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.05, 23.19,
        };

        auto tol = test_->tracking_tol();
        fixup_orange(*test_, ref, result, "World");
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        auto result = test_->track({0.0001, -10, 0}, {0, 1, 0});

        ref.volume_instances = {
            "World_PV",  "WorldBoxPV", "ZNST_PV@0", "ZNST_PV@0", "ZNST_PV@0",
            "ZNST_PV@0", "ZNST_PV@0",  "ZNST_PV@0", "ZNST_PV@0", "ZNST_PV@0",
            "ZNST_PV@0", "ZNST_PV@0",  "ZNST_PV@0", "ZNST_PV@0", "ZNST_PV@0",
            "ZNST_PV@0", "ZNST_PV@0",  "ZNST_PV@0", "ZNST_PV@0", "ZNST_PV@0",
            "ZNST_PV@0", "ZNST_PV@0",  "ZNST_PV@0", "ZNST_PV@0", "WorldBoxPV",
            "World_PV",
        };
        ref.halfway_safeties = {
            3.19, 0.05, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4,  1e-4,
            1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4,  1e-4,
            1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.05, 23.19,
        };

        auto tol = test_->tracking_tol();
        fixup_orange(*test_, ref, result, "World");
        EXPECT_REF_NEAR(ref, result, tol);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
