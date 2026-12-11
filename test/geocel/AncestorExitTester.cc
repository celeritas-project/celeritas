//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/AncestorExitTester.cc
//---------------------------------------------------------------------------//
#include "AncestorExitTester.hh"

#include <algorithm>
#include <gtest/gtest.h>

#include "corecel/Assert.hh"
#include "corecel/cont/Range.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "geocel/GeoParamsInterface.hh"

#include "GenericGeoTestInterface.hh"
#include "TestMacros.hh"

namespace celeritas
{
namespace test
{
namespace
{
//---------------------------------------------------------------------------//
//! Get the volume instances in the track's path
std::vector<VolumeInstanceId> get_path(GeoTrackInterface<real_type> const& geo)
{
    std::vector<VolumeInstanceId> result;
    if (!geo.is_outside())
    {
        geo.foreach_volume_path([&result](VolumeLevelId, VolumeInstanceId vi) {
            result.push_back(vi);
        });
    }
    return result;
}

//---------------------------------------------------------------------------//
//! Take a step to the next boundary and cross it, returning the distance
real_type step_across(CheckedGeoTrackView& geo, real_type max_distance)
{
    real_type result = geo.find_next_step(max_distance).distance;
    geo.move_to_boundary();
    geo.cross_boundary();
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Construct with the test and options.
 */
AncestorExitTester::AncestorExitTester(GenericGeoTestInterface* test,
                                       Input const& inp)
    : num_tracks_{inp.num_tracks}
    , tol_{inp.tol * test->unit_length().value}
    , bbox_{test->geometry_interface()->bbox()}
    , max_distance_{2 * distance(bbox_.lower(), bbox_.upper())}
    , geo_{test->make_checked_track_view()}
{
    CELER_EXPECT(num_tracks_ > 0);
    CELER_EXPECT(tol_ > 0);
    geo_.check_normal(false);
}

//---------------------------------------------------------------------------//
/*!
 * Check every enclosing volume of randomly sampled tracks.
 */
void AncestorExitTester::operator()()
{
    for (auto i : range(num_tracks_))
    {
        auto const init = this->sample_init();
        try
        {
            geo_ = init;
        }
        catch (CheckedGeoError const&)
        {
            // Inside the bounding box but outside the world
            continue;
        }
        auto const start_path = get_path(geo_);
        for (auto level : range(VolumeLevelId(start_path.size())))
        {
            SCOPED_TRACE(::testing::Message{}
                         << "track " << i << " in level " << level.get()
                         << " at " << init.pos << " along " << init.dir);
            this->check_level(init, start_path, level);
        }
    }
    // Make sure we tested nontrivial cases
    EXPECT_GT(num_daughter_, 0);
}

//---------------------------------------------------------------------------//
/*!
 * Sample a starting point inside the bounding box with an isotropic direction.
 *
 * The point stays off planes of symmetry and the world boundary.
 */
GeoTrackInitializer AncestorExitTester::sample_init()
{
    std::uniform_real_distribution<real_type> sample_01{0, 1};
    GeoTrackInitializer result;
    for (auto i : range(3))
    {
        auto const width = bbox_.upper()[i] - bbox_.lower()[i];
        result.pos[i]
            = bbox_.lower()[i]
              + width * (real_type(0.01) + real_type(0.98) * sample_01(rng_));
        result.dir[i] = 2 * sample_01(rng_) - 1;
    }
    result.dir = make_unit_vector(result.dir);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Check exiting the enclosing volume at one level of the starting path.
 */
void AncestorExitTester::check_level(GeoTrackInitializer const& init,
                                     VecVolInst const& start_path,
                                     VolumeLevelId level)
{
    auto const expected = this->track_reference(init, level);

    // Limit by a step that doesn't reach the boundary
    geo_ = init;
    auto next = geo_.find_exit_step(level, expected.exit.distance / 2);
    EXPECT_FALSE(next.boundary);
    EXPECT_REAL_EQ(expected.exit.distance / 2, next.distance);

    auto const relocated = this->check_relocate(level, expected.exit.distance);
    this->check_exit(init, start_path, level, expected);
    this->check_initialized(init, level, relocated);
}

//---------------------------------------------------------------------------//
/*!
 * Track from volume to volume until leaving the enclosing volume.
 *
 * The reference includes one step past the exit.
 */
auto AncestorExitTester::track_reference(GeoTrackInitializer const& init,
                                         VolumeLevelId level) -> Reference
{
    geo_ = init;
    auto const start = get_path(geo_);
    CELER_ASSERT(level < start.size());
    auto in_ancestor = [&](VecVolInst const& path) {
        return path.size() > level.get()
               && std::equal(start.begin(),
                             start.begin() + level.get() + 1,
                             path.begin());
    };

    Reference result;
    int remaining{10000};
    do
    {
        result.exit.distance += step_across(geo_, max_distance_);
        result.exit.path = get_path(geo_);
        CELER_VALIDATE(--remaining > 0, << "track is stuck: " << geo_);
    } while (in_ancestor(result.exit.path));

    if (!geo_.is_outside())
    {
        result.next.distance = step_across(geo_, max_distance_);
        result.next.path = get_path(geo_);
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Relocate at several points inside the enclosing volume.
 *
 * The distance to its exit must decrease accordingly.
 */
auto AncestorExitTester::check_relocate(
    VolumeLevelId level, real_type exit_distance) -> std::vector<Waypoint>
{
    std::vector<Waypoint> result;
    real_type moved{0};
    for (real_type frac : {0.05, 0.31, 0.5, 0.74, 0.93})
    {
        geo_.move_relocate(level, frac * exit_distance - moved);
        moved = frac * exit_distance;
        result.push_back({moved, get_path(geo_)});

        auto next = geo_.find_exit_step(level, max_distance_);
        EXPECT_TRUE(next.boundary);
        EXPECT_NEAR(exit_distance - moved, next.distance, tol_);
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Move to the exit of the enclosing volume, cross it, and take a step.
 */
void AncestorExitTester::check_exit(GeoTrackInitializer const& init,
                                    VecVolInst const& start_path,
                                    VolumeLevelId level,
                                    Reference const& expected)
{
    // Move to the ancestor boundary
    geo_.move_to_exit();
    EXPECT_TRUE(geo_.is_on_boundary());
    auto path = get_path(geo_);
    ASSERT_EQ(level.get() + 1, path.size());
    EXPECT_TRUE(std::equal(path.begin(), path.end(), start_path.begin()));
    EXPECT_NEAR(expected.exit.distance, distance(geo_.pos(), init.pos), tol_);

    // Leave the ancestor and take another step
    geo_.cross_boundary();
    EXPECT_EQ(expected.exit.path, get_path(geo_));
    if (!geo_.is_outside())
    {
        EXPECT_TRUE(geo_.is_on_boundary());
        EXPECT_NEAR(expected.next.distance,
                    geo_.find_next_step(max_distance_).distance,
                    tol_);
        geo_.move_to_boundary();
        geo_.cross_boundary();
        EXPECT_EQ(expected.next.path, get_path(geo_));
    }
}

//---------------------------------------------------------------------------//
/*!
 * Check that the relocated states match newly initialized ones.
 */
void AncestorExitTester::check_initialized(
    GeoTrackInitializer const& init,
    VolumeLevelId level,
    std::vector<Waypoint> const& relocated)
{
    for (auto const& r : relocated)
    {
        geo_ = {init.pos + r.distance * init.dir, init.dir};
        EXPECT_EQ(get_path(geo_), r.path) << geo_;
        num_daughter_ += (r.path.size() > level.get() + 1);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
