//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/AncestorExitTester.hh
//---------------------------------------------------------------------------//
#pragma once

#include <random>
#include <vector>

#include "corecel/Types.hh"
#include "geocel/BoundingBox.hh"
#include "geocel/CheckedGeoTrackView.hh"
#include "geocel/Types.hh"

namespace celeritas
{
namespace test
{
class GenericGeoTestInterface;

//---------------------------------------------------------------------------//
/*!
 * Check exiting and relocating inside every enclosing volume.
 *
 * Random tracks are started inside the geometry's bounding box. For each
 * level of each track's volume path, the result of tracking from volume to
 * volume until leaving that enclosing volume is the reference for:
 * - a step limited before the exit,
 * - relocating at several points inside the enclosing volume,
 * - moving to its exit and crossing it, and
 * - initializing new tracks at the relocated points.
 *
 * \note Track views created by this test share a track slot.
 */
class AncestorExitTester
{
  public:
    //! Test options
    struct Input
    {
        //! Number of randomly sampled tracks
        size_type num_tracks{};
        //! Distance tolerance, in units of the test's length
        real_type tol{};
    };

  public:
    // Construct with the test and options
    AncestorExitTester(GenericGeoTestInterface* test, Input const& inp);

    // Run the test
    void operator()();

  private:
    //// TYPES ////

    using VecVolInst = std::vector<VolumeInstanceId>;

    //! Distance traveled and path after moving
    struct Waypoint
    {
        real_type distance{0};
        VecVolInst path;
    };

    //! Expected results from tracking between volumes
    struct Reference
    {
        Waypoint exit;  //!< After leaving the enclosing volume
        Waypoint next;  //!< After taking one more step
    };

    //// DATA ////

    size_type num_tracks_;
    real_type tol_;
    BoundingBox<real_type> bbox_;
    real_type max_distance_;
    std::mt19937 rng_{12345};
    CheckedGeoTrackView geo_;
    size_type num_daughter_{0};

    //// HELPER FUNCTIONS ////

    GeoTrackInitializer sample_init();
    void check_level(GeoTrackInitializer const& init,
                     VecVolInst const& start_path,
                     VolumeLevelId level);
    Reference track_reference(GeoTrackInitializer const& init,
                              VolumeLevelId level);
    std::vector<Waypoint> check_relocate(VolumeLevelId level,
                                         real_type exit_distance);
    void check_exit(GeoTrackInitializer const& init,
                    VecVolInst const& start_path,
                    VolumeLevelId level,
                    Reference const& expected);
    void check_initialized(GeoTrackInitializer const& init,
                           VolumeLevelId level,
                           std::vector<Waypoint> const& relocated);
};

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
