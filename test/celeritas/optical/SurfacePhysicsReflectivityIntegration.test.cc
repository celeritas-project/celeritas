//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/SurfacePhysicsReflectivityIntegration.test.cc
//---------------------------------------------------------------------------//
#include <array>
#include <iterator>
#include <vector>

#include "corecel/math/Turn.hh"
#include "celeritas/inp/Tracking.hh"
#include "celeritas/optical/SimParams.hh"

#include "SurfacePhysicsIntegrationTestBase.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace optical
{
namespace test
{
//---------------------------------------------------------------------------//

struct ReflectivityResults
{
    size_type num_absorbed{0};
    size_type num_transmitted{0};
    size_type num_interacted{0};
};

//---------------------------------------------------------------------------//
/*!
 * Collect results based on whether interacted (back-scattering), transmitted,
 * or absorbed.
 */
struct CollectResults
{
    ReflectivityResults results;
    size_type num_failed{0};

    //! Score track
    void operator()(CoreTrackView const& track)
    {
        if (track.sim().status() == TrackStatus::alive)
        {
            auto vol = track.geometry().volume_instance_id();
            if (vol == VolumeInstanceId{1})
            {
                results.num_interacted++;
                return;
            }
            else if (vol == VolumeInstanceId{2})
            {
                results.num_transmitted++;
                return;
            }
        }
        else if (track.sim().status() == TrackStatus::killed)
        {
            results.num_absorbed++;
            return;
        }

        num_failed++;
    }
};

//---------------------------------------------------------------------------//
// TEST CHASSIS
//---------------------------------------------------------------------------//
/*!
 * Base class for testing surface reflectivity models.
 *
 * Sub-classes should use polished roughness and trivial back-scattering to
 * ensure interaction results correspond to reflections, transmitted results
 * correspond to refractions, and absorb results are the only killed tracks.
 */
class SurfacePhysicsReflectivityIntegrationTest
    : public SurfacePhysicsIntegrationTestBase
{
  public:
    void run(size_type loops, ReflectivityResults const& expected)
    {
        this->create_collector<CollectResults>(collect_);

        this->initialize_run();

        for ([[maybe_unused]] auto i : range(loops))
        {
            this->run_step(RealTurn(0.0));  // along x = 0
        }

        if (reference_configuration)
        {
            EXPECT_EQ(0, collect_.num_failed);
            EXPECT_EQ(expected.num_absorbed, collect_.results.num_absorbed);
            EXPECT_EQ(expected.num_interacted, collect_.results.num_interacted);
            EXPECT_EQ(expected.num_transmitted,
                      collect_.results.num_transmitted);
        }
    }

  private:
    CollectResults collect_;
};

//---------------------------------------------------------------------------//
/*!
 * Fresnel reflectivity model.
 *
 * Always interacts.
 */
class SurfacePhysicsIntegrationFresnelTest
    : public SurfacePhysicsReflectivityIntegrationTest
{
  public:
    void setup_surface_models(inp::OpticalSurfacePhysics& input) const final
    {
        PhysSurfaceId phys_surface{0};

        // center-top surface

        input.materials.push_back({});
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});
        input.reflectivity.fresnel.emplace(phys_surface,
                                           inp::FresnelReflection{});
        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::backscatter);
    }
};

//---------------------------------------------------------------------------//
/*!
 * Grid reflectivity model.
 *
 * Interact with a user defined grid probability.
 */
class SurfacePhysicsIntegrationGridTest
    : public SurfacePhysicsReflectivityIntegrationTest
{
  public:
    void setup_surface_models(inp::OpticalSurfacePhysics& input) const final
    {
        PhysSurfaceId phys_surface{0};

        // center-top surface

        input.materials.push_back({});
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});
        input.reflectivity.grid.emplace(phys_surface, [] {
            inp::GridReflection refl;
            std::vector<double> xs{1e-6, 2e-6, 4e-6, 5e-6, 7e-6, 8e-6};
            refl.reflectivity = inp::Grid{xs, {0.0, 0.7, 0.7, 0.75, 0.33, 0.0}};
            refl.transmittance = inp::Grid{xs, {0, 0.1, 0.1, 0.2, 0.1, 0}};
            return refl;
        }());
        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::backscatter);
    }
};

//---------------------------------------------------------------------------//
/*!
 * Grid reflectivity model with quantum efficiency.
 *
 * Interact with a user defined grid probability.
 */
class SurfacePhysicsIntegrationEfficiencyTest
    : public SurfacePhysicsReflectivityIntegrationTest
{
  public:
    void setup_surface_models(inp::OpticalSurfacePhysics& input) const final
    {
        PhysSurfaceId phys_surface{0};

        // center-top surface

        input.materials.push_back({});
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});
        input.reflectivity.grid.emplace(phys_surface, [] {
            inp::GridReflection refl;
            std::vector<double> xs{1e-6, 2e-6, 4e-6, 5e-6, 7e-6, 8e-6};
            refl.reflectivity = inp::Grid{xs, {0.0, 0.2, 0.2, 0.75, 0.33, 0.0}};
            refl.transmittance = inp::Grid{xs, {0, 0.1, 0.1, 0.2, 0.1, 0}};
            refl.efficiency = inp::Grid{xs, {0, 0.6, 0.6, 0.1, 0, 0}};
            return refl;
        }());
        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::backscatter);
    }
};

//---------------------------------------------------------------------------//
/*!
 * Davis grid reflectivity with three incidence angle bins (30 degrees each)
 * of reflectivity 0, 0.5 and 1.
 */
inp::DavisGridReflection make_davis_grid_reflection()
{
    inp::DavisGridReflection refl;
    refl.incident_polar_grid = {Turn_t<double>{0}, Turn_t<double>{0.25}, 4};
    refl.reflectivity = {0.0, 0.5, 1.0};
    return refl;
}

//---------------------------------------------------------------------------//
/*!
 * Count the reflectivity action of photons at each incidence angle.
 *
 * Used with a trivial absorbing interaction, which kills a photon without
 * resetting the action that the reflectivity step chose.
 */
struct CollectActions
{
    //! Counts of {interact, refract} for each incidence angle
    std::vector<std::array<size_type, 2>> counts;
    size_type angle{0};
    size_type num_failed{0};

    //! Score track
    void operator()(CoreTrackView const& track)
    {
        if (track.sim().status() == TrackStatus::killed)
        {
            auto action = track.surface_physics().reflectivity_action();
            if (action == ReflectivityAction::interact
                || action == ReflectivityAction::refract)
            {
                counts.at(angle)[action == ReflectivityAction::refract]++;
                return;
            }
        }
        num_failed++;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Davis grid reflectivity model with an absorbing interaction.
 *
 * Both reflected and refracted photons reach the interaction step, which
 * absorbs them without resetting the action that the reflectivity step chose.
 */
class SurfacePhysicsIntegrationDavisActionTest
    : public SurfacePhysicsIntegrationTestBase
{
  public:
    void setup_surface_models(inp::OpticalSurfacePhysics& input) const final
    {
        PhysSurfaceId phys_surface{0};

        input.materials.push_back({});
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});
        input.reflectivity.davis_grid.emplace(phys_surface,
                                              make_davis_grid_reflection());
        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::absorb);
    }

    SPConstOpticalSim build_optical_sim() override
    {
        inp::OpticalTrackingLimits limits;
        limits.surface_substeps = surface_substeps_;
        return std::make_shared<SimParams>(limits);
    }

    //! Run photons at three incidence angles and check the action counts
    void run_and_check()
    {
        constexpr size_type num_repeats = 40;
        constexpr size_type num_photons = 100 * num_repeats;
        double const angles[] = {20, 45, 70};  // degrees

        this->create_collector<CollectActions>(collect_);
        this->initialize_run();
        collect_.counts.resize(std::size(angles));
        for (auto i : range(std::size(angles)))
        {
            collect_.angle = i;
            for ([[maybe_unused]] auto j : range(num_repeats))
            {
                this->run_step(RealTurn(angles[i] / 360));
            }
        }

        if (reference_configuration)
        {
            EXPECT_EQ(0, collect_.num_failed);
            // Reflectivity 0: all refract
            EXPECT_EQ(0, collect_.counts[0][0]);
            EXPECT_EQ(num_photons, collect_.counts[0][1]);
            // Reflectivity 0.5: binomial with n = 4000 has standard deviation
            // sqrt(n / 4) = 31.6; allow 4.5 sigma (142 photons)
            EXPECT_EQ(num_photons,
                      collect_.counts[1][0] + collect_.counts[1][1]);
            EXPECT_NEAR(static_cast<double>(num_photons / 2),
                        static_cast<double>(collect_.counts[1][0]),
                        142);
            // Reflectivity 1: all interact
            EXPECT_EQ(num_photons, collect_.counts[2][0]);
            EXPECT_EQ(0, collect_.counts[2][1]);
        }
    }

    CollectActions collect_;
    size_type surface_substeps_{1};
};

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//
// Only Fresnel
TEST_F(SurfacePhysicsIntegrationFresnelTest, fresnel)
{
    ReflectivityResults expected;
    expected.num_absorbed = 0;
    expected.num_transmitted = 0;
    expected.num_interacted = 10000;

    this->run(100, expected);
}

//---------------------------------------------------------------------------//
// Only user grid
TEST_F(SurfacePhysicsIntegrationGridTest, grid)
{
    ReflectivityResults expected;
    expected.num_absorbed = 1917;
    expected.num_transmitted = 1014;
    expected.num_interacted = 7069;

    this->run(100, expected);
}

//---------------------------------------------------------------------------//
// Test quantum efficiency on a surface
TEST_F(SurfacePhysicsIntegrationEfficiencyTest, efficiency)
{
    ReflectivityResults expected;
    expected.num_absorbed = 2942;
    expected.num_transmitted = 5104;
    expected.num_interacted = 1954;

    this->run(100, expected);
}

//---------------------------------------------------------------------------//
// Photons at incidence angles 20, 45 and 70 degrees fall in bins with
// reflectivity 0, 0.5 and 1. A wrong incidence angle (such as the angle from
// the surface instead of the normal, or a flipped normal) swaps the outer
// bins, and a wrong split changes the middle one.
TEST_F(SurfacePhysicsIntegrationDavisActionTest, davis_grid_actions)
{
    this->run_and_check();
}

//---------------------------------------------------------------------------//
// The same split with two surface iterations per step
TEST_F(SurfacePhysicsIntegrationDavisActionTest, two_substeps)
{
    surface_substeps_ = 2;
    this->run_and_check();
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
