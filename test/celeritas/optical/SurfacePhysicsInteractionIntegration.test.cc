//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/SurfacePhysicsInteractionIntegration.test.cc
//---------------------------------------------------------------------------//
#include <cmath>
#include <utility>
#include <vector>

#include "corecel/cont/Range.hh"
#include "corecel/math/Turn.hh"
#include "celeritas/Constants.hh"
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
constexpr Turn degree{1_r / 360};
//---------------------------------------------------------------------------//
/*!
 * Counters for photon status after a run at a single angle.
 */
struct CollectResults
{
    size_type num_absorbed{0};
    size_type num_failed{0};
    size_type num_reflected{0};
    size_type num_refracted{0};

    //! Clear counters
    void reset()
    {
        num_absorbed = 0;
        num_failed = 0;
        num_reflected = 0;
        num_refracted = 0;
    }

    //! Score track
    void operator()(CoreTrackView const& track)
    {
        if (track.sim().status() == TrackStatus::alive)
        {
            auto vol = track.geometry().volume_instance_id();
            if (vol == VolumeInstanceId{1})
            {
                num_reflected++;
                return;
            }
            else if (vol == VolumeInstanceId{2})
            {
                num_refracted++;
                return;
            }
        }
        else if (track.sim().status() == TrackStatus::killed)
        {
            num_absorbed++;
            return;
        }

        num_failed++;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Record the step count of each track when it finishes a surface crossing.
 */
struct CollectNumSteps
{
    std::vector<size_type> num_steps;

    void operator()(CoreTrackView const& track)
    {
        num_steps.push_back(track.sim().num_steps());
    }
};

//---------------------------------------------------------------------------//
/*!
 * Counter results for a series of runs at different angles.
 */
struct SurfaceTestResults
{
    std::vector<size_type> num_absorbed;
    std::vector<size_type> num_reflected;
    std::vector<size_type> num_refracted;
};

//---------------------------------------------------------------------------//
// TEST CHASSIS
//---------------------------------------------------------------------------//

class SurfacePhysicsInteractionIntegrationTest
    : public SurfacePhysicsIntegrationTestBase
{
  public:
    SurfaceTestResults run(std::vector<RealTurn> const& angles)
    {
        this->create_collector<CollectResults>(collect_);

        this->initialize_run();

        // Run over angles
        SurfaceTestResults results;
        for (auto angle : angles)
        {
            collect_.reset();

            this->run_step(angle);

            EXPECT_EQ(0, collect_.num_failed);
            results.num_absorbed.push_back(collect_.num_absorbed);
            results.num_reflected.push_back(collect_.num_reflected);
            results.num_refracted.push_back(collect_.num_refracted);
        }

        return results;
    }

    void reference_run(std::vector<RealTurn> const& angles,
                       SurfaceTestResults const& expected)
    {
        auto result = this->run(angles);
        if (reference_configuration)
        {
            EXPECT_EQ(expected.num_reflected, result.num_reflected);
            EXPECT_EQ(expected.num_refracted, result.num_refracted);
            EXPECT_EQ(expected.num_absorbed, result.num_absorbed);
        }
    }

  protected:
    CollectResults collect_;
};

//---------------------------------------------------------------------------//
class SurfacePhysicsIntegrationBackscatterTest
    : public SurfacePhysicsInteractionIntegrationTest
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

        // Only back-scattering

        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::backscatter);
    }
};

//---------------------------------------------------------------------------//
class SurfacePhysicsIntegrationAbsorbTest
    : public SurfacePhysicsInteractionIntegrationTest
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

        // Only absorption

        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::absorb);
    }
};

//---------------------------------------------------------------------------//
class SurfacePhysicsIntegrationTransmitTest
    : public SurfacePhysicsInteractionIntegrationTest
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

        // Only transmission

        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::transmit);
    }
};

//---------------------------------------------------------------------------//
class SurfacePhysicsIntegrationFresnelTest
    : public SurfacePhysicsInteractionIntegrationTest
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

        // Fresnel refraction / reflection

        input.interaction.dielectric.emplace(
            phys_surface,
            inp::DielectricInteraction::from_dielectric(
                inp::ReflectionForm::from_spike()));
    }
};

//---------------------------------------------------------------------------//
class SurfacePhysicsIntegrationOnlyReflectionPolishedTest
    : public SurfacePhysicsInteractionIntegrationTest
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

        // Only polished (specular spike) reflection

        input.interaction.only_reflection.emplace(
            phys_surface, ReflectionMode::specular_spike);
    }
};

//---------------------------------------------------------------------------//
class SurfacePhysicsIntegrationOnlyReflectionGroundTest
    : public SurfacePhysicsInteractionIntegrationTest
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

        // Only ground (diffuse lobe) reflection

        input.interaction.only_reflection.emplace(
            phys_surface, ReflectionMode::diffuse_lobe);
    }
};

//---------------------------------------------------------------------------//
class SurfacePhysicsIntegrationBackPaintedTest
    : public SurfacePhysicsInteractionIntegrationTest
{
  public:
    void setup_surface_models(inp::OpticalSurfacePhysics& input) const final
    {
        PhysSurfaceId phys_surface{0};

        // center-top surface

        input.materials.push_back({OptMatId{1}});

        // Material-Gap surface
        input.roughness.gaussian.emplace(phys_surface,
                                         inp::GaussianRoughness{0.3});
        input.reflectivity.fresnel.emplace(phys_surface,
                                           inp::FresnelReflection{});
        input.interaction.dielectric.emplace(
            phys_surface,
            inp::DielectricInteraction::from_dielectric(
                inp::ReflectionForm::from_lobe()));

        // Gap-Painted surface
        phys_surface++;
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});
        input.reflectivity.fresnel.emplace(phys_surface,
                                           inp::FresnelReflection{});
        input.interaction.only_reflection.emplace(
            phys_surface, ReflectionMode::specular_spike);
    }
};

//---------------------------------------------------------------------------//
/*!
 * Build a look-up-table surface with constant reflectivity and single
 * directions.
 *
 * Reflected photons have a polar angle of 0.3 rad (staying in the incident
 * volume) and transmitted photons 2.5 rad (entering the next volume).
 */
class SurfacePhysicsIntegrationLookupTableTest
    : public SurfacePhysicsInteractionIntegrationTest
{
  public:
    void setup_surface_models(inp::OpticalSurfacePhysics& input) const final
    {
        PhysSurfaceId phys_surface{0};

        input.materials.push_back({});
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});

        inp::DavisGridReflection davis;
        davis.reflectivity.assign(90, reflectivity_);
        input.reflectivity.davis_grid.emplace(phys_surface, davis);

        inp::LookupTableInteraction lut;
        lut.table = LookupTableId{0};
        input.interaction.lookup_table.emplace(phys_surface, lut);

        inp::SurfaceLookupTable table;
        table.label = "test_table";
        table.incident_polar_grid.min = Turn_t<double>{0};
        table.incident_polar_grid.max = Turn_t<double>{0.25};
        table.incident_polar_grid.num = 91;
        table.reflection.assign(
            90,
            {{Turn_t<float>{0.f},
              native_value_to<Turn_t<float>>(float{0.3f})}});
        if (with_transmission_)
        {
            table.transmission.assign(
                90,
                {{Turn_t<float>{0.f},
                  native_value_to<Turn_t<float>>(float{2.5f})}});
        }
        input.interaction.lookup_tables.push_back(std::move(table));
    }

  protected:
    double reflectivity_{0};
    bool with_transmission_{true};
};

//---------------------------------------------------------------------------//
/*!
 * Build an LBNL-style look-up-table surface: grid reflectivity (constant in
 * the incidence angle), and a table of weighted reflected directions with bins
 * centered on whole degrees, so the grid extends half a degree beyond both
 * ends.
 */
class SurfacePhysicsIntegrationWeightedTableTest
    : public SurfacePhysicsInteractionIntegrationTest
{
  public:
    void setup_surface_models(inp::OpticalSurfacePhysics& input) const final
    {
        PhysSurfaceId phys_surface{0};

        input.materials.push_back({});
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});

        inp::GridReflection refl;
        refl.reflectivity = inp::Grid::from_constant(reflectivity_);
        refl.transmittance = inp::Grid::from_constant(transmittance_);
        input.reflectivity.grid.emplace(phys_surface, std::move(refl));

        inp::LookupTableInteraction lut;
        lut.table = LookupTableId{0};
        input.interaction.lookup_table.emplace(phys_surface, lut);

        inp::SurfaceLookupTable table;
        table.label = "weighted_table";
        table.incident_polar_grid.min = Turn_t<double>{-0.5 / 360};
        table.incident_polar_grid.max = Turn_t<double>{90.5 / 360};
        table.incident_polar_grid.num = 92;
        // Two directions with different weights in every bin
        table.reflection.assign(
            91,
            {{Turn_t<float>{0.f}, native_value_to<Turn_t<float>>(0.3f), 1.f},
             {Turn_t<float>{0.5f}, native_value_to<Turn_t<float>>(0.6f), 3.f}});
        input.interaction.lookup_tables.push_back(std::move(table));
    }

  protected:
    double reflectivity_{1};
    double transmittance_{0};
};

//---------------------------------------------------------------------------//
/*!
 * Transmit through a gap layer, backscatter, and transmit back.
 *
 * Crossing the surface takes three surface physics iterations. With one
 * iteration per step (the default) this takes three steps, the last two of
 * which happen only on the surface (the track does not move). More surface
 * substeps per step let the track cross in fewer step iterations.
 */
class SurfacePhysicsIntegrationLayeredStepsTest
    : public SurfacePhysicsIntegrationTestBase
{
  public:
    SPConstOpticalSim build_optical_sim() override
    {
        inp::OpticalTrackingLimits limits;
        limits.surface_substeps = surface_substeps_;
        return std::make_shared<SimParams>(limits);
    }

    //! Run photons normal to the surface and return their step counts
    std::vector<size_type> run_num_steps()
    {
        CollectNumSteps result;
        this->create_collector(result);
        this->initialize_run();
        this->run_step(RealTurn{0});
        return result.num_steps;
    }

    void setup_surface_models(inp::OpticalSurfacePhysics& input) const final
    {
        PhysSurfaceId phys_surface{0};

        // center-top surface
        input.materials.push_back({OptMatId{1}});

        // Material-Gap surface: transmit
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});
        input.reflectivity.fresnel.emplace(phys_surface,
                                           inp::FresnelReflection{});
        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::transmit);

        // Gap-Back surface: back-scatter
        phys_surface++;
        input.roughness.polished.emplace(phys_surface, inp::NoRoughness{});
        input.reflectivity.fresnel.emplace(phys_surface,
                                           inp::FresnelReflection{});
        input.interaction.trivial.emplace(phys_surface,
                                          TrivialInteractionMode::backscatter);
    }

  protected:
    size_type surface_substeps_{1};
};

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//
// Only back-scattering
TEST_F(SurfacePhysicsIntegrationBackscatterTest, backscatter)
{
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_reflected = {100, 100, 100};
    expected.num_refracted = {0, 0, 0};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
// Only absorption
TEST_F(SurfacePhysicsIntegrationAbsorbTest, absorb)
{
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_refracted = {0, 0, 0};
    expected.num_reflected = {0, 0, 0};
    expected.num_absorbed = {100, 100, 100};

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
// Only transmission
TEST_F(SurfacePhysicsIntegrationTransmitTest, transmit)
{
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_refracted = {100, 100, 100};
    expected.num_reflected = {0, 0, 0};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
// Look-up tables with the Davis grid reflectivity
TEST_F(SurfacePhysicsIntegrationLookupTableTest, reflect)
{
    reflectivity_ = 1;

    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_reflected = {100, 100, 100};
    expected.num_refracted = {0, 0, 0};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

TEST_F(SurfacePhysicsIntegrationLookupTableTest, transmit)
{
    reflectivity_ = 0;

    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_reflected = {0, 0, 0};
    expected.num_refracted = {100, 100, 100};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

// The reflectivity step splits photons into reflected and transmitted: with
// R = 0.5 the counts are binomial with 100 trials, mean 50, standard deviation
// 5; the tolerance is four standard deviations
TEST_F(SurfacePhysicsIntegrationLookupTableTest, split)
{
    reflectivity_ = 0.5;

    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    auto result = this->run(angles);
    ASSERT_EQ(3, result.num_refracted.size());
    if (!reference_configuration)
    {
        // Counts are meaningful only with relocation on the boundary, as in
        // reference_run
        return;
    }
    for (auto i : range(angles.size()))
    {
        EXPECT_EQ(0, result.num_absorbed[i]);
        EXPECT_EQ(100, result.num_reflected[i] + result.num_refracted[i]);
        EXPECT_NEAR(50, static_cast<double>(result.num_reflected[i]), 20) << i;
    }
}

TEST_F(SurfacePhysicsIntegrationLookupTableTest, absorb)
{
    reflectivity_ = 0;
    with_transmission_ = false;

    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_reflected = {0, 0, 0};
    expected.num_refracted = {0, 0, 0};
    expected.num_absorbed = {100, 100, 100};

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
// Weighted look-up table with the grid reflectivity: every photon is reflected
// into a direction of the table, or absorbed if the reflectivity is zero (the
// transmittance is zero, as is the efficiency), or transmitted unchanged
TEST_F(SurfacePhysicsIntegrationWeightedTableTest, reflect)
{
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_reflected = {100, 100, 100};
    expected.num_refracted = {0, 0, 0};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

// A photon transmitted by the grid reflectivity crosses the surface unchanged,
// without using the table
TEST_F(SurfacePhysicsIntegrationWeightedTableTest, transmit)
{
    reflectivity_ = 0;
    transmittance_ = 1;
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_reflected = {0, 0, 0};
    expected.num_refracted = {100, 100, 100};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

TEST_F(SurfacePhysicsIntegrationWeightedTableTest, absorb)
{
    reflectivity_ = 0;
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_reflected = {0, 0, 0};
    expected.num_refracted = {0, 0, 0};
    expected.num_absorbed = {100, 100, 100};

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
// Fresnel reflection / refraction
TEST_F(SurfacePhysicsIntegrationFresnelTest, fresnel)
{
    std::vector<RealTurn> angles{
        RealTurn{0},
        10 * degree,
        20 * degree,
        30 * degree,
        40 * degree,
        41 * degree,
        42 * degree,
        43 * degree,
        44 * degree,
        45 * degree,
        46 * degree,
        47 * degree,
        48 * degree,
        49 * degree,
        50 * degree,
        60 * degree,
        70 * degree,
        80 * degree,
    };

    SurfaceTestResults expected;
    expected.num_absorbed = {
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
    };
    expected.num_reflected = {
        8,
        8,
        8,
        19,
        100,
        100,
        100,
        100,
        100,
        100,
        100,
        100,
        100,
        100,
        100,
        100,
        100,
        100,
    };
    expected.num_refracted = {
        92,
        92,
        92,
        81,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    };

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
// Only polished reflection
TEST_F(SurfacePhysicsIntegrationOnlyReflectionPolishedTest, polished)
{
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_refracted = {0, 0, 0};
    expected.num_reflected = {100, 100, 100};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
// Only ground reflection
TEST_F(SurfacePhysicsIntegrationOnlyReflectionGroundTest, ground)
{
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_refracted = {0, 0, 0};
    expected.num_reflected = {100, 100, 100};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
TEST_F(SurfacePhysicsIntegrationBackPaintedTest, backpainted)
{
    std::vector<RealTurn> angles{RealTurn{0}, 30 * degree, 60 * degree};

    SurfaceTestResults expected;
    expected.num_refracted = {0, 0, 0};
    expected.num_reflected = {100, 100, 100};
    expected.num_absorbed = {0, 0, 0};

    this->reference_run(angles, expected);
}

//---------------------------------------------------------------------------//
// Step iterations during a surface crossing count toward the track's steps
TEST_F(SurfacePhysicsIntegrationLayeredStepsTest, num_steps)
{
    EXPECT_EQ(std::vector<size_type>(100, 3), this->run_num_steps());
}

//---------------------------------------------------------------------------//
// Two surface iterations per step: backscatter happens in the first step
TEST_F(SurfacePhysicsIntegrationLayeredStepsTest, two_substeps)
{
    surface_substeps_ = 2;
    EXPECT_EQ(std::vector<size_type>(100, 2), this->run_num_steps());
}

//---------------------------------------------------------------------------//
// Enough surface iterations to cross the layered surface in a single step
TEST_F(SurfacePhysicsIntegrationLayeredStepsTest, three_substeps)
{
    surface_substeps_ = 3;
    EXPECT_EQ(std::vector<size_type>(100, 1), this->run_num_steps());
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
