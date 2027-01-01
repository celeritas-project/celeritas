//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/SurfacePhysicsInteractionIntegration.test.cc
//---------------------------------------------------------------------------//

#include <cmath>
#include <vector>

#include "corecel/cont/Range.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/Turn.hh"
#include "geocel/UnitUtils.hh"
#include "celeritas/inp/Tracking.hh"
#include "celeritas/optical/SimParams.hh"
#include "celeritas/optical/TrackInitializer.hh"
#include "celeritas/optical/surface/SurfacePhysicsUtils.hh"

#include "SurfacePhysicsIntegrationTestBase.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace optical
{
namespace test
{
using ::celeritas::test::from_cm;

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
 * Save the polarization and direction of each reflected track.
 */
struct CollectReflected
{
    std::vector<Real3> direction;
    std::vector<Real3> polarization;

    void operator()(CoreTrackView const& track)
    {
        if (track.sim().status() == TrackStatus::alive
            && track.geometry().volume_instance_id() == VolumeInstanceId{1})
        {
            direction.push_back(track.geometry().dir());
            polarization.push_back(track.particle().polarization());
        }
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
 * Reflect photons with mixed TE and TM polarization in a single mode.
 *
 * The interaction plane is \em x-y and the surface normal is along \em y.
 */
class SurfacePhysicsIntegrationPolarizationTest
    : public SurfacePhysicsIntegrationTestBase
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

        // Fresnel reflection with a single reflection mode

        input.interaction.dielectric.emplace(
            phys_surface,
            inp::DielectricInteraction{inp::ReflectionForm::from_mode(mode_),
                                       is_metal_});
    }

    //! Run photons at the given angle and save the reflected ones
    CollectReflected run(RealTurn angle)
    {
        sincos(angle, &sin_theta_, &cos_theta_);

        CollectReflected result;
        this->create_collector(result);
        this->initialize_run();

        std::vector<TrackInitializer> inits(
            100,
            TrackInitializer{units::MevEnergy{3e-6},
                             from_cm(Real3{0, 49, 0}),
                             this->inc_direction(),
                             this->inc_polarization(),
                             0,  // time
                             {},  // primary
                             ImplVolumeId{0}});
        generate_->insert(*state_, make_span(inits));
        (*transport_)(*state_);

        EXPECT_FALSE(result.direction.empty());
        return result;
    }

    Real3 inc_direction() const { return {sin_theta_, cos_theta_, 0}; }

    Real3 inc_polarization() const
    {
        return {tm_ * cos_theta_, -tm_ * sin_theta_, te_};
    }

    //! Mirror image of the incident polarization
    Real3 mirrored_polarization() const
    {
        return {-tm_ * cos_theta_, -tm_ * sin_theta_, -te_};
    }

    //! Polarization from the Fresnel amplitudes for a partial reflection
    Real3 fresnel_polarization() const
    {
        // Refractive index is interpolated between 1.3333 and 2
        real_type const n = 1 / real_type(1.66665);
        real_type const cos_phi = std::sqrt(1 - ipow<2>(sin_theta_ / n));
        real_type const r_te = (cos_theta_ - n * cos_phi)
                               / (cos_theta_ + n * cos_phi);
        real_type const r_tm = (n * cos_theta_ - cos_phi)
                               / (n * cos_theta_ + cos_phi);
        return make_unit_vector(Real3{
            -r_tm * tm_ * cos_theta_, -r_tm * tm_ * sin_theta_, r_te * te_});
    }

    //! Check specular reflection with the given polarization axis
    void check_specular(CollectReflected const& actual, Real3 const& expected)
    {
        Real3 const expected_dir{sin_theta_, -cos_theta_, 0};
        for (auto i : range(actual.direction.size()))
        {
            EXPECT_VEC_SOFT_EQ(expected_dir, actual.direction[i]);
            // The overall sign is not physical
            EXPECT_SOFT_EQ(
                1, std::fabs(dot_product(expected, actual.polarization[i])));
        }
    }

  protected:
    ReflectionMode mode_{ReflectionMode::specular_spike};
    bool is_metal_{false};
    // Incident polarization components
    real_type te_{0.6};
    real_type tm_{0.8};
    real_type sin_theta_{0};
    real_type cos_theta_{1};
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
// Polarization after reflection: 30 degrees is close to the Brewster angle
TEST_F(SurfacePhysicsIntegrationPolarizationTest, specular_spike)
{
    auto result = this->run(30 * degree);
    this->check_specular(result, this->fresnel_polarization());
}

TEST_F(SurfacePhysicsIntegrationPolarizationTest, specular_lobe)
{
    mode_ = ReflectionMode::specular_lobe;
    auto result = this->run(30 * degree);
    this->check_specular(result, this->fresnel_polarization());
}

TEST_F(SurfacePhysicsIntegrationPolarizationTest, backscatter)
{
    mode_ = ReflectionMode::backscatter;
    auto result = this->run(30 * degree);
    for (auto i : range(result.direction.size()))
    {
        EXPECT_VEC_SOFT_EQ(-this->inc_direction(), result.direction[i]);
        EXPECT_VEC_SOFT_EQ(-this->inc_polarization(), result.polarization[i]);
    }
}

TEST_F(SurfacePhysicsIntegrationPolarizationTest, diffuse_lobe)
{
    mode_ = ReflectionMode::diffuse_lobe;
    auto result = this->run(30 * degree);
    for (auto i : range(result.direction.size()))
    {
        // Mirrored about the effective facet
        auto normal
            = make_unit_vector(result.direction[i] - this->inc_direction());
        auto expected
            = -geometric_reflected_from(this->inc_polarization(), normal);
        EXPECT_VEC_SOFT_EQ(expected, result.polarization[i]);
        EXPECT_SOFT_EQ(
            0, dot_product(result.direction[i], result.polarization[i]));
    }
}

TEST_F(SurfacePhysicsIntegrationPolarizationTest, total_internal)
{
    auto result = this->run(60 * degree);
    EXPECT_EQ(100, result.direction.size());
    this->check_specular(result, this->mirrored_polarization());
}

TEST_F(SurfacePhysicsIntegrationPolarizationTest, metal)
{
    is_metal_ = true;
    auto result = this->run(30 * degree);
    this->check_specular(result, this->mirrored_polarization());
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
