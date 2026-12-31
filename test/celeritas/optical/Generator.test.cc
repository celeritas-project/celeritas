//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/Generator.test.cc
//---------------------------------------------------------------------------//
#include <set>
#include <utility>
#include <vector>

#include "corecel/Types.hh"
#include "corecel/random/distribution/PoissonDistribution.hh"
#include "geocel/UnitUtils.hh"
#include "celeritas/Quantities.hh"
#include "celeritas/Types.hh"
#include "celeritas/Units.hh"
#include "celeritas/inp/StandaloneInput.hh"
#include "celeritas/optical/CoreParams.hh"
#include "celeritas/optical/Runner.hh"
#include "celeritas/optical/gen/GeneratorData.hh"
#include "celeritas/phys/GeneratorRegistry.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{

// Reference results:
// - Double precision
// - XORWOW
// - track slots

//---------------------------------------------------------------------------//
// TEST FIXTURES
//---------------------------------------------------------------------------//

class GeneratorTestBase : public Test
{
  public:
    using VecDistribution = std::vector<optical::GeneratorDistributionData>;

  public:
    //! Get an identifying key for the geometry (basename, description, etc)
    virtual std::string gdml_basename() const = 0;

    void SetUp() override
    {
        // Set geometry filename
        osi_.problem.model.geometry
            = Test::test_data_path("geocel", this->gdml_basename() + ".gdml");

        // Set per-process state sizes
        osi_.problem.capacity = [] {
            inp::OpticalStateCapacity cap;
            cap.tracks = 4096;
            cap.primaries = 8 * *cap.tracks;
            cap.generators = 2 * *cap.tracks;
            return cap;
        }();

        // Run on a single stream
        osi_.problem.num_streams = 1;

        // Set optical physics processes
        osi_.geant_setup = [] {
            GeantOpticalPhysicsOptions opt;
            opt.cherenkov = std::nullopt;
            opt.scintillation = std::nullopt;
            opt.wavelength_shifting = std::nullopt;
            opt.wavelength_shifting2 = std::nullopt;
            opt.rayleigh_scattering = false;
            opt.mie_scattering = false;
            // absorption and boundary remain enabled (defaults)
            return opt;
        }();
    }

  protected:
    inp::OpticalStandaloneInput osi_;
};

class LArSphereGeneratorTest : public GeneratorTestBase
{
  public:
    std::string gdml_basename() const final { return "lar-sphere"; }

    //! Buffer host distribution data for Cherenkov and scintillation
    VecDistribution make_distributions(size_type count)
    {
        using GT = GeneratorType;

        std::vector<GT> types{GT::cherenkov, GT::scintillation};
        std::mt19937 rng;

        PoissonDistribution<real_type> sample_num_photons(100);

        optical::GeneratorDistributionData data;
        data.step_length = from_cm(0.2);
        data.charge = units::ElementaryCharge{-1};
        data.material = OptMatId(0);
        data.continuous_edep_fraction = 1;
        data.points[StepPoint::pre]
            = {units::LightSpeed(0.7), 0, from_cm(Real3{0, 0, 0})};
        data.points[StepPoint::post]
            = {units::LightSpeed(0.6), 1e-11, from_cm(Real3{0, 0, 0.2})};

        VecDistribution result(count, data);
        for (auto i : range(count))
        {
            result[i].type = types[i % types.size()];
            result[i].num_photons = sample_num_photons(rng);
            CELER_ASSERT(result[i]);
        }
        return result;
    }
};

class DuneGeneratorTest : public GeneratorTestBase
{
  public:
    std::string gdml_basename() const final { return "dune-cryostat"; }
};

class WlsGeneratorTest : public GeneratorTestBase
{
  public:
    std::string gdml_basename() const final { return "wls-slab"; }
};

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//

TEST_F(LArSphereGeneratorTest, primary)
{
    // Create primary generator input
    osi_.problem.generator = [] {
        inp::OpticalPrimaryGenerator gen;
        gen.primaries = 65536;
        gen.energy = inp::MonoenergeticDistribution{1e-5};
        gen.angle = inp::IsotropicDistribution{};
        gen.shape = inp::PointDistribution{{0, 0, 0}};
        return gen;
    }();

    // Set number of track slots
    osi_.problem.capacity.tracks = 16384;

    // Construct the runner and transport optical primaries
    optical::Runner run(std::move(osi_));
    run.insert();
    auto result = run();

    if (Test::is_reference_rng)
    {
        EXPECT_EQ(68884, result.counters.steps);
        EXPECT_EQ(6, result.counters.step_iters);
    }
    EXPECT_EQ(1, result.counters.flushes);
    ASSERT_EQ(1, result.counters.generators.size());

    auto const& gen = result.counters.generators.front();
    EXPECT_EQ(0, gen.buffer_size);
    EXPECT_EQ(gen.num_generated, gen.num_pending);
    EXPECT_EQ(65536, gen.num_generated);
}

TEST_F(LArSphereGeneratorTest, cut_multiple_flushes)
{
    size_type const num_photons = 1024;
    osi_.problem.generator = [] {
        inp::OpticalPrimaryGenerator gen;
        gen.primaries = num_photons;
        gen.energy = inp::MonoenergeticDistribution{1e-5};
        gen.angle = inp::IsotropicDistribution{};
        gen.shape = inp::PointDistribution{{0, 0, 0}};
        return gen;
    }();
    osi_.problem.capacity.tracks = num_photons;

    // Kill all photons that survive their first step
    osi_.problem.limits.steps = 1;

    // The cut counts must not accumulate across transport loops
    optical::Runner run(std::move(osi_));
    for (int i = 0; i < 2; ++i)
    {
        run.insert();
        auto result = run();
        EXPECT_EQ(1, result.counters.flushes);
        EXPECT_GT(result.counters.num_cut, 0);
        EXPECT_LE(result.counters.num_cut, num_photons);
        EXPECT_EQ(0, result.counters.num_errored);
    }
}

TEST_F(LArSphereGeneratorTest, direct)
{
    osi_.problem.generator = inp::OpticalDirectGenerator{};
    osi_.problem.capacity.tracks = 32;

    // Offset from the exact shell-hemisphere seam along the +x direction
    std::vector<optical::TrackInitializer> const inits(
        128,
        optical::TrackInitializer{units::MevEnergy{1e-5},
                                  Real3{0, from_cm(1e-6), 0},
                                  Real3{1, 0, 0},
                                  Real3{0, 1, 0},
                                  0,
                                  {},  // primary
                                  ImplVolumeId{0}});

    // Construct the runner and transport optical primaries
    optical::Runner run(std::move(osi_));
    run.insert(make_span(inits));
    auto result = run();

    if (Test::is_reference_rng
        && CELERITAS_CORE_GEO != CELERITAS_CORE_GEO_GEANT4)
    {
        EXPECT_EQ(135, result.counters.steps);
        EXPECT_EQ(6, result.counters.step_iters);
    }
    EXPECT_EQ(1, result.counters.flushes);
    ASSERT_EQ(1, result.counters.generators.size());

    auto const& gen = result.counters.generators.front();
    EXPECT_EQ(128, gen.buffer_size);
    EXPECT_EQ(gen.num_generated, gen.num_pending);
    EXPECT_EQ(128, gen.num_generated);
}

// Photons that start in a volume without an optical material (here, the
// vacuum world) must be flagged as errored rather than crashing
TEST_F(LArSphereGeneratorTest, direct_nonoptical_volume)
{
    osi_.problem.generator = inp::OpticalDirectGenerator{};
    osi_.problem.capacity.tracks = 32;

    auto make_init = [](Real3 const& pos_cm) {
        return optical::TrackInitializer{units::MevEnergy{1e-5},
                                         from_cm(pos_cm),
                                         Real3{1, 0, 0},
                                         Real3{0, 1, 0},
                                         0,
                                         {},  // primary
                                         ImplVolumeId{0}};
    };
    std::vector<optical::TrackInitializer> inits(8, make_init({0, 0, 0}));
    inits[3] = make_init({500, 0, 0});  // world: vacuum, no optical material

    optical::Runner run(std::move(osi_));
    run.insert(make_span(inits));
    auto result = run();

    EXPECT_EQ(1, result.counters.num_errored);
    ASSERT_EQ(1, result.counters.generators.size());
    EXPECT_EQ(8, result.counters.generators.front().num_generated);
}

TEST_F(LArSphereGeneratorTest, offload)
{
    // Generate Cherenkov and scintillation photons
    osi_.problem.generator = inp::OpticalOffloadGenerator{};
    osi_.geant_setup.cherenkov = CherenkovPhysicsOptions{};
    osi_.geant_setup.scintillation = ScintillationPhysicsOptions{};
    // Use the scintillation rise times from the geometry
    osi_.geant_setup.scintillation->finite_rise_time = true;

    // Set number of track slots and number of distributions
    osi_.problem.capacity.tracks = 4096;
    osi_.problem.capacity.generators = 512;

    // Enable action times
    osi_.problem.timers.action = true;

    // Create host distributions and copy to generator
    auto const host_data
        = this->make_distributions(*osi_.problem.capacity.generators);

    // Construct the runner and transport optical primaries
    optical::Runner run(std::move(osi_));
    run.insert(make_span(host_data));
    auto result = run();

    EXPECT_EQ(1, result.counters.flushes);
    ASSERT_EQ(1, result.counters.generators.size());

    auto const& gen = result.counters.generators.front();
    EXPECT_EQ(512, gen.buffer_size);
    EXPECT_EQ(gen.num_generated, gen.num_pending);

    if (Test::is_reference_rng)
    {
        EXPECT_EQ(51226, gen.num_generated);
        EXPECT_EQ(53439, result.counters.steps);
        EXPECT_EQ(14, result.counters.step_iters);
    }

    // Check accumulated action times
    std::set<std::string> labels;
    for (auto const& [label, time] : result.action_times)
    {
        labels.insert(label);
        EXPECT_GT(time, 0);
    }
    static std::string const expected_labels[] = {
        "absorption",
        "along-step",
        "boundary-init",
        "boundary-post",
        "discrete-select",
        "generate",
        "locate-vacancies",
        "pre-step",
        "surface-physics",
        "tracking-cut",
    };
    EXPECT_VEC_EQ(expected_labels, labels);

    // Run again with the same runner: times are reset by each call, and the
    // timers keep working across calls
    run.insert(make_span(host_data));
    result = run();
    labels.clear();
    for (auto const& [label, time] : result.action_times)
    {
        labels.insert(label);
        EXPECT_GT(time, 0);
    }
    EXPECT_VEC_EQ(expected_labels, labels);
}

// Scintillation with identical pre- and post-step times (delta distribution)
// is valid: all photons are emitted at the pre-step time
TEST_F(LArSphereGeneratorTest, offload_scint_delta_time)
{
    osi_.problem.generator = inp::OpticalOffloadGenerator{};
    osi_.geant_setup.scintillation = ScintillationPhysicsOptions{};
    osi_.problem.capacity.generators = 64;

    auto host_data
        = this->make_distributions(*osi_.problem.capacity.generators);
    for (auto& d : host_data)
    {
        d.type = GeneratorType::scintillation;
        d.points[StepPoint::pre].speed = units::LightSpeed{0};
        d.points[StepPoint::post].speed = units::LightSpeed{0};
        d.points[StepPoint::post].time = d.points[StepPoint::pre].time;
        EXPECT_TRUE(d);
    }

    optical::Runner run(std::move(osi_));
    run.insert(make_span(host_data));
    auto result = run();

    ASSERT_EQ(1, result.counters.generators.size());
    auto const& gen = result.counters.generators.front();
    EXPECT_GT(gen.num_generated, 0);
    EXPECT_EQ(gen.num_generated, gen.num_pending);
    EXPECT_EQ(0, result.counters.num_errored);
}

TEST_F(DuneGeneratorTest, offload)
{
    // Generate Cherenkov and scintillation photons
    osi_.problem.generator = inp::OpticalOffloadGenerator{};
    osi_.geant_setup.scintillation.emplace();

    // Enable action times
    osi_.problem.timers.action = true;

    // Create host distributions and copy to generator
    optical::GeneratorDistributionData gdd;
    gdd.type = GeneratorType::scintillation;
    gdd.num_photons = 4096;
    gdd.primary = PrimaryId{123};
    gdd.step_length = 2.0 * units::centimeter;
    gdd.charge = units::ElementaryCharge{-1};
    gdd.material = OptMatId{0};  // Should be LAr
    gdd.continuous_edep_fraction = 1.0;
    gdd.points[StepPoint::pre] = {units::LightSpeed(0.7),
                                  1e-9 * units::nanosecond,
                                  from_cm(Real3{-1, -98, 0})};
    gdd.points[StepPoint::post] = {units::LightSpeed(0.6),
                                   3e-9 * units::nanosecond,
                                   from_cm(Real3{1, -98, 0})};
    CELER_ASSERT(gdd);

    // Construct the runner and transport the single distribution
    optical::Runner run(std::move(osi_));
    run.insert({&gdd, 1});
    auto result = run();

    EXPECT_EQ(1, result.counters.flushes);
    ASSERT_EQ(1, result.counters.generators.size());
}

TEST_F(WlsGeneratorTest, primary)
{
    osi_.geant_setup.wavelength_shifting.emplace();
    osi_.geant_setup.wavelength_shifting2.emplace();
    osi_.geant_setup.rayleigh_scattering = true;

    // Create primary generator input
    osi_.problem.generator = [] {
        inp::OpticalPrimaryGenerator gen;
        gen.primaries = 65536;
        gen.energy = inp::MonoenergeticDistribution{9.5e-6};
        gen.angle = inp::IsotropicDistribution{};
        gen.shape = inp::PointDistribution{{0, 0, 0}};
        return gen;
    }();

    // Set number of track slots
    osi_.problem.capacity.tracks = 16384;
    osi_.problem.capacity.generators = 2 * *osi_.problem.capacity.tracks;

    // Enable action times
    osi_.problem.timers.action = true;

    // Construct the runner and transport optical primaries
    optical::Runner run(std::move(osi_));
    run.insert();
    auto result = run();

    if (Test::is_reference_rng)
    {
        EXPECT_EQ(221260, result.counters.steps);
        EXPECT_EQ(22, result.counters.step_iters);
    }
    EXPECT_EQ(1, result.counters.flushes);
    ASSERT_EQ(2, result.counters.generators.size());

    {
        GeneratorId gen_id(0);
        auto const& gen = result.counters.generators[gen_id.get()];
        EXPECT_EQ("wls-generate", run.params()->gen_reg()->at(gen_id)->label());
        EXPECT_EQ(gen.num_generated, gen.num_pending);
        if (Test::is_reference_rng)
        {
            EXPECT_EQ(101082, gen.buffer_size);
            EXPECT_EQ(155587, gen.num_generated);
        }
    }
    {
        GeneratorId gen_id(1);
        auto const& gen = result.counters.generators[gen_id.get()];
        EXPECT_EQ("primary-generate",
                  run.params()->gen_reg()->at(gen_id)->label());
        EXPECT_EQ(0, gen.buffer_size);
        EXPECT_EQ(gen.num_generated, gen.num_pending);
        EXPECT_EQ(65536, gen.num_generated);
    }

    // Check accumulated action times
    std::set<std::string> labels;
    for (auto const& [label, time] : result.action_times)
    {
        labels.insert(label);
        EXPECT_GT(time, 0);
    }
    static std::string const expected_labels[] = {
        "absorption",
        "along-step",
        "boundary-init",
        "boundary-post",
        "discrete-select",
        "locate-vacancies",
        "pre-step",
        "primary-generate",
        "rayleigh",
        "surface-physics",
        "tracking-cut",
        "wls",
        "wls-generate",
        "wls2",
    };
    EXPECT_VEC_EQ(expected_labels, labels);
}

TEST_F(WlsGeneratorTest, abort_early)
{
    size_type const num_photons = 1024;
    size_type const num_track_slots = 64;

    osi_.problem.capacity.tracks = num_track_slots;
    osi_.problem.capacity.generators = 2 * num_track_slots;

    // Abort the loop before all the photons can be generated
    osi_.problem.limits.step_iters = 8;

    osi_.geant_setup.wavelength_shifting.emplace();
    osi_.geant_setup.wavelength_shifting2.emplace();
    osi_.geant_setup.rayleigh_scattering = true;

    osi_.problem.generator = [] {
        inp::OpticalPrimaryGenerator gen;
        gen.primaries = num_photons;
        gen.energy = inp::MonoenergeticDistribution{9.5e-6};
        gen.angle = inp::IsotropicDistribution{};
        gen.shape = inp::PointDistribution{{0, 0, 0}};
        return gen;
    }();

    // Construct the runner and transport optical primaries
    optical::Runner run(std::move(osi_));
    run.insert();
    auto result = run();

    // Photons were queued by both generators but not all were generated. Cut
    // photons include those not generated and any that were in flight
    if (Test::is_reference_rng)
    {
        EXPECT_EQ(868, result.counters.num_cut);
    }
    EXPECT_EQ(1, result.counters.flushes);
    EXPECT_EQ(8, result.counters.step_iters);
    EXPECT_EQ(0, result.counters.num_errored);
    ASSERT_EQ(2, result.counters.generators.size());

    {
        GeneratorId gen_id(0);
        auto const& gen = result.counters.generators[gen_id.get()];
        EXPECT_EQ("wls-generate", run.params()->gen_reg()->at(gen_id)->label());
        if (Test::is_reference_rng)
        {
            EXPECT_EQ(241, gen.buffer_size);
            EXPECT_EQ(355, gen.num_pending);
            EXPECT_EQ(318, gen.num_generated);
        }
    }
    {
        GeneratorId gen_id(1);
        auto const& gen = result.counters.generators[gen_id.get()];
        EXPECT_EQ("primary-generate",
                  run.params()->gen_reg()->at(gen_id)->label());
        EXPECT_EQ(0, gen.buffer_size);
        EXPECT_EQ(num_photons, gen.num_pending);
        if (Test::is_reference_rng)
        {
            EXPECT_EQ(193, gen.num_generated);
        }
    }

    // Insert more primaries and transport again. Work left over when the
    // previous loop aborted should be cleared and not generated in this run
    run.insert();
    result = run();

    if (Test::is_reference_rng)
    {
        EXPECT_EQ(866, result.counters.num_cut);
    }
    EXPECT_EQ(1, result.counters.flushes);
    EXPECT_EQ(8, result.counters.step_iters);
    EXPECT_EQ(0, result.counters.num_errored);
    ASSERT_EQ(2, result.counters.generators.size());

    auto const& primary = result.counters.generators[1];
    EXPECT_EQ(0, primary.buffer_size);
    EXPECT_EQ(num_photons, primary.num_pending);
    if (Test::is_reference_rng)
    {
        EXPECT_EQ(198, primary.num_generated);

        auto const& wls = result.counters.generators[0];
        EXPECT_EQ(240, wls.buffer_size);
        EXPECT_EQ(354, wls.num_pending);
        EXPECT_EQ(314, wls.num_generated);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
