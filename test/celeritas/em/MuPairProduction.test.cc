//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/em/MuPairProduction.test.cc
//---------------------------------------------------------------------------//
#include "corecel/cont/Range.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/random/Histogram.hh"
#include "celeritas/FourSteelSlabsTestBase.hh"
#include "celeritas/Quantities.hh"
#include "celeritas/em/distribution/MuPPEnergyDistribution.hh"
#include "celeritas/em/interactor/MuPairProductionInteractor.hh"
#include "celeritas/em/model/MuPairProductionModel.hh"
#include "celeritas/io/ImportData.hh"
#include "celeritas/io/ImportProcess.hh"
#include "celeritas/mat/MaterialTrackView.hh"
#include "celeritas/phys/CutoffView.hh"
#include "celeritas/phys/InteractionIO.hh"
#include "celeritas/phys/InteractorHostTestBase.hh"

#include "celeritas_test.hh"
#include "testdetail/TestMacrosImpl.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
// TEST HARNESS
//---------------------------------------------------------------------------//

//! Sampled energy distribution for each incident energy
struct DistributionResult
{
    std::vector<std::vector<double>> loge_pdf;
    std::vector<double> min_energy;
    std::vector<double> max_energy;
    std::vector<double> avg_energy;
    std::vector<double> avg_energy_fraction;

    static constexpr char class_str[] = "DistributionResult";

    friend std::ostream& operator<<(std::ostream& os,
                                    DistributionResult const& ref)
    {
        return os << '{' << CELER_REPR_ATTR(ref, loge_pdf) << ", "
                  << CELER_REPR_ATTR(ref, min_energy) << ", "
                  << CELER_REPR_ATTR(ref, max_energy) << ", "
                  << CELER_REPR_ATTR(ref, avg_energy) << ", "
                  << CELER_REPR_ATTR(ref, avg_energy_fraction) << '}';
    }

    friend bool is_ref_eq(AssertionHelper& helper,
                          DistributionResult const& expected,
                          DistributionResult const& actual)
    {
        RefComparer<DistributionResult> compare{helper, expected, actual};
        CELER_INVOKE_TYPE_ATTR(
            compare.is_soft_eq, DistributionResult, loge_pdf);
        CELER_INVOKE_TYPE_ATTR(
            compare.is_soft_eq, DistributionResult, min_energy);
        CELER_INVOKE_TYPE_ATTR(
            compare.is_soft_eq, DistributionResult, max_energy);
        CELER_INVOKE_TYPE_ATTR(
            compare.is_soft_eq, DistributionResult, avg_energy);
        CELER_INVOKE_TYPE_ATTR(
            compare.is_soft_eq, DistributionResult, avg_energy_fraction);
        return static_cast<bool>(compare);
    }
};

//! Interaction samples from a single incident energy
struct BasicResult
{
    std::vector<double> pair_energy;
    std::vector<double> costheta;

    static constexpr char class_str[] = "BasicResult";

    friend std::ostream& operator<<(std::ostream& os, BasicResult const& ref)
    {
        return os << '{' << CELER_REPR_ATTR(ref, pair_energy) << ", "
                  << CELER_REPR_ATTR(ref, costheta) << '}';
    }

    friend bool is_ref_eq(AssertionHelper& helper,
                          BasicResult const& expected,
                          BasicResult const& actual)
    {
        RefComparer<BasicResult> compare{helper, expected, actual};
        CELER_INVOKE_TYPE_ATTR(compare.is_soft_eq, BasicResult, pair_energy);
        CELER_INVOKE_TYPE_ATTR(compare.is_soft_eq, BasicResult, costheta);
        return static_cast<bool>(compare);
    }
};

//! Averages over many samples for each incident energy
struct StressResult
{
    std::vector<double> avg_engine_samples;
    std::vector<double> avg_electron_energy;
    std::vector<double> avg_positron_energy;
    std::vector<double> avg_costheta;

    static constexpr char class_str[] = "StressResult";

    friend std::ostream& operator<<(std::ostream& os, StressResult const& ref)
    {
        return os << '{' << CELER_REPR_ATTR(ref, avg_engine_samples) << ", "
                  << CELER_REPR_ATTR(ref, avg_electron_energy) << ", "
                  << CELER_REPR_ATTR(ref, avg_positron_energy) << ", "
                  << CELER_REPR_ATTR(ref, avg_costheta) << '}';
    }

    friend bool is_ref_eq(AssertionHelper& helper,
                          StressResult const& expected,
                          StressResult const& actual)
    {
        RefComparer<StressResult> compare{helper, expected, actual};
        CELER_INVOKE_TYPE_ATTR(
            compare.is_soft_eq, StressResult, avg_engine_samples);
        CELER_INVOKE_TYPE_ATTR(
            compare.is_soft_eq, StressResult, avg_electron_energy);
        CELER_INVOKE_TYPE_ATTR(
            compare.is_soft_eq, StressResult, avg_positron_energy);
        CELER_INVOKE_TYPE_ATTR(compare.is_soft_eq, StressResult, avg_costheta);
        return static_cast<bool>(compare);
    }
};

class MuPairProductionTest : public InteractorHostBase,
                             public FourSteelSlabsTestBase
{
  protected:
    //! \note These tests use a heavily trimmed MuPPET so will not
    //! produce high-quality physical results.
    void fixup_data(ImportData& imported) const override
    {
        // Keep only the mu pair production process
        auto& processes = imported.processes;
        processes.erase(
            std::remove_if(processes.begin(),
                           processes.end(),
                           [](ImportProcess const& ip) {
                               return ip.process_class
                                      != ImportProcessClass::mu_pair_prod;
                           }),
            processes.end());
    }

    void SetUp() override
    {
        using namespace units;

        // Set up shared material data
        MaterialParams::Input mat_inp;
        mat_inp.elements = {{AtomicNumber{29}, AmuMass{63.546}, {}, "Cu"}};
        mat_inp.materials = {
            {native_value_from(MolCcDensity{0.141}),
             293.0,
             MatterState::solid,
             {{ElementId{0}, 1.0}},
             "Cu"},
        };
        this->set_material_params(mat_inp);

        // Set 1 keV cutoff
        CutoffParams::Input cut_inp;
        cut_inp.materials = this->material_params();
        cut_inp.particles = this->particle_params();
        cut_inp.cutoffs = {{pdg::positron(), {{MevEnergy{0.001}, 0.1234}}}};
        this->set_cutoff_params(cut_inp);

        // Construct model
        auto imported = std::make_shared<ImportedProcesses>(
            this->imported_data().processes);
        model_ = std::make_shared<MuPairProductionModel>(
            ActionId{0},
            *this->particle_params(),
            imported,
            this->imported_data().mu_production);

        // Set default particle to 10 GeV muon
        this->set_inc_particle(pdg::mu_minus(), MevEnergy{1e4});
        this->set_inc_direction({0, 0, 1});
        this->set_material("Cu");
    }

    void sanity_check(Interaction const& interaction) const
    {
        // Check change to parent track
        EXPECT_GT(this->particle_track().energy().value(),
                  interaction.energy.value());
        EXPECT_LT(0, interaction.energy.value());
        EXPECT_SOFT_EQ(1.0, norm(interaction.direction));
        EXPECT_EQ(Action::scattered, interaction.action);

        // Check secondaries
        ASSERT_EQ(2, interaction.secondaries.size());
        auto const& electron = interaction.secondaries[0];
        EXPECT_TRUE(electron);
        EXPECT_GT(this->particle_track().energy(), electron.energy);
        EXPECT_LT(zero_quantity(), electron.energy);
        EXPECT_SOFT_EQ(1.0, norm(electron.direction));
        EXPECT_EQ(model_->host_ref().ids.electron, electron.particle_id);

        auto const& positron = interaction.secondaries[1];
        EXPECT_TRUE(positron);
        EXPECT_GT(this->particle_track().energy(), positron.energy);
        EXPECT_LT(zero_quantity(), positron.energy);
        EXPECT_SOFT_EQ(1.0, norm(positron.direction));
        EXPECT_EQ(model_->host_ref().ids.positron, positron.particle_id);

        // Check conservation between primary and secondaries
        // this->check_conservation(interaction);
        this->check_energy_conservation(interaction);
    }

  protected:
    std::shared_ptr<MuPairProductionModel> model_;
};

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//

TEST_F(MuPairProductionTest, distribution)
{
    int num_samples = 10000;
    int num_bins = 8;

    real_type two_me
        = 2 * value_as<units::MevMass>(model_->host_ref().electron_mass);

    // Get view to the current element
    auto element = this->material_track().material_record().element_record(
        ElementComponentId{0});

    // Get the production cuts
    auto cutoff = this->cutoff_params()->get(PhysMatId{0});

    RandomEngine& rng = InteractorHostBase::rng();

    std::vector<std::vector<double>> loge_pdf;
    std::vector<real_type> min_energy;
    std::vector<real_type> max_energy;
    std::vector<real_type> avg_energy;
    std::vector<real_type> avg_energy_fraction;
    for (real_type energy : {1e3, 1e4, 1e5, 1e6, 1e7})
    {
        this->set_inc_particle(pdg::mu_minus(), MevEnergy(energy));

        MuPPEnergyDistribution sample(
            model_->host_ref(), this->particle_track(), cutoff, element);
        real_type min = value_as<MevEnergy>(sample.min_pair_energy()) - two_me;
        real_type max = value_as<MevEnergy>(sample.max_pair_energy()) - two_me;

        real_type sum_energy = 0;
        real_type energy_fraction = 0;
        Histogram histogram(num_bins, {std::log(min), std::log(max)});
        for ([[maybe_unused]] int i : range(num_samples))
        {
            // TODO: test energy partition
            auto e = sample(rng);
            auto e_pair = value_as<MevEnergy>(e.electron + e.positron);
            histogram(std::log(e_pair));
            sum_energy += e_pair;
            energy_fraction += value_as<MevEnergy>(e.electron) / e_pair;
        }
        EXPECT_FALSE(histogram.underflow() || histogram.overflow());
        loge_pdf.push_back(histogram.calc_density());
        min_energy.push_back(min);
        max_energy.push_back(max);
        avg_energy.push_back(sum_energy / num_samples);
        avg_energy_fraction.push_back(energy_fraction / num_samples);
    }

    DistributionResult result;
    result.loge_pdf = std::move(loge_pdf);
    result.min_energy = std::move(min_energy);
    result.max_energy = std::move(max_energy);
    result.avg_energy = std::move(avg_energy);
    result.avg_energy_fraction = std::move(avg_energy_fraction);
    // PRINT_EXPECTED(result);
    DistributionResult ref = {
        // loge_pdf
        {
            {0.10786766266003,
             0.30082956544347,
             0.44310223741958,
             0.26066998161544,
             0.087420557479299,
             0.021793920492038,
             0.0023263173558917,
             0.00036731326671974},
            {0.073811574479744,
             0.20632300464042,
             0.29751742328758,
             0.20763326927616,
             0.072501309844009,
             0.013626752211645,
             0.0020090724414605,
             8.7350975715673e-05},
            {0.047283324173419,
             0.14268561300638,
             0.21684870615026,
             0.18077689183239,
             0.087602977629103,
             0.018453727401997,
             0.0025069214583845,
             0.00020891012153204},
            {0.037989033627462,
             0.11582305367029,
             0.16790572878092,
             0.15369609024851,
             0.079863968404604,
             0.022097437881012,
             0.0024939365587494,
             0.00011599704924416},
            {0.03136123175823,
             0.097264549208963,
             0.14194560681696,
             0.12643894388738,
             0.074253059028202,
             0.022613883438977,
             0.0029820505633816,
             0.00014910252816908},
        },
        // min_energy
        {
            1.0219978922,
            1.0219978922,
            1.0219978922,
            1.0219978922,
            1.0219978922,
        },
        // max_energy
        {
            703.23539643546,
            9703.2353964355,
            99703.235396435,
            999703.23539644,
            9999703.2353964,
        },
        // avg_energy
        {
            12.1492139688667,
            45.6617623156985,
            243.365940644209,
            1280.19790624621,
            7358.94713650865,
        },
        // avg_energy_fraction
        {
            0.504294973177648,
            0.501150411353128,
            0.497668453686176,
            0.505388119196418,
            0.501036957859935,
        },
    };
    EXPECT_REF_EQ(ref, result);
}

TEST_F(MuPairProductionTest, basic)
{
    // Reserve 8 secondaries, two for each sample
    int const num_samples = 4;
    this->resize_secondaries(2 * num_samples);

    // Get view to the current element
    auto element = this->material_track().material_record().element_record(
        ElementComponentId{0});

    // Get the production cuts
    auto cutoff = this->cutoff_params()->get(PhysMatId{0});

    // Create the interactor
    MuPairProductionInteractor interact(model_->host_ref(),
                                        this->particle_track(),
                                        cutoff,
                                        element,
                                        this->direction(),
                                        this->secondary_allocator());
    RandomEngine& rng = InteractorHostBase::rng();

    std::vector<real_type> pair_energy;
    std::vector<real_type> costheta;

    // Produce four samples from the original incident energy
    for (int i : range(num_samples))
    {
        Interaction result = interact(rng);
        SCOPED_TRACE(result);
        this->sanity_check(result);

        EXPECT_EQ(result.secondaries.data(),
                  this->secondary_allocator().get().data()
                      + result.secondaries.size() * i);

        pair_energy.push_back(value_as<MevEnergy>(
            result.secondaries[0].energy + result.secondaries[1].energy));
        costheta.push_back(dot_product(result.secondaries[0].direction,
                                       result.secondaries[1].direction));
    }

    EXPECT_EQ(2 * num_samples, this->secondary_allocator().get().size());

    // Note: these are "gold" values based on the host RNG.
    BasicResult result;
    result.pair_energy = std::move(pair_energy);
    result.costheta = std::move(costheta);
    // PRINT_EXPECTED(result);
    BasicResult ref = {
        // pair_energy
        {
            5.13109441041665,
            21.9038364961021,
            39.9948809612634,
            1.10828752844935,
        },
        // costheta
        {
            0.99992128683238,
            0.97331314773255,
            0.9996196536095,
            0.99925389709579,
        },
    };
    EXPECT_REF_EQ(ref, result);

    // Next sample should fail because we're out of secondary buffer space
    {
        Interaction result = interact(rng);
        EXPECT_EQ(0, result.secondaries.size());
        EXPECT_EQ(Action::failed, result.action);
    }
}

TEST_F(MuPairProductionTest, stress_test)
{
    unsigned int const num_samples = 10000;
    std::vector<double> avg_engine_samples;
    std::vector<double> avg_electron_energy;
    std::vector<double> avg_positron_energy;
    std::vector<double> avg_costheta;

    // Get view to the current element
    auto element = this->material_track().material_record().element_record(
        ElementComponentId{0});

    // Get the production cuts
    auto cutoff = this->cutoff_params()->get(PhysMatId{0});

    for (real_type inc_e : {1e3, 1e4, 1e5, 1e6, 1e7})
    {
        SCOPED_TRACE("Incident energy: " + std::to_string(inc_e));
        this->set_inc_particle(pdg::mu_minus(), MevEnergy{inc_e});

        RandomEngine& rng = InteractorHostBase::rng();
        RandomEngine::size_type num_particles_sampled = 0;
        double electron_energy = 0;
        double positron_energy = 0;
        double costheta = 0;

        // Loop over several incident directions
        for (
            Real3 const& inc_dir :
            {Real3{0, 0, 1}, Real3{1, 0, 0}, Real3{1e-9, 0, 1}, Real3{1, 1, 1}})
        {
            SCOPED_TRACE("Incident direction: " + to_string(inc_dir));
            this->set_inc_direction(inc_dir);
            this->resize_secondaries(2 * num_samples);

            // Create the interactor
            MuPairProductionInteractor interact(model_->host_ref(),
                                                this->particle_track(),
                                                cutoff,
                                                element,
                                                this->direction(),
                                                this->secondary_allocator());

            // Loop over many particles
            for (unsigned int i = 0; i < num_samples; ++i)
            {
                Interaction result = interact(rng);
                this->sanity_check(result);

                electron_energy
                    += value_as<MevEnergy>(result.secondaries[0].energy);
                positron_energy
                    += value_as<MevEnergy>(result.secondaries[1].energy);
                costheta += dot_product(result.secondaries[0].direction,
                                        result.secondaries[1].direction);
            }
            EXPECT_EQ(2 * num_samples,
                      this->secondary_allocator().get().size());
            num_particles_sampled += num_samples;
        }
        avg_engine_samples.push_back(
            real_type(rng.count()) / num_particles_sampled);
        avg_electron_energy.push_back(electron_energy / num_particles_sampled);
        avg_positron_energy.push_back(positron_energy / num_particles_sampled);
        avg_costheta.push_back(costheta / num_particles_sampled);
    }

    StressResult result;
    result.avg_engine_samples = std::move(avg_engine_samples);
    result.avg_electron_energy = std::move(avg_electron_energy);
    result.avg_positron_energy = std::move(avg_positron_energy);
    result.avg_costheta = std::move(avg_costheta);
    // PRINT_EXPECTED(result);
    StressResult ref = {
        // avg_engine_samples
        {10, 10, 10, 10, 10},
        // avg_electron_energy
        {
            6.26750230851616,
            22.2899679781881,
            108.810115297759,
            655.786423016087,
            3518.85819799955,
        },
        // avg_positron_energy
        {
            6.17787100250191,
            23.0427160420096,
            112.085854744839,
            641.714524489872,
            3494.10609051366,
        },
        // avg_costheta
        {
            0.941782800868858,
            0.998801651617201,
            0.99998776687485,
            0.99999983141391,
            0.99999999832285,
        },
    };
    EXPECT_REF_EQ(ref, result);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
