//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/em/UrbanMsc.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/em/msc/UrbanMsc.hh"

#include <cmath>

#include "corecel/cont/Range.hh"
#include "corecel/grid/Interpolator.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/random/DiagnosticRngEngine.hh"
#include "corecel/random/Histogram.hh"
#include "corecel/random/HistogramSampler.hh"
#include "geocel/UnitUtils.hh"
#include "celeritas/em/msc/detail/MscStepFromGeo.hh"
#include "celeritas/em/msc/detail/MscStepToGeo.hh"
#include "celeritas/em/msc/detail/UrbanMscMinimalStepLimit.hh"
#include "celeritas/em/msc/detail/UrbanMscSafetyStepLimit.hh"
#include "celeritas/em/msc/detail/UrbanMscScatter.hh"
#include "celeritas/em/params/UrbanMscParams.hh"
#include "celeritas/geo/CoreGeoParams.hh"
#include "celeritas/geo/CoreGeoTrackView.hh"
#include "celeritas/mat/MaterialParams.hh"
#include "celeritas/phys/PDGNumber.hh"
#include "celeritas/phys/ParticleParams.hh"
#include "celeritas/phys/PhysicsParams.hh"
#include "celeritas/phys/PhysicsTrackView.hh"

#include "AssertionHelper.hh"
#include "MscTestBase.hh"
#include "TestMacros.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
TEST(Distributions, UrbanLargeAngleDistribution)
{
    constexpr size_type num_samples{10000};
    std::vector<std::vector<real_type>> angle_dist;

    DiagnosticRngEngine<std::mt19937> rng;

    constexpr auto samples_per_real
        = (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT ? 1 : 2);

    // Separately sample tau = 1e-14 due to platform-dependent numerical issues
    {
        accumulate_n(
            [](real_type mu) {
                EXPECT_LT(0.9999_r, mu);
                EXPECT_LE(mu, 1_r);
            },
            UrbanLargeAngleDistribution{1e-14_r},
            rng,
            num_samples);
        EXPECT_EQ(2 * samples_per_real * num_samples, rng.exchange_count());
    }

    // Sample larger tau, binning into cos theta
    std::vector<SampledHistogram> actual;
    HistogramSampler calc_histogram(8, {-1, 1}, num_samples);

    for (real_type tau : {1e-8, 1e-4, 1e-2, 0.1, 0.5, 1.0, 2.0, 10.0})
    {
        UrbanLargeAngleDistribution sample_mu{tau};
        actual.push_back(calc_histogram(sample_mu));
    }

    if (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_DOUBLE)
    {
        SampledHistogram const expected[] = {
            {{0, 0, 0, 0, 0, 0, 0, 4}, 4},
            {{0, 0, 0, 0, 0, 0, 0, 4}, 4},
            {{0.0004, 0.0012, 0.0012, 0.0012, 0.0004, 0.0004, 0.0008, 3.9944},
             4},
            {{0.016, 0.012, 0.0144, 0.0104, 0.014, 0.0124, 0.1292, 3.7916}, 4},
            {{0.0624, 0.0632, 0.0832, 0.1204, 0.2452, 0.502, 1.0064, 1.9172},
             4},
            {{0.1492, 0.184, 0.2536, 0.3392, 0.4668, 0.6328, 0.8564, 1.118}, 4},
            {{0.328, 0.3668, 0.416, 0.4708, 0.4996, 0.5796, 0.6384, 0.7008}, 4},
            {{0.4708, 0.494, 0.4884, 0.5148, 0.5168, 0.5172, 0.5012, 0.4968},
             4}};
        EXPECT_REF_EQ(expected, actual);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test

namespace detail
{
namespace test
{
//---------------------------------------------------------------------------//
using celeritas::test::from_cm;
using celeritas::test::Histogram;
using celeritas::test::to_cm;
using units::MevEnergy;

//---------------------------------------------------------------------------//
TEST(Details, UrbanPositronCorrector)
{
    UrbanPositronCorrector calc_h{1.0};  // Hydrogen
    UrbanPositronCorrector calc_w{74.0};  // Tungsten

    std::vector<real_type> actual_h;
    std::vector<real_type> actual_w;
    for (real_type y :
         {1e-3, 1e-2, 0.4, 0.5, 0.6, 1.0, 1.5, 2., 10., 1e2, 1e3, 1e6})
    {
        actual_h.push_back(calc_h(y));
        actual_w.push_back(calc_w(y));
    }

    // clang-format off
    static const real_type expected_h[] = {1.378751990475, 1.3787519983432,
        1.3813527280086, 1.3825378340463, 1.3834564182635, 1.3856807011387,
        1.3865656925136, 1.3865681880571, 1.3876210627429, 1.3882415266217,
        1.3882507402225, 1.3882508352478};
    static const real_type expected_w[] = {0.21482671339734,
        0.4833017838367, 0.70738388881252, 0.70471228941815, 0.7026415135041,
        0.69762728474033, 0.69563878645763, 0.69577660924627, 0.75392431413533,
        0.78819102317998, 0.78869986791365, 0.78870511592834};
    // clang-format on
    EXPECT_VEC_SOFT_EQ(expected_h, actual_h);
    EXPECT_VEC_SOFT_EQ(expected_w, actual_w);
}

//---------------------------------------------------------------------------//
// TEST HARNESS
//---------------------------------------------------------------------------//

class UrbanMscTest : public ::celeritas::test::MscTestBase
{
  protected:
    using Action = MscInteraction::Action;

    void SetUp() override
    {
        // Load MSC data
        msc_params_ = UrbanMscParams::from_import(
            *this->particle(), *this->material(), this->imported_data());
        ASSERT_TRUE(msc_params_);
    }

  protected:
    std::shared_ptr<UrbanMscParams const> msc_params_;
};

struct StreamableParticle
{
    ParticleTrackView const& par;
    ParticleParams const& params;
};

std::ostream& operator<<(std::ostream& os, StreamableParticle const& pp)
{
    os << pp.params.id_to_label(pp.par.particle_id()) << " at "
       << value_as<units::MevEnergy>(pp.par.energy()) << " MeV";
    return os;
}

template<class T>
struct LabeledValue
{
    char const* label;
    T value;
};

// CTAD
template<typename T>
LabeledValue(char const*, T) -> LabeledValue<T>;

template<class T>
std::ostream& operator<<(std::ostream& os, LabeledValue<T> const& lv)
{
    os << lv.label << "=" << lv.value;
    return os;
}

struct StepLimitResult
{
    static constexpr char class_str[] = "StepLimitResult";

    std::vector<real_type> mean_step;
    std::vector<real_type> range_init;
    std::vector<real_type> range_factor;
    std::vector<real_type> limit_min;

    friend std::ostream& operator<<(std::ostream& os,
                                    StepLimitResult const& result)
    {
        return os << '{' << CELER_REPR_ATTR(result, mean_step) << ", "
                  << CELER_REPR_ATTR(result, range_init) << ", "
                  << CELER_REPR_ATTR(result, range_factor) << ", "
                  << CELER_REPR_ATTR(result, limit_min) << '}';
    }

    friend bool is_ref_eq(::celeritas::test::AssertionHelper& helper,
                          StepLimitResult const& expected,
                          StepLimitResult const& actual,
                          real_type tol)
    {
        ::celeritas::test::RefComparer<StepLimitResult> compare{
            helper, expected, actual};
        CELER_INVOKE_TYPE_ATTR_TOL(
            compare.is_soft_eq, StepLimitResult, mean_step, tol);
        CELER_INVOKE_TYPE_ATTR_TOL(
            compare.is_soft_eq, StepLimitResult, range_init, tol);
        CELER_INVOKE_TYPE_ATTR_TOL(
            compare.is_soft_eq, StepLimitResult, range_factor, tol);
        CELER_INVOKE_TYPE_ATTR_TOL(
            compare.is_soft_eq, StepLimitResult, limit_min, tol);
        return static_cast<bool>(compare);
    }
    friend bool is_ref_eq(::celeritas::test::AssertionHelper& helper,
                          StepLimitResult const& expected,
                          StepLimitResult const& actual)
    {
        return is_ref_eq(helper, expected, actual, UrbanMscTest::fine_eps);
    }
};

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//

TEST_F(UrbanMscTest, coeff_data)
{
    auto const& params = msc_params_->host_ref();

    EXPECT_SOFT_EQ(1e-4, value_as<MevEnergy>(params.params.low_energy_limit));
    EXPECT_SOFT_EQ(1e2, value_as<MevEnergy>(params.params.high_energy_limit));
    {
        // Check steel material data
        auto mid = this->material()->find_material("G4_STAINLESS-STEEL");
        ASSERT_TRUE(mid);
        UrbanMscMaterialData const& md = params.material_data[mid];
        EXPECT_SOFT_EQ(md.stepmin_coeff[0], 1e3 * 4.4449610414595817);
        EXPECT_SOFT_EQ(md.stepmin_coeff[1], 1e3 * 1.5922149179564158);
        EXPECT_SOFT_EQ(md.theta_coeff[0], 0.97326969977637379);
        EXPECT_SOFT_EQ(md.theta_coeff[1], 0.044188139325421663);
        EXPECT_SOFT_EQ(md.tail_coeff[0], 1.6889578380303167);
        EXPECT_SOFT_EQ(md.tail_coeff[1], 2.745018223507488);
        EXPECT_SOFT_EQ(md.tail_coeff[2], -2.2531516772497562);
        EXPECT_SOFT_EQ(md.tail_corr, 0.052696806851297018);
    }

    // Check data for electron in stainless steel
    auto par = this->make_par_view(pdg::electron(), MevEnergy{10});
    auto phys = this->make_phys_view(
        par, "G4_STAINLESS-STEEL", this->physics()->host_ref());
    UrbanMscHelper helper(params, par, phys);
    EXPECT_SOFT_EQ(helper.pmdata().d_over_r, 0.64474963087322135);
}

TEST_F(UrbanMscTest, helper)
{
    auto par = this->make_par_view(pdg::electron(), MevEnergy{10.01});
    auto phys = this->make_phys_view(
        par, "G4_STAINLESS-STEEL", this->physics()->host_ref());
    UrbanMscHelper helper(msc_params_->host_ref(), par, phys);

    EXPECT_SOFT_EQ(0.90681583665075, to_cm(phys.dedx_range()));
    EXPECT_SOFT_EQ(1.0897294764069,
                   to_cm(helper.calc_msc_mfp(MevEnergy{10.01})));
    EXPECT_SOFT_EQ(0.90820246943484,
                   to_cm(helper.calc_msc_mfp(MevEnergy{9.01})));
    EXPECT_SOFT_EQ(
        11.039691763373,
        value_as<MevEnergy>(helper.calc_inverse_range(from_cm(1.0))));
    EXPECT_SOFT_EQ(4.5491466393259,
                   value_as<MevEnergy>(helper.calc_end_energy(from_cm(0.5))));
}

TEST_F(UrbanMscTest, step_conversion)
{
    using LogInterp = Interpolator<Interp::linear, Interp::log, real_type>;
    constexpr int pstep_points = 8;
    constexpr int gstep_points = 8;

    UrbanMscParameters const& params = msc_params_->host_ref().params;

    auto test_one = [&](char const* mat, PDGNumber ptype, MevEnergy energy) {
        auto par = this->make_par_view(ptype, energy);
        auto phys = this->make_phys_view(par, mat, this->physics()->host_ref());
        SCOPED_TRACE((StreamableParticle{par, *this->particle()}));
        UrbanMscHelper helper(msc_params_->host_ref(), par, phys);

        real_type range = phys.dedx_range();
        real_type lambda = helper.calc_msc_mfp(energy);
        MscStepToGeo calc_geom_path(
            msc_params_->host_ref(), helper, energy, lambda, range);

        LogInterp calc_pstep({0, 0.9_r * params.min_step},
                             {static_cast<real_type>(pstep_points), range});
        for (auto ppt : celeritas::range(pstep_points + 1))
        {
            // Calculate given a physics step between "tiny" and the
            // maximum range
            real_type pstep = calc_pstep(ppt);
            if (ppt == pstep_points)
                pstep = range;

            SCOPED_TRACE((LabeledValue{"pstep", pstep}));
            // Get the equivalent "geometrical" step
            MscStepToGeo::result_type gp;
            ASSERT_NO_THROW(gp = calc_geom_path(pstep));
            EXPECT_LE(gp.step, pstep);
            EXPECT_GT(gp.step, 0);

            MscStep msc_step;
            msc_step.true_path = pstep;
            msc_step.geom_path = gp.step;
            msc_step.alpha = gp.alpha;
            MscStepFromGeo geo_to_true(
                msc_params_->host_ref().params, msc_step, range, lambda);
            LogInterp calc_gstep(
                {0, 0.9_r * params.min_step},
                {static_cast<real_type>(gstep_points), gp.step});
            for (auto gpt : celeritas::range(gstep_points + 1))
            {
                // Calculate between a nearby hypothetical geometric
                // boundary and "no boundary" (i.e. pstep limited)
                real_type gstep = celeritas::min(calc_gstep(gpt), pstep);
                SCOPED_TRACE((LabeledValue{"gstep", gstep}));
                real_type true_step;
                ASSERT_NO_THROW(true_step = geo_to_true(gstep));
                EXPECT_LE(true_step, pstep);
                EXPECT_GE(true_step, gstep)
                    << LabeledValue{"true_step", true_step};
            }

            // Test exact true -> geo -> true conversion
            {
                real_type true_step{-1};
                ASSERT_NO_THROW(true_step = geo_to_true(gp.step));
                /*
                 * TODO: large relative error -0.00081720192362734587 when
                 * pstep is near or equal to range:
                 *
                 z -> g: Low energy or range-limited step:
                    slope = 1.6653345369377e-15
                 g -> z: Exact inverse:
                   x = 1 = 1 - 1.1102230246252e-16,
                   w = 5.16719, alpha = 359.80425185237
                   => 0.99918279807637 / alpha
                 true_step=0.0027770177615531158
                 pstep=0.0027792890018717618
                 e- at 0.102364 MeV
                 */
                real_type tol = 1 - gp.alpha * pstep < 1e-8 ? 1e-3 : 1e-10;
                if (CELERITAS_REAL_TYPE != CELERITAS_REAL_TYPE_FLOAT)
                {
                    EXPECT_SOFT_NEAR(pstep, true_step, tol)
                        << "Geo step = " << repr(gp.step)
                        << ", alpha = " << repr(gp.alpha);
                }
            }
        }
    };

    for (char const* mat : {"G4_STAINLESS-STEEL", "G4_Galactic"})
    {
        SCOPED_TRACE(mat);
        for (auto ptype : {pdg::electron(), pdg::positron()})
        {
            for (real_type energy : {
                     99.999,
                     51.0231,
                     10.0564,
                     5.05808,
                     1.01162,
                     0.501328,
                     0.102364,
                     0.0465336,
                     0.00708839,
                     1e-5,
                 })
            {
                test_one(mat, ptype, MevEnergy{energy});
            }
        }
    }
}

TEST_F(UrbanMscTest, step_limit)
{
    using Algorithm = MscStepLimitAlgorithm;

    auto sample = [&](Algorithm alg, bool on_boundary) {
        RandomEngine& rng = this->rng();
        StepLimitResult result;

        real_type const num_samples = 100;
        real_type const safety = 0;

        auto const& msc_params = msc_params_->host_ref();
        auto phys_params = this->physics()->host_ref();
        if (alg == Algorithm::minimal)
        {
            phys_params.scalars.light.step_limit_algorithm = Algorithm::minimal;
            phys_params.scalars.light.range_factor = 0.2;
        }
        else if (alg == Algorithm::safety_plus)
        {
            phys_params.scalars.light.step_limit_algorithm
                = Algorithm::safety_plus;
        }

        for (real_type energy : {0.01, 0.1, 1.0, 10.0, 100.0})
        {
            auto par = this->make_par_view(pdg::electron(), MevEnergy{energy});
            auto phys
                = this->make_phys_view(par, "G4_STAINLESS-STEEL", phys_params);
            EXPECT_FALSE(phys.msc_range());
            UrbanMscHelper helper(msc_params, par, phys);

            real_type mean_step = 0;
            for (int i = 0; i < num_samples; ++i)
            {
                real_type step = phys.dedx_range();
                EXPECT_FALSE(step < msc_params.params.min_step);
                if (alg == Algorithm::minimal)
                {
                    // Minimal step limit algorithm
                    UrbanMscMinimalStepLimit calc_limit(
                        msc_params, helper, &phys, on_boundary, step);
                    mean_step += calc_limit(rng);
                }
                else
                {
                    // Safety/safety plus step limit algorithm
                    UrbanMscSafetyStepLimit calc_limit(msc_params,
                                                       helper,
                                                       par,
                                                       &phys,
                                                       phys.material_id(),
                                                       on_boundary,
                                                       safety,
                                                       step);
                    mean_step += calc_limit(rng);
                }
            }
            result.mean_step.push_back(to_cm(mean_step / num_samples));

            auto const& msc_range = phys.msc_range();
            result.range_init.push_back(to_cm(msc_range.range_init));
            result.range_factor.push_back(msc_range.range_factor);
            result.limit_min.push_back(to_cm(msc_range.limit_min));
        }
        return result;
    };

    {
        // "Minimal" algorithm, first step and not on boundary
        // step = phys_step
        auto result = sample(Algorithm::minimal, false);
        real_type tol = (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT
                             ? 2e-6f
                             : 1e-11);
        StepLimitResult ref{{5.44435804604223e-05,
                             0.00266345700372686,
                             0.0770689427261431,
                             0.905910865214988,
                             8.8845420282735},
                            {infr, infr, infr, infr, infr},
                            {0.2, 0.2, 0.2, 0.2, 0.2},
                            {1e-08, 1e-08, 1e-08, 1e-08, 1e-08}};
        EXPECT_REF_NEAR(ref, result, tol);
    }
    {
        // "Minimal" algorithm, first step and on boundary
        auto result = sample(Algorithm::minimal, true);
        StepLimitResult ref{{1.09480002335259e-05,
                             0.000529160398666024,
                             0.0153533269343214,
                             0.219869451862697,
                             8.8845420282735},
                            {1.08887160920845e-05,
                             0.000532691400745371,
                             0.0154137885452287,
                             0.217627856365615,
                             15.5535508756649},
                            {0.2, 0.2, 0.2, 0.2, 0.2},
                            {1e-08, 1e-08, 1e-08, 1e-08, 1e-08}};
        if (Test::is_reference_rng)
        {
            EXPECT_REF_EQ(ref, result);
        }
    }
    {
        // "Use safety" algorithm
        auto result = sample(Algorithm::safety, true);
        StepLimitResult ref{
            {2.1774413846934e-06,
             0.000105536670798936,
             0.00308508028799881,
             0.152095677538243,
             8.8845420282735},
            {5.44435804604224e-05,
             0.00266345700372686,
             0.0770689427261433,
             1.08813928182807,
             77.7677543783246},
            {0.04, 0.04, 0.04, 0.138813928182807, 7.80677543783246},
            {1.96884107827611e-06,
             1.05225125955292e-05,
             3.14324281186771e-05,
             4.05835344045381e-05,
             3.60943222979714e-05}};
        if (Test::is_reference_rng)
        {
            EXPECT_REF_EQ(ref, result);
        }
    }
    {
        // "Use safety plus" algorithm
        auto result = sample(Algorithm::safety_plus, true);
        StepLimitResult ref{
            {2.17624276746883e-06,
             0.000107840957690564,
             0.00305776199186075,
             0.0940757532226486,
             3.11088963673495},
            {5.44435804604224e-05,
             0.00266345700372686,
             0.0770689427261433,
             0.905910865214987,
             8.88454202827351},
            {0.04, 0.04, 0.04, 0.103240914036997, 5.01073628021277},
            {1.96884107827611e-06,
             1.05225125955292e-05,
             3.14324281186771e-05,
             4.05835344045381e-05,
             3.60943222979714e-05}};
        if (Test::is_reference_rng)
        {
            EXPECT_REF_EQ(ref, result);
        }
    }
}

// NOTE: these have to live outside the function due to bugs in MSVC's
// lambda handling
constexpr int num_samples = 10000;
constexpr real_type step_is_range = -1;

TEST_F(UrbanMscTest, long_step)
{
    int const num_samples = 10000;
    RandomEngine& rng = this->rng();
    auto const& msc_params = msc_params_->host_ref();

    for (real_type energy : {0.01, 0.1})
    {
        auto par = this->make_par_view(pdg::electron(), MevEnergy{energy});
        SCOPED_TRACE((StreamableParticle{par, *this->particle()}));
        auto phys = this->make_phys_view(
            par, "G4_STAINLESS-STEEL", this->physics()->host_ref());
        auto geo = this->make_geo_view(from_cm(1));
        MaterialView mat = this->material()->get(phys.material_id());
        UrbanMscHelper helper(msc_params, par, phys);

        // Step over most of the range (but not range-limited) for a
        // low-energy electron: many transport MFPs
        real_type const true_path = real_type(0.95) * phys.dedx_range();
        {
            real_type const lambda = helper.msc_mfp();
            real_type const lambda_end
                = helper.calc_msc_mfp(helper.calc_end_energy(true_path));
            real_type const tau = true_path * std::log(lambda / lambda_end)
                                  / (lambda - lambda_end);
            ASSERT_GT(tau, msc_params.params.tau_big);
        }
        MscStepToGeo calc_geom_path(msc_params,
                                    helper,
                                    par.energy(),
                                    helper.msc_mfp(),
                                    phys.dedx_range());
        auto gp = calc_geom_path(true_path);
        MscStep step;
        step.true_path = true_path;
        step.geom_path = gp.step;
        step.alpha = gp.alpha;
        step.is_displaced = false;

        UrbanMscScatter scatter(
            msc_params, helper, par, phys, mat, geo.dir(), 0, step);

        // Exiting direction should be isotropic
        real_type avg_costheta = 0;
        for ([[maybe_unused]] int i : range(num_samples))
        {
            MscInteraction interaction = scatter(rng);
            EXPECT_EQ(Action::scattered, interaction.action);
            avg_costheta += dot_product(geo.dir(), interaction.direction);
        }
        avg_costheta /= num_samples;
        EXPECT_NEAR(0, avg_costheta, 0.03);
    }
}

TEST_F(UrbanMscTest, msc_scattering)
{
    // Test energies (MeV)
    static real_type const energy[] = {
        51.0231,
        10.0564,
        10.0,
        5.05808,
        1.01162,
        1.01,
        1.01,
        0.501328,
        0.102364,
        0.0465336,
        0.00708839,
    };
    constexpr auto num_energy = std::size(energy);

    // Instead of hardcoding range, ensure step and range values
    // are bit-for-bit identical when range limits the step using a sentinel.
    std::vector<real_type> step = {
        0.00279169,
        0.412343,
        step_is_range,
        0.0376414,
        step_is_range,
        1e-4,
        1e-7,
    };
    step.resize(num_energy, step_is_range);
    ASSERT_EQ(num_energy, step.size());

    auto const get_pstep = [&step](int i, PhysicsTrackView const& phys) {
        CELER_EXPECT(static_cast<size_type>(i) < step.size());
        if (step[i] == step_is_range)
        {
            return phys.dedx_range();
        }
        real_type const pstep = from_cm(step[i]);
        CELER_VALIDATE(pstep <= phys.dedx_range(),
                       << "unit test input pstep=" << pstep
                       << " exceeds physics range " << phys.dedx_range());
        return pstep;
    };

    RandomEngine& rng = this->rng();

    // Input and helper data
    std::vector<real_type> lambda_cm;  // [cm]
    std::vector<real_type> pstep_mfp;
    std::vector<real_type> range_mfp;

    // Step limit
    std::vector<real_type> msc_range_mfp;
    std::vector<real_type> tstep_frac;  // fraction of physics step
    std::vector<real_type> gstep_frac;  // fraction of true path
    std::vector<real_type> alpha_over_mfp;

    // Binned scattering results
    std::vector<std::vector<real_type>> angle;
    std::vector<real_type> displace_frac;  // fraction of safety
    std::vector<std::vector<real_type>> action;

    // Average RNG per scatter
    std::vector<real_type> avg_engine_samples;

    auto const& msc_params = msc_params_->host_ref();

    auto run_particle = [&](PDGNumber ptype, int i, real_type safety_mfp) {
        // Set up state; geometry is arbitrary, direction is +z
        auto par = this->make_par_view(ptype, MevEnergy{energy[i]});
        auto phys = this->make_phys_view(
            par, "G4_STAINLESS-STEEL", this->physics()->host_ref());
        auto geo = this->make_geo_view(from_cm(i * 2 - 1e-4_r));
        MaterialView mat = this->material()->get(phys.material_id());
        real_type this_pstep = get_pstep(i, phys);

        // MSC parameters
        UrbanMscHelper helper(msc_params, par, phys);
        real_type const mfp = helper.msc_mfp();
        lambda_cm.push_back(to_cm(mfp));
        pstep_mfp.push_back(this_pstep / mfp);
        range_mfp.push_back(phys.dedx_range() / mfp);

        // Calculate physical step limit due to MSC
        real_type const safety = safety_mfp * mfp;
        real_type true_path;
        bool displaced;
        std::tie(true_path, displaced) = [&]() -> std::pair<real_type, bool> {
            EXPECT_FALSE(phys.msc_range());
            if (this_pstep < msc_params.params.min_step
                || safety >= helper.max_step())
            {
                // Small step or far from boundary
                msc_range_mfp.push_back(-1);
                return {this_pstep, false};
            }

            UrbanMscSafetyStepLimit calc_limit(msc_params,
                                               helper,
                                               par,
                                               &phys,
                                               mat.material_id(),
                                               geo.is_on_boundary(),
                                               safety,
                                               this_pstep);

            // MSC range should be updated during construction of the limit
            // calculator
            msc_range_mfp.push_back(phys.msc_range().limit_min / mfp);
            return {calc_limit(rng), true};
        }();
        tstep_frac.push_back(true_path / this_pstep);

        // Reset RNG from the one sample
        avg_engine_samples.push_back(
            static_cast<real_type>(rng.exchange_count()));

        // Convert physical step limit to geometrical step
        MscStep step_result = [&] {
            MscStepToGeo calc_geom_path(msc_params,
                                        helper,
                                        par.energy(),
                                        helper.msc_mfp(),
                                        phys.dedx_range());
            // Note: alpha units are 1/len, so we multiply by mfp
            auto gp = calc_geom_path(true_path);
            gstep_frac.push_back(gp.step / true_path);
            alpha_over_mfp.push_back(gp.alpha * mfp);
            MscStep result;
            result.true_path = true_path;
            result.geom_path = gp.step;
            result.alpha = gp.alpha;
            result.is_displaced = displaced;
            return result;
        }();

        // No geo->phys conversion needed because we don't test for the
        // geo-limited case here (see the geo->true tests above)
        UrbanMscScatter scatter(
            msc_params, helper, par, phys, mat, geo.dir(), safety, step_result);

        // Angle is the change in angle (original was +z)
        Histogram bin_angle(8, {-1, 1});
        // Fraction of safety
        real_type avg_displacement{0};
        // Interaction type: unchanged, scattered, displaced
        static_assert(static_cast<int>(MscInteraction::Action::size_) == 3);
        Histogram bin_action(3, {-0.5, 2.5});

        for (int i = 0; i < num_samples; ++i)
        {
            MscInteraction interaction = scatter(rng);

            // Bin change in angle from +z
            bin_angle(interaction.direction[2]);
            // Bin isotropic displacement distance as fraction of geo path
            avg_displacement += (interaction.action == Action::displaced
                                     ? norm(interaction.displacement) / safety
                                     : 0);
            bin_action(static_cast<real_type>(interaction.action));
        }

        EXPECT_FALSE(bin_angle.underflow() || bin_angle.overflow());
        auto angle_density = bin_angle.calc_density();
        angle.emplace_back(angle_density.begin(), angle_density.end());
        displace_frac.push_back(avg_displacement / num_samples);
        EXPECT_FALSE(bin_action.underflow() || bin_action.overflow());
        auto action_density = bin_action.calc_density();
        action.emplace_back(action_density.begin(), action_density.end());
        avg_engine_samples.push_back(
            static_cast<real_type>(rng.exchange_count())
            / static_cast<real_type>(num_samples));
    };

    for (auto ptype : {pdg::electron(), pdg::positron()})
    {
        for (auto i : range(num_energy))
        {
            for (auto safety_mfp : {0.1, 1.0, 10.0})
            {
                run_particle(ptype, i, safety_mfp);
            }
        }
    }

    if (!Test::is_reference_rng)
    {
        GTEST_SKIP() << "Not using reference RNG";
    }

    static real_type const expected_lambda_cm[] = {
        20.5388540815787,     20.5388540815787,     20.5388540815787,
        1.09711401406403,     1.09711401406403,     1.09711401406403,
        1.08813928182807,     1.08813928182807,     1.08813928182807,
        0.333518817938779,    0.333518817938779,    0.333518817938779,
        0.0254458013699421,   0.0254458013699421,   0.0254458013699421,
        0.0253820487721655,   0.0253820487721655,   0.0253820487721655,
        0.0253820487721655,   0.0253820487721655,   0.0253820487721655,
        0.00875092824602337,  0.00875092824602337,  0.00875092824602337,
        0.000666943864843848, 0.000666943864843848, 0.000666943864843848,
        0.000171375610473188, 0.000171375610473188, 0.000171375610473188,
        6.8484170517043e-06,  6.8484170517043e-06,  6.8484170517043e-06,
        20.5388540815787,     20.5388540815787,     20.5388540815787,
        1.2024900724861,      1.2024900724861,      1.2024900724861,
        1.19469317292586,     1.19469317292586,     1.19469317292586,
        0.369382892516938,    0.369382892516938,    0.369382892516938,
        0.0288348729197461,   0.0288348729197461,   0.0288348729197461,
        0.0287633147228955,   0.0287633147228955,   0.0287633147228955,
        0.0287633147228955,   0.0287633147228955,   0.0287633147228955,
        0.00992858588155442,  0.00992858588155442,  0.00992858588155442,
        0.000755197954901456, 0.000755197954901456, 0.000755197954901456,
        0.000199040610558353, 0.000199040610558353, 0.000199040610558353,
        9.85690048612464e-06, 9.85690048612464e-06, 9.85690048612464e-06,
    };
    static real_type const expected_pstep_mfp[] = {
        0.000135922383445134, 0.000135922383445134, 0.000135922383445134,
        0.375843344186773,    0.375843344186773,    0.375843344186773,
        0.832532085132573,    0.832532085132573,    0.832532085132573,
        0.112861397844452,    0.112861397844452,    0.112861397844452,
        3.07177840295386,     3.07177840295386,     3.07177840295386,
        0.00393979228775504,  0.00393979228775504,  0.00393979228775504,
        3.93979228775504e-06, 3.93979228775504e-06, 3.93979228775504e-06,
        3.61386010854969,     3.61386010854969,     3.61386010854969,
        4.16720103167306,     4.16720103167306,     4.16720103167306,
        4.33058455456937,     4.33058455456937,     4.33058455456937,
        4.55043386344972,     4.55043386344972,     4.55043386344972,
        0.000135922383445134, 0.000135922383445134, 0.000135922383445134,
        0.34290761265704,     0.34290761265704,     0.34290761265704,
        0.777010400901118,    0.777010400901118,    0.777010400901118,
        0.101903474044278,    0.101903474044278,    0.101903474044278,
        2.73204200257567,     2.73204200257567,     2.73204200257567,
        0.00347665076029643,  0.00347665076029643,  0.00347665076029643,
        3.47665076029643e-06, 3.47665076029643e-06, 3.47665076029643e-06,
        3.15287251646581,     3.15287251646581,     3.15287251646581,
        3.44481390551772,     3.44481390551772,     3.44481390551772,
        3.39624889963953,     3.39624889963953,     3.39624889963953,
        2.642683729665,       2.642683729665,       2.642683729665,
    };
    static real_type const expected_range_mfp[] = {
        0.222209184229394, 0.222209184229394, 0.222209184229394,
        0.830373956064985, 0.830373956064985, 0.830373956064985,
        0.832532085132573, 0.832532085132573, 0.832532085132573,
        1.3608695199494,   1.3608695199494,   1.3608695199494,
        3.07177840295386,  3.07177840295386,  3.07177840295386,
        3.07347983166837,  3.07347983166837,  3.07347983166837,
        3.07347983166837,  3.07347983166837,  3.07347983166837,
        3.61386010854969,  3.61386010854969,  3.61386010854969,
        4.16720103167306,  4.16720103167306,  4.16720103167306,
        4.33058455456937,  4.33058455456937,  4.33058455456937,
        4.55043386344972,  4.55043386344972,  4.55043386344972,
        0.224220140889537, 0.224220140889537, 0.224220140889537,
        0.776263397177781, 0.776263397177781, 0.776263397177781,
        0.777010400901118, 0.777010400901118, 0.777010400901118,
        1.26760641751696,  1.26760641751696,  1.26760641751696,
        2.73204200257567,  2.73204200257567,  2.73204200257567,
        2.7333854949307,   2.7333854949307,   2.7333854949307,
        2.7333854949307,   2.7333854949307,   2.7333854949307,
        3.15287251646581,  3.15287251646581,  3.15287251646581,
        3.44481390551772,  3.44481390551772,  3.44481390551772,
        3.39624889963953,  3.39624889963953,  3.39624889963953,
        2.642683729665,    2.642683729665,    2.642683729665,
    };
    static real_type const expected_msc_range_mfp[] = {
        1.7375156528881e-06,
        -1,
        -1,
        3.6924297069194e-05,
        -1,
        -1,
        3.7296268117771e-05,
        -1,
        -1,
        0.0001201548567813,
        -1,
        -1,
        0.0012395873865631,
        0.0012395873865631,
        -1,
        0.0012421038812226,
        0.0012421038812226,
        -1,
        0.0012421038812226,
        0.0012421038812226,
        -1,
        0.0028876979498507,
        0.0028876979498507,
        -1,
        0.016036397835388,
        0.016036397835388,
        -1,
        0.035782778085125,
        0.035782778085125,
        -1,
        0.2261621076249,
        0.2261621076249,
        -1,
        8.1327526181451e-07,
        -1,
        -1,
        1.7283077315793e-05,
        -1,
        -1,
        1.7457185014573e-05,
        -1,
        -1,
        5.6240628649686e-05,
        -1,
        -1,
        0.000580211035609,
        0.000580211035609,
        -1,
        0.00058138892592017,
        0.00058138892592017,
        -1,
        0.00058138892592017,
        0.00058138892592017,
        -1,
        0.0013516386469972,
        0.0013516386469972,
        -1,
        0.007506122679504,
        0.007506122679504,
        -1,
        0.016748768949078,
        0.016748768949078,
        -1,
        0.10585921743233,
        0.10585921743233,
        -1,
    };
    static real_type const expected_tstep_frac[] = {
        1,
        1,
        1,
        0.428185239577015,
        1,
        1,
        0.1314917824137,
        1,
        1,
        0.812908375522931,
        1,
        1,
        0.0304870388031327,
        0.237587362399411,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0.0386356187222668,
        0.163063948290657,
        1,
        0.0422213759538138,
        0.153890451270342,
        1,
        0.037112075572536,
        0.130207923434767,
        1,
        0.0497012184797361,
        0.127782226911646,
        1,
        1,
        1,
        1,
        0.419007195787467,
        1,
        1,
        0.18589735830935,
        1,
        1,
        0.828223169442488,
        1,
        1,
        0.0361940511001021,
        0.203936772328651,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0.041205130699986,
        0.176298708096789,
        1,
        0.0431449637527839,
        0.185777197783189,
        1,
        0.0485348209523478,
        0.183379508768606,
        1,
        0.0400574674313191,
        0.230013564862459,
        1,
    };
    static real_type const expected_gstep_frac[] = {
        0.999932041887322, 0.999932041887322, 0.999932041887322,
        0.914983284361232, 0.789508087489774, 0.789508087489774,
        0.943147254795729, 0.545693037580652, 0.545693037580652,
        0.953902131208786, 0.943237044604046, 0.943237044604046,
        0.954603398056897, 0.687243309162238, 0.245592932875363,
        0.998032688303953, 0.998032688303953, 0.998032688303953,
        0.999998030106443, 0.999998030106443, 0.999998030106443,
        0.933326950829759, 0.744518312241102, 0.216738257440219,
        0.916967770754019, 0.727260136632899, 0.193528371331087,
        0.923778943718814, 0.755832102450769, 0.187596686585302,
        0.89498283406445,  0.749792488512173, 0.180166095948845,
        0.999932041887322, 0.999932041887322, 0.999932041887322,
        0.924007207431449, 0.806284290015465, 0.806284290015465,
        0.923521215266624, 0.562742907690862, 0.562742907690862,
        0.957514515874093, 0.948636257619268, 0.948636257619268,
        0.952148326392318, 0.750338600525416, 0.267949824602684,
        0.998263687386877, 0.998263687386877, 0.998263687386877,
        0.99999826167762,  0.99999826167762,  0.99999826167762,
        0.937766664020675, 0.755461396798857, 0.24079718219981,
        0.929235618245816, 0.725264533203252, 0.224981297587874,
        0.921929708249074, 0.731334621899844, 0.22746664777829,
        0.94888968703467,  0.732912731170593, 0.274522872204435,
    };
    static real_type const expected_alpha_over_mfp[] = {
        0,
        0,
        0,
        1.9277467073457,
        1.71317191957781,
        1.71317191957781,
        1.97202984665246,
        1.2011549078505,
        1.2011549078505,
        1.1554025416541,
        1.15064718558483,
        1.15064718558483,
        0,
        0.386474485626039,
        0.325544316295208,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0.276712426591775,
        0.276712426591775,
        0,
        0.239969224522513,
        0.239969224522513,
        0,
        0.230915708352782,
        0.230915708352782,
        0,
        0.219759264722483,
        0.219759264722483,
        0,
        0,
        0,
        2.0653091054094,
        1.84335933124654,
        1.84335933124654,
        2.07849483045561,
        1.28698405946726,
        1.28698405946726,
        1.23339548906847,
        1.22904666675899,
        1.22904666675899,
        0,
        0.429420539932074,
        0.36602658343365,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0.317171085978745,
        0.317171085978745,
        0,
        0.290291443145377,
        0.290291443145377,
        0,
        0.2944424951028,
        0.2944424951028,
        0,
        0.378403207608488,
        0.378403207608488,
    };
    static std::vector<real_type> const expected_angle[] = {
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0112, 0.0152, 0.0224, 0.0432, 0.068, 0.168, 0.6308, 3.0412},
        {0.092, 0.0888, 0.1052, 0.1708, 0.3208, 0.5624, 1.0008, 1.6592},
        {0.0792, 0.0836, 0.118, 0.162, 0.336, 0.5556, 1.0032, 1.6624},
        {0.004, 0.0072, 0.0088, 0.024, 0.0376, 0.086, 0.3308, 3.5016},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0048, 0.0048, 0.0096, 0.012, 0.0232, 0.0556, 0.2228, 3.6672},
        {0.004, 0.008, 0.012, 0.0212, 0.0288, 0.0816, 0.284, 3.5604},
        {0.0052, 0.006, 0.008, 0.0188, 0.0308, 0.0724, 0.3144, 3.5444},
        {0.004, 0.006, 0.0116, 0.008, 0.028, 0.056, 0.2168, 3.6696},
        {0.1128, 0.1408, 0.1776, 0.2808, 0.4468, 0.6636, 0.9312, 1.2464},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0.0016, 0.0004, 0.0012, 3.9968},
        {0, 0.0004, 0, 0, 0.0004, 0.0004, 0.0024, 3.9964},
        {0, 0, 0, 0.0004, 0, 0.0008, 0.0028, 3.996},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0096, 0.0144, 0.0168, 0.0328, 0.0404, 0.1092, 0.3532, 3.4236},
        {0.0872, 0.1004, 0.1308, 0.186, 0.3444, 0.5868, 1.0088, 1.5556},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0136, 0.0188, 0.0212, 0.0344, 0.0696, 0.1364, 0.3988, 3.3072},
        {0.104, 0.1056, 0.1484, 0.2112, 0.3484, 0.6304, 1.0072, 1.4448},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0144, 0.0196, 0.0268, 0.0336, 0.0512, 0.1192, 0.364, 3.3712},
        {0.076, 0.088, 0.1048, 0.1812, 0.3072, 0.5928, 1.0112, 1.6388},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0304, 0.0332, 0.0396, 0.0612, 0.09, 0.1536, 0.4312, 3.1608},
        {0.0732, 0.0796, 0.1148, 0.1912, 0.3292, 0.5856, 1.0092, 1.6172},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0.0004, 0, 0, 0, 0, 0, 3.9996},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.01, 0.0168, 0.0176, 0.0312, 0.0644, 0.1424, 0.564, 3.1536},
        {0.0612, 0.0776, 0.0812, 0.142, 0.2932, 0.55, 1.0456, 1.7492},
        {0.0648, 0.068, 0.0816, 0.1364, 0.2796, 0.532, 1.064, 1.7736},
        {0.0104, 0.0136, 0.022, 0.03, 0.0632, 0.148, 0.54, 3.1728},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0024, 0.0072, 0.006, 0.0132, 0.0232, 0.0512, 0.2004, 3.6964},
        {0.006, 0.006, 0.0128, 0.0168, 0.0284, 0.0716, 0.2884, 3.57},
        {0.0044, 0.0068, 0.0112, 0.0208, 0.0288, 0.0732, 0.2832, 3.5716},
        {0.006, 0.0084, 0.0072, 0.0164, 0.0276, 0.0608, 0.2536, 3.62},
        {0.086, 0.0872, 0.1108, 0.1848, 0.3376, 0.5728, 1.0272, 1.5936},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0.0004, 0, 0.0008, 0.0008, 0.002, 3.996},
        {0, 0, 0, 0.0004, 0.0004, 0, 0.0028, 3.9964},
        {0, 0, 0.0004, 0, 0.0004, 0.0012, 0.0024, 3.9956},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.008, 0.0112, 0.0168, 0.026, 0.0472, 0.1088, 0.3452, 3.4368},
        {0.0784, 0.0864, 0.1172, 0.1844, 0.324, 0.578, 1.0228, 1.6088},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0128, 0.0112, 0.0152, 0.0344, 0.0596, 0.1184, 0.3636, 3.3848},
        {0.0928, 0.1076, 0.1484, 0.2276, 0.3668, 0.6228, 0.982, 1.452},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0156, 0.0164, 0.0204, 0.0396, 0.0612, 0.132, 0.3616, 3.3532},
        {0.0932, 0.106, 0.1368, 0.2232, 0.3628, 0.6072, 0.9872, 1.4836},
        {0, 0, 0, 0, 0, 0, 0, 4},
        {0.0064, 0.0116, 0.0128, 0.0208, 0.0328, 0.0744, 0.196, 3.6452},
        {0.098, 0.1088, 0.128, 0.2176, 0.3584, 0.6104, 0.9688, 1.51},
        {0, 0, 0, 0, 0, 0, 0, 4},
    };
    static real_type const expected_displace_frac[] = {
        1.15675694441662e-05,
        0,
        0,
        0.474019351076487,
        0,
        0,
        0.265614040950649,
        0,
        0,
        0.20100261625224,
        0,
        0,
        0.20364276446685,
        0.387015394888293,
        0,
        0.00180315918051119,
        0.000180315918051118,
        0,
        0,
        0,
        0,
        0.365939996842403,
        0.28719032531138,
        0,
        0.51242516444572,
        0.321315865126536,
        0,
        0.449262005620767,
        0.269520975532346,
        0,
        0.73650464453294,
        0.280859788817916,
        0,
        1.15675694441662e-05,
        0,
        0,
        0.401061540429533,
        0,
        0,
        0.404428627994976,
        0,
        0,
        0.177677325011647,
        0,
        0,
        0.220623819800052,
        0.268870100251206,
        0,
        0.00149494179917608,
        0.000149494179917594,
        0,
        0,
        0,
        0,
        0.329338761494588,
        0.265856789671445,
        0,
        0.400884004722678,
        0.321637179277189,
        0,
        0.466108962533707,
        0.31007698660838,
        0,
        0.24389305748632,
        0.301881458577672,
        0,
    };
    static std::vector<int> const expected_action[] = {
        {0, 0, 1}, {0, 1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {1, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {0, 0, 1}, {0, 0, 1}, {0, 1, 0},
        {0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 1}, {1, 0, 0},
        {0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {0, 0, 1}, {0, 0, 1}, {1, 0, 0},
        {0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {0, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 0}, {1, 0, 0},
        {0, 0, 1}, {0, 1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 1}, {1, 0, 0},
        {0, 0, 1}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {0, 0, 1}, {0, 0, 1}, {1, 0, 0},
        {0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {0, 0, 1}, {0, 0, 1}, {1, 0, 0},
    };
    static real_type const expected_avg_engine_samples[] = {
        0, 12,      0, 8,  0, 7.9998,  4, 12, 0, 6,  0, 6,       4, 12,
        0, 0,       0, 0,  4, 12,      0, 8,  0, 8,  4, 12,      4, 10,
        0, 0,       0, 12, 0, 12,      0, 8,  0, 8,  0, 8,       0, 8,
        4, 12,      4, 10, 0, 0,       4, 12, 4, 10, 0, 0,       4, 11.9994,
        4, 10,      0, 0,  0, 11.9536, 4, 10, 0, 0,  0, 11.9998, 0, 8,
        0, 8,       4, 12, 0, 6,       0, 6,  4, 12, 0, 0,       0, 0,
        4, 12,      0, 8,  0, 8,       4, 12, 4, 10, 0, 0,       0, 12,
        0, 12,      0, 8,  0, 8,       0, 8,  0, 8,  4, 12,      4, 10,
        0, 0,       4, 12, 4, 10,      0, 0,  4, 12, 4, 10,      0, 0,
        0, 11.9992, 4, 10, 0, 0,
    };

    EXPECT_VEC_SOFT_EQ(expected_lambda_cm, lambda_cm);
    EXPECT_VEC_SOFT_EQ(expected_pstep_mfp, pstep_mfp);
    EXPECT_VEC_SOFT_EQ(expected_range_mfp, range_mfp);

    EXPECT_VEC_SOFT_EQ(expected_msc_range_mfp, msc_range_mfp);
    EXPECT_VEC_SOFT_EQ(expected_tstep_frac, tstep_frac);
    EXPECT_VEC_SOFT_EQ(expected_gstep_frac, gstep_frac);
    EXPECT_VEC_SOFT_EQ(expected_alpha_over_mfp, alpha_over_mfp);

    EXPECT_VEC_NEAR(expected_angle, angle, 2e-12_r);
    EXPECT_VEC_NEAR(expected_displace_frac, displace_frac, 1e-12_r);
    EXPECT_VEC_EQ(expected_action, action);
    EXPECT_VEC_EQ(expected_avg_engine_samples, avg_engine_samples);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
