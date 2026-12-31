//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/em/WentzelVIMsc.test.cc
//---------------------------------------------------------------------------//
#include <cmath>

#include "corecel/Constants.hh"
#include "celeritas/Quantities.hh"
#include "celeritas/Units.hh"
#include "celeritas/em/params/WentzelOKVIParams.hh"
#include "celeritas/em/params/WentzelVIMscParams.hh"
#include "celeritas/em/xs/WentzelMacroXsCalculator.hh"
#include "celeritas/io/ImportData.hh"
#include "celeritas/mat/MaterialParams.hh"
#include "celeritas/mat/MaterialTrackView.hh"
#include "celeritas/mat/MaterialView.hh"
#include "celeritas/phys/CutoffParams.hh"
#include "celeritas/phys/PDGNumber.hh"
#include "celeritas/phys/ParticleParams.hh"
#include "celeritas/phys/ParticleTrackView.hh"

#include "MscTestBase.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
namespace
{
real_type to_inv_cm(real_type xs_native)
{
    return native_value_to<units::InvCmXs>(xs_native).value();
}

}  // namespace

//---------------------------------------------------------------------------//
// TEST HARNESS
//---------------------------------------------------------------------------//

class WentzelVIMscTest : public MscTestBase
{
    void SetUp() override
    {
        // Load Wentzel VI MSC data
        msc_params_ = WentzelVIMscParams::from_import(*this->particle(),
                                                      this->imported_data());
        ASSERT_TRUE(msc_params_);

        // Default to using both single and multiple Coulomb scattering
        WentzelOKVIParams::Options options;
        options.is_combined = true;
        options.polar_angle_limit = 0.15;
        wentzel_params_ = std::make_shared<WentzelOKVIParams>(
            this->material(), this->particle(), options);
        ASSERT_TRUE(wentzel_params_);

        mat_id_ = this->material()->find_material("G4_STAINLESS-STEEL");
        CELER_ASSERT(mat_id_);
    }

  protected:
    struct XsResult
    {
        std::vector<real_type> xs;
        std::vector<real_type> costheta_limit;
    };

    // Calculate cross sections at several angles for each energy [MeV]
    XsResult calc_total_xs(PDGNumber pdg, std::vector<real_type> const&);

    std::shared_ptr<WentzelVIMscParams const> msc_params_;
    std::shared_ptr<WentzelOKVIParams const> wentzel_params_;
    PhysMatId mat_id_;
};

auto WentzelVIMscTest::calc_total_xs(
    PDGNumber pdg, std::vector<real_type> const& energies) -> XsResult
{
    auto const& data = msc_params_->host_ref();
    auto const& wentzel = wentzel_params_->host_ref();

    MaterialView material = this->material()->get(mat_id_);

    XsResult result;
    for (real_type energy : energies)
    {
        ParticleTrackView particle
            = this->make_par_view(pdg, MevEnergy{energy});
        // Like the interactors, always use the electron production cutoff
        MevEnergy cutoff = this->cutoff()->get(mat_id_).energy(
            this->particle()->find(pdg::electron()));

        result.costheta_limit.push_back(
            1
            - wentzel.params.a_sq_factor * wentzel.inv_mass_cbrt_sq[mat_id_]
                  / value_as<units::MevMomentumSq>(particle.momentum_sq()));

        // The cross section is zero if cos(theta) is above the maximum of the
        // cosine of the polar angle limit (i.e. if single Coulomb scattering
        // is used) and \c 1 - a_sq_factor * inv_mass_cbrt_sq / momentum_sq
        for (real_type theta : {0.0, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.15})
        {
            WentzelMacroXsCalculator calc_xs(
                particle, material, data, wentzel, cutoff);
            result.xs.push_back(to_inv_cm(calc_xs(std::cos(theta))));
        }
    }
    return result;
}

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//

TEST_F(WentzelVIMscTest, params)
{
    auto const& data = msc_params_->host_ref();
    // Limits are per particle: e+, e- use Wentzel VI above 100 MeV, while
    // muon tables span the full range
    ASSERT_EQ(4, data.energy_limits.size());
    std::vector<real_type> limits;
    for (auto const& lim : data.energy_limits[AllItems<MscEnergyLimits>{}])
    {
        limits.push_back(value_as<MevEnergy>(lim[Bound::lo]));
        limits.push_back(value_as<MevEnergy>(lim[Bound::hi]));
    }
    static real_type const expected_limits[]
        = {1e2, 1e8, 1e2, 1e8, 1e-4, 1e8, 1e-4, 1e8};
    EXPECT_VEC_SOFT_EQ(expected_limits, limits);
    EXPECT_EQ(1.25, data.params.single_scattering_factor);
    // Electron, positron, mu-, and mu+ in each of two materials
    EXPECT_EQ(8, data.xs.size());

    auto const& wentzel = wentzel_params_->host_ref();
    EXPECT_TRUE(wentzel.params.is_combined);
    EXPECT_SOFT_EQ(0.98877107793604224, wentzel.params.costheta_limit);
    EXPECT_SOFT_EQ(1, wentzel.params.screening_factor);
    if (CELERITAS_UNITS == CELERITAS_UNITS_CGS)
    {
        EXPECT_SOFT_EQ(19468.968608592968, wentzel.params.a_sq_factor);
    }
    EXPECT_EQ(2, wentzel.inv_mass_cbrt_sq.size());
    EXPECT_SOFT_EQ(0.99474144548163,
                   wentzel.inv_mass_cbrt_sq[PhysMatId(0)].get());
    EXPECT_SOFT_EQ(0.06886737068778,
                   wentzel.inv_mass_cbrt_sq[PhysMatId(1)].get());
}

TEST_F(WentzelVIMscTest, TEST_IF_CELERITAS_DOUBLE(total_xs))
{
    auto result
        = this->calc_total_xs(pdg::electron(), {1e2, 1e3, 1e4, 1e6, 1e8});
    auto const& xs = result.xs;
    auto const& costheta_limit = result.costheta_limit;

    static double const expected_costheta_limit[] = {
        0.867278740806857,
        0.998660592194022,
        0.99998659360335,
        0.99999999865922,
        0.99999999999987,
    };
    static double const expected_xs[] = {
        91006.5370438125,
        90538.4041307439,
        59996.7333887116,
        1728.03364993499,
        17.0528568795061,
        0.0942480812813557,
        0,
        90817.2135649348,
        60099.8755718364,
        1743.56156584248,
        17.277472628459,
        0.164811766227272,
        0,
        0,
        90797.8863536697,
        1745.12635159346,
        17.2932310804339,
        0.164967765386353,
        0,
        0,
        0,
        90795.7558757252,
        0.164985073942736,
        0,
        0,
        0,
        0,
        0,
        90795.9317694474,
        0,
        0,
        0,
        0,
        0,
        0,
    };
    EXPECT_VEC_SOFT_EQ(expected_costheta_limit, costheta_limit);
    EXPECT_VEC_SOFT_EQ(expected_xs, xs);
}

TEST_F(WentzelVIMscTest, particle_energy_limits)
{
    // Raise the positron lower energy limit to 1 GeV
    auto models = this->imported_data().msc_models;
    for (auto& m : models)
    {
        if (m.particle_pdg == pdg::positron().get())
        {
            for (auto& grid : m.xs_table.grids)
            {
                grid.x[Bound::lo] = std::log(1e3);
            }
        }
    }
    WentzelVIMscParams params(*this->particle(), models);
    auto const& data = params.host_ref();

    std::vector<real_type> limits;
    for (auto const& lim : data.energy_limits[AllItems<MscEnergyLimits>{}])
    {
        limits.push_back(value_as<MevEnergy>(lim[Bound::lo]));
        limits.push_back(value_as<MevEnergy>(lim[Bound::hi]));
    }
    // Positron, electron, mu+, mu-
    static real_type const expected_limits[]
        = {1e3, 1e8, 1e2, 1e8, 1e-4, 1e8, 1e-4, 1e8};
    EXPECT_VEC_SOFT_EQ(expected_limits, limits);
}

TEST_F(WentzelVIMscTest, TEST_IF_CELERITAS_DOUBLE(total_xs_muon))
{
    auto result = this->calc_total_xs(pdg::mu_minus(), {1e2, 1e4, 1e6});

    static double const expected_costheta_limit[] = {
        0.95693197015005,
        0.999986869697519,
        0.99999999865951,
    };
    static double const expected_xs[] = {
        69298.5470604783,
        68604.2147146692,
        34444.1198351694,
        677.638973824732,
        6.56451156365881,
        0.0366358709434904,
        0,
        52951.5673209586,
        1493.43950762205,
        14.9251932823246,
        0.142362377252982,
        0,
        0,
        0,
        52946.3931491431,
        0.14544195291329,
        0,
        0,
        0,
        0,
        0,
    };
    EXPECT_VEC_SOFT_EQ(expected_costheta_limit, result.costheta_limit);
    EXPECT_VEC_SOFT_EQ(expected_xs, result.xs);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
