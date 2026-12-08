//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/em/distribution/WentzelDistribution.hh
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/random/distribution/BernoulliDistribution.hh"
#include "corecel/random/distribution/RejectionSampler.hh"
#include "celeritas/em/xs/MottRatioCalculator.hh"
#include "celeritas/em/xs/NuclearFormFactors.hh"
#include "celeritas/em/xs/WentzelHelper.hh"
#include "celeritas/mat/IsotopeView.hh"
#include "celeritas/phys/ParticleTrackView.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Sample the polar scattering angle cosine for Wentzel Coulomb scattering.
 *
 * This chooses between sampling scattering off an electron or nucleus based on
 * the relative cross sections. Electron scattering imposes a maximum
 * scattering angle. As in \c G4WentzelOKandVIxSection::SampleSingleScattering,
 * both electron and nuclear scattering reject an angular change based on a
 * spin correction to the Rutherford cross section (the Mott cross section for
 * electrons and positrons, see \c MottRatioCalculator). Nuclear scattering
 * additionally depends on nuclear form factors (see \c ExpNuclearFormFactor,
 * \c GaussianNuclearFormFactor, and \c UUNuclearFormFactor ) that describe an
 * approximate spatial charge distribution of the nucleus. The electronic and
 * nuclear cross sections are calculated by \c WentzelHelper . The class is
 * used by \c CoulombScatteringInteractor .
 *
 * The polar angle distribution is given in
 * \citet{fernandez-msc-1993, https://doi.org/10.1016/0168-583X(93)95827-R}
 * Eq. 88 and is normalized on the interval
 * \f$ cos\theta \in [\cos\theta_\mathrm{min}, \cos\theta_\mathrm{max}] \f$.
 * The sampling function for the angular deflection
 * \f[
 * \mu(\theta) \equiv \frac{1}{2}(1 - \cos\theta)
 * \f]
 * is
 * \f[
   \mu = \mu_1 + \frac{(A + \mu_1) \xi (\mu_2 - \mu_1)}{A + \mu_2 - \xi (\mu_2
   - \mu_1)},
 * \f]
 * where \f$ \mu_1 = \frac{1}{2}(1 - \cos\theta_\mathrm{min}) \f$,
 * \f$ \mu_2 = \frac{1}{2}(1 - \cos\theta_\mathrm{max}) \f$,
 * \f$ A \f$ is the screening coefficient, and
 * \f$ \xi \sim U(0,1) \f$.
 */
class WentzelDistribution
{
  public:
    //!@{
    //! \name Type aliases
    using MomentumSq = units::MevMomentumSq;
    using Energy = units::MevEnergy;
    using Mass = units::MevMass;
    using MottCoeffMatrix = MottElementData::MottCoeffMatrix;
    //!@}

  public:
    // Construct with state and model data
    inline CELER_FUNCTION WentzelDistribution(
        NativeCRef<WentzelOKVIData> const& wentzel,
        WentzelHelper const& helper,
        ParticleTrackView const& particle,
        IsotopeView const& target,
        ElementId el_id,
        real_type cos_thetamin,
        real_type cos_thetamax);

    // Sample the polar scattering angle
    template<class Engine>
    inline CELER_FUNCTION real_type operator()(Engine& rng) const;

  private:
    //// DATA ////

    // Shared Coulomb scattering data
    NativeCRef<WentzelOKVIData> const& wentzel_;

    // Helper for calculating xs ratio and other quantities
    WentzelHelper const& helper_;

    // Incident particle
    ParticleTrackView const& particle_;

    // Target isotope
    IsotopeView const& target_;

    // Matrix of Mott coefficients for the target element
    MottCoeffMatrix const& mott_coeffs_;

    // Cosine of the minimum scattering angle
    real_type cos_thetamin_;

    // Cosine of the maximum scattering angle
    real_type cos_thetamax_;

    //// TYPES ////

    using InvMomSq = RealQuantity<UnitInverse<units::MevMomentumSq::unit_type>>;

    //// HELPER FUNCTIONS ////

    // Calculates the form factor from the scattered polar angle
    inline CELER_FUNCTION real_type calculate_form_factor(
        real_type cos_t) const;

    // Calculate the spin (e.g., Mott) correction to the Rutherford xs
    inline CELER_FUNCTION real_type calc_spin_correction(real_type cos_t) const;

    // Calculate the nuclear form momentum scale
    inline CELER_FUNCTION real_type nuclear_form_momentum_scale() const;

    // Calculate the squared momentum transfer to the target
    inline CELER_FUNCTION real_type mom_transfer_sq(real_type cos_t) const;

    // Momentum prefactor used in exponential and gaussian form factors
    inline CELER_FUNCTION InvMomSq nuclear_form_prefactor() const;

    // Sample the scattered polar angle
    template<class Engine>
    inline CELER_FUNCTION real_type sample_costheta(
        real_type cos_thetamin, real_type cos_thetamax, Engine& rng) const;

    // Helper function for calculating the flat form factor
    inline static CELER_FUNCTION real_type flat_form_factor(real_type x);

    // Momentum coefficient used in the flat nuclear form factor model
    static CELER_CONSTEXPR_FUNCTION real_type flat_coeff();
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct with state and model data.
 */
CELER_FUNCTION WentzelDistribution::WentzelDistribution(
    NativeCRef<WentzelOKVIData> const& wentzel,
    WentzelHelper const& helper,
    ParticleTrackView const& particle,
    IsotopeView const& target,
    ElementId el_id,
    real_type cos_thetamin,
    real_type cos_thetamax)
    : wentzel_(wentzel)
    , helper_(helper)
    , particle_(particle)
    , target_(target)
    , mott_coeffs_(particle_.charge() < zero_quantity()
                       ? wentzel_.mott_coeffs[el_id].electron
                       : wentzel_.mott_coeffs[el_id].positron)
    , cos_thetamin_(cos_thetamin)
    , cos_thetamax_(cos_thetamax)
{
    CELER_EXPECT(el_id < wentzel_.mott_coeffs.size());
    CELER_EXPECT(cos_thetamin_ >= -1 && cos_thetamin_ <= 1);
    CELER_EXPECT(cos_thetamax_ >= -1 && cos_thetamax_ <= 1);
    CELER_EXPECT(cos_thetamax_ <= cos_thetamin_);
}

//---------------------------------------------------------------------------//
/*!
 * Sample the cosine polar scattered angle of the incident particle.
 */
template<class Engine>
CELER_FUNCTION real_type WentzelDistribution::operator()(Engine& rng) const
{
    real_type cos_theta;
    real_type form_factor_sq = 1;
    if (BernoulliDistribution(
            helper_.calc_xs_electron(cos_thetamin_, cos_thetamax_),
            helper_.calc_xs_nuclear(cos_thetamin_, cos_thetamax_))(rng))
    {
        // Scattered off of electrons: no nuclear form factor
        real_type const cos_thetamax_elec = helper_.cos_thetamax_electron();
        real_type cos_thetamin = max(cos_thetamin_, cos_thetamax_elec);
        real_type cos_thetamax = max(cos_thetamax_, cos_thetamax_elec);
        CELER_ASSERT(cos_thetamin > cos_thetamax);
        cos_theta = this->sample_costheta(cos_thetamin, cos_thetamax, rng);
    }
    else
    {
        // Scattered off of nucleus
        cos_theta = this->sample_costheta(cos_thetamin_, cos_thetamax_, rng);
        form_factor_sq = ipow<2>(this->calculate_form_factor(cos_theta));
    }

    // Reject "false" scattering due to the form factor and spin effects
    real_type xs = this->calc_spin_correction(cos_theta) * form_factor_sq;
    if (particle_.is_heavy())
    {
        // The heavy-particle correction can exceed the maximum, in which
        // case Geant4 always accepts
        xs = min(xs, helper_.mott_factor());
    }
    if (RejectionSampler<real_type>{helper_.mott_factor()}(xs, rng))
    {
        // Reject scattering event: no change in direction
        cos_theta = 1;
    }
    return cos_theta;
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the ratio of the spin-corrected to the Rutherford cross section.
 *
 * For electrons and positrons this is the Mott ratio (see \c
 * MottRatioCalculator). For heavier particles, this is the McKinley-Feshbach
 * approximation (Eq. 7 of \citet{mckinley-mott-1948,
 * https://doi.org/10.1103/PhysRev.74.1759}) with a target recoil factor:
 * \f[
   \frac{1 - \beta^2 \sin^2(\theta/2) - \pi \alpha z Z \beta \sin(\theta/2)
   [1 - \sin(\theta/2)]}{1 + (1 - \cos\theta) p / M} \,.
 * \f]
 * Here \f$ \alpha \f$ is the fine-structure constant, \f$ \theta \f$ is the
 * lab-frame scattering angle, \f$ z \f$ is the signed projectile charge
 * number, \f$ Z \f$ is the target atomic number, \f$ p \f$ is the projectile
 * momentum, and \f$ M \f$ is the target nuclear mass (in natural units).
 *
 * The numerator assumes a pointlike spin-1/2 projectile and is derived for
 * relativistic electrons with \f$ Z \alpha \lesssim 0.2 \f$. Unlike Geant4's
 * implementation in \c G4WentzelOKandVIxSection::SampleSingleScattering, it
 * uses the angular dependence of McKinley and Feshbach rather than Mott's
 * original approximation and accounts for the projectile charge sign.
 *
 * The recoil factor inherited from Geant4 corresponds to the lab-frame
 * correction in Eq. 36 of \citet{hofstadter-electron-1956,
 * https://doi.org/10.1103/RevModPhys.28.214} in the ultrarelativistic limit.
 * Applying this correction to nonrelativistic projectiles is an additional
 * approximation, particularly when the projectile and target masses are
 * comparable.
 *
 * \todo The particle spin isn't available, so this assumes spin 1/2 (muons,
 * protons), which is wrong for spin-0 hadrons such as pions.
 */
CELER_FUNCTION real_type WentzelDistribution::calc_spin_correction(
    real_type cos_t) const
{
    using namespace celeritas::literals;

    if (!particle_.is_heavy())
    {
        return MottRatioCalculator(mott_coeffs_,
                                   std::sqrt(particle_.beta_sq()))(cos_t);
    }

    constexpr real_type pi_alpha = static_cast<real_type>(
        constants::pi * constants::alpha_fine_structure);

    real_type const sin_half_sq = 0.5_r * (1 - cos_t);
    real_type const spin_term = particle_.beta_sq() * sin_half_sq;

    // Higher-order Coulomb correction (positive for negative projectiles)
    real_type const coulomb_term
        = -pi_alpha * value_as<units::ElementaryCharge>(particle_.charge())
          * helper_.atomic_number().get() * std::sqrt(spin_term)
          * (1 - std::sqrt(sin_half_sq));

    // Approximate target recoil correction
    real_type const recoil
        = (1 - cos_t) * value_as<units::MevMomentum>(particle_.momentum())
          / value_as<Mass>(target_.nuclear_mass());

    return (1 - spin_term + coulomb_term) / (1 + recoil);
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the form factor based on the form factor model.
 *
 * The models, described in \citet{leroy-2016,
 * https://doi-org.ezproxy.cern.ch/10.1142/9167} section 2.4.2.1, parameterize
 * the charge distribution inside a nucleus.
 */
CELER_FUNCTION real_type WentzelDistribution::calculate_form_factor(
    real_type cos_t) const
{
    CELER_EXPECT(cos_t >= -1 && cos_t <= 1);

    using MomSq = NuclearFormFactorTraits::MomentumSq;

    if (wentzel_.params.form_factor_type == NuclearFormFactorType::none)
    {
        return 1;
    }

    // Approximate squared momentum transfer to the target (assuming heavy
    // target and light projectile)
    auto mt_sq
        = MomSq{2 * value_as<MomSq>(particle_.momentum_sq()) * (1 - cos_t)};

    auto calc_ff = [mt_sq](auto&& calc_form_factor) {
        real_type result = calc_form_factor(mt_sq);
        CELER_ENSURE(result >= 0 && result <= 1);
        return result;
    };

    switch (wentzel_.params.form_factor_type)
    {
        case NuclearFormFactorType::flat:
            return calc_ff(UUNuclearFormFactor{target_.atomic_mass_number()});
        case NuclearFormFactorType::exponential:
            return calc_ff(
                ExpNuclearFormFactor{this->nuclear_form_prefactor()});
        case NuclearFormFactorType::gaussian:
            return calc_ff(
                GaussianNuclearFormFactor{this->nuclear_form_prefactor()});
        default:
            CELER_ASSERT_UNREACHABLE();
    }
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the flat form factor.
 *
 * See \cite{leroy-2016} Eq. 2.265.
 */
CELER_FUNCTION real_type WentzelDistribution::flat_form_factor(real_type x)
{
    return 3 * (std::sin(x) - x * std::cos(x)) / ipow<3>(x);
}

//---------------------------------------------------------------------------//
/*!
 * Momentum coefficient used in the flat model for the nuclear form factors.
 *
 * This is the ratio of \f$ r_1 / \hbar \f$ where \f$ r_1 \f$ is defined in
 * Eq. 2.265 of \cite{leroy-2016}.
 */
CELER_CONSTEXPR_FUNCTION real_type WentzelDistribution::flat_coeff()
{
    return native_value_to<units::MevMomentum>(
               2 * units::femtometer / constants::hbar_planck)
        .value();
}

//---------------------------------------------------------------------------//
/*!
 * Get the constant prefactor of the squared momentum transfer.
 */
CELER_FUNCTION auto WentzelDistribution::nuclear_form_prefactor() const
    -> InvMomSq
{
    CELER_EXPECT(target_.isotope_id() < wentzel_.nuclear_form_prefactor.size());
    return InvMomSq{wentzel_.nuclear_form_prefactor[target_.isotope_id()]};
}

//---------------------------------------------------------------------------//
/*!
 * Sample the scattering polar angle of the incident particle.
 */
template<class Engine>
CELER_FUNCTION real_type WentzelDistribution::sample_costheta(
    real_type cos_thetamin, real_type cos_thetamax, Engine& rng) const
{
    using namespace celeritas::literals;

    // Sample scattering angle [fern] eqn 92, where cos(theta) = 1 - 2*mu
    real_type const mu1 = 0.5_r * (1 - cos_thetamin);
    real_type const mu2 = 0.5_r * (1 - cos_thetamax);
    real_type const w = generate_canonical(rng) * (mu2 - mu1);
    real_type const sc = helper_.screening_coefficient();

    real_type result = 1 - 2 * mu1 - 2 * (sc + mu1) * w / (sc + mu2 - w);
    CELER_ENSURE(result >= -1 && result <= 1);
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
