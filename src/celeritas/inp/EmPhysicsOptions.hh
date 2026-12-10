//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/inp/EmPhysicsOptions.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Constants.hh"
#include "corecel/inp/Grid.hh"
#include "corecel/math/Quantity.hh"
#include "celeritas/Types.hh"
#include "celeritas/UnitTypes.hh"
#include "celeritas/Units.hh"

namespace celeritas
{
namespace inp
{
//---------------------------------------------------------------------------//
/*!
 * Continuous energy loss options for a class of charged particles.
 *
 * Continuous energy loss limits the step of a track with range \f$ r \f$ to
 * \f[
   s = \alpha r + \rho (1 - \alpha) (2 - \frac{\rho}{r})
 * \f]
 * where \f$ \alpha \f$ is \c max_step_over_range and \f$ \rho \f$ is
 * \c min_range. A track with a range below \f$ \rho \f$ can travel its full
 * range in one step. This is Geant4's "step function"
 * (\c G4EmParameters::SetStepFunction and \c SetStepFunctionMuHad). Geant4
 * provides no way to read it back, so it is not imported.
 *
 * A track that slows below the \c tracking_cut kinetic energy during a step
 * deposits all of its remaining energy along that step and stops; stopped
 * tracks are killed unless they have an at-rest process. A track ending its
 * step on a volume boundary keeps its energy until its next step.
 */
struct EnergyLossParticleOptions
{
    using Energy = Quantity<units::Mev, double>;

    //! Maximum step as a fraction of the range at high energy
    double max_step_over_range{0.2};
    //! Range below which the step is not scaled [len]
    double min_range{1 * units::millimeter};
    //! Tracking cut energy [MeV]
    Energy tracking_cut{0.001};

    //! Whether the options are valid
    explicit operator bool() const
    {
        return max_step_over_range > 0 && max_step_over_range <= 1
               && min_range > 0 && tracking_cut > zero_quantity();
    }
};

//---------------------------------------------------------------------------//
/*!
 * Continuous energy loss options for charged particles.
 */
struct EnergyLossOptions
{
    using Energy = EnergyLossParticleOptions::Energy;

    //! Options for electrons and positrons
    EnergyLossParticleOptions light;
    //! Options for muons and hadrons
    EnergyLossParticleOptions heavy{
        0.2, 0.1 * units::millimeter, Energy{0.001}};
    //! Sample energy loss fluctuations
    bool fluctuations{false};
    //! Slowing down threshold for linearity assumption
    double linear_loss_limit{0.01};

    //! Whether the options are valid
    explicit operator bool() const
    {
        return light && heavy && linear_loss_limit > 0;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Multiple scattering options for a class of particles.
 */
struct MscParticleOptions
{
    //! Step limit algorithm
    MscStepLimitAlgorithm step_limit_algorithm{MscStepLimitAlgorithm::safety};
    //! Lateral displacement
    bool lateral_displacement{true};
    //! Range factor
    double range_factor{0.04};

    //! Whether the options are valid
    explicit operator bool() const
    {
        return step_limit_algorithm != MscStepLimitAlgorithm::size_
               && range_factor > 0 && range_factor < 1;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Multiple scattering options.
 */
struct MscOptions
{
    //! Options for electrons and positrons
    MscParticleOptions light;
    //! Options for muons and hadrons
    MscParticleOptions heavy{MscStepLimitAlgorithm::minimal, false, 0.2};
    //! Safety factor
    double safety_factor{0.6};
    //! Lambda limit [len]
    double lambda_limit{1 * units::millimeter};

    //! Whether the options are valid
    explicit operator bool() const
    {
        return light && heavy && safety_factor >= 0.1 && lambda_limit > 0;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Options for single and multiple Coulomb scattering.
 *
 * These are shared by the single Coulomb scattering and Wentzel VI multiple
 * scattering models.
 */
struct CoulombScatteringOptions
{
    //! Polar angle limit between single and multiple scattering [rad]
    double polar_angle_limit{constants::pi};
    //! Nuclear screening factor
    double screening_factor{1};
    //! Factor for dynamic computation of the angular limit
    double angle_limit_factor{1};
    //! Nuclear form factor model
    NuclearFormFactorType nuclear_form_factor{
        NuclearFormFactorType::exponential};

    //! Whether the options are valid
    explicit operator bool() const
    {
        return polar_angle_limit >= 0 && polar_angle_limit <= constants::pi
               && screening_factor > 0 && angle_limit_factor > 0
               && nuclear_form_factor != NuclearFormFactorType::size_;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Electromagnetic physics options.
 *
 * These correspond to the options in Geant4's \c G4EmParameters .
 */
struct EmPhysicsOptions
{
    //! Continuous energy loss
    EnergyLossOptions eloss;
    //! Multiple scattering
    MscOptions msc;
    //! Single and multiple Coulomb scattering
    CoulombScatteringOptions coulomb_scattering;

    //! LPM effect for bremsstrahlung and pair production
    bool enable_lpm{true};
    //! Integral cross section rejection
    bool use_integral_xs{true};
    //! Energy fraction for the maximum cross section in the integral approach
    double min_eprime_over_e{0.8};
    //! Kill secondaries below the production cut
    bool apply_cuts{false};
    //! Atomic relaxation (fluorescence and Auger emission)
    RelaxationSelection relaxation{RelaxationSelection::none};

    //! Interpolation of data loaded from external files
    Interpolation interpolation{};

    //! Whether the options are valid
    explicit operator bool() const
    {
        return eloss && msc && coulomb_scattering && min_eprime_over_e > 0
               && min_eprime_over_e < 1
               && relaxation != RelaxationSelection::size_;
    }
};

//---------------------------------------------------------------------------//
}  // namespace inp
}  // namespace celeritas
