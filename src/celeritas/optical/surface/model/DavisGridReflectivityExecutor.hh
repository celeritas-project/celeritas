//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/DavisGridReflectivityExecutor.hh
//! \sa test/celeritas/optical/DavisGridReflectivityModel.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>

#include "corecel/grid/UniformGrid.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/random/distribution/BernoulliDistribution.hh"
#include "celeritas/optical/CoreTrackView.hh"

#include "DavisGridReflectivityData.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Look up the reflection probability for an incidence angle.
 *
 * The incidence angle \f$ \theta \f$ is divided into uniform bins
 * \f$ [\theta_i, \theta_{i+1}) \f$ and the reflectivity is the constant
 * \f$ R_i \f$ in each bin, with no interpolation. An angle at or above the
 * last grid point uses the last bin. This is the lookup of Geant4's
 * \c G4OpBoundaryProcess::DielectricLUTDAVIS, which truncates the angle in
 * degrees to an integer and caps it at 89.
 */
class DavisGridReflectivityCalculator
{
  public:
    //!@{
    //! \name Type aliases
    using DataRef = NativeCRef<DavisGridReflectivityData>;
    //!@}

  public:
    // Construct from data and surface
    explicit inline CELER_FUNCTION DavisGridReflectivityCalculator(
        DataRef const&, SubModelId);

    // Calculate the reflection probability at an incidence angle [rad]
    inline CELER_FUNCTION real_type operator()(real_type theta) const;

  private:
    DataRef const& data_;
    DavisGridReflectivityRecord const& record_;
};

//---------------------------------------------------------------------------//
/*!
 * Choose between reflection and transmission by incidence angle.
 *
 * The incidence angle \f$ \theta \f$ is that between the photon direction and
 * the global surface normal pointing into the incident volume. With the
 * probability \f$ R_i \f$ of the calculator the track continues to the
 * interaction model (\c ReflectivityAction::interact) which reflects it,
 * otherwise (\c ReflectivityAction::refract) it continues to the interaction
 * model which transmits it. No photon is absorbed here, and the result does
 * not depend on wavelength.
 */
struct DavisGridReflectivityExecutor
{
    NativeCRef<DavisGridReflectivityData> data;

    //! Apply Davis grid reflectivity executor
    inline CELER_FUNCTION ReflectivityAction operator()(
        CoreTrackView const& track) const;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct from data and surface.
 */
CELER_FUNCTION DavisGridReflectivityCalculator::DavisGridReflectivityCalculator(
    DataRef const& data, SubModelId surface)
    : data_(data), record_(data.surfaces[surface])
{
    CELER_EXPECT(record_);
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the reflection probability at an incidence angle [rad].
 */
CELER_FUNCTION real_type DavisGridReflectivityCalculator::operator()(
    real_type theta) const
{
    CELER_EXPECT(theta >= 0);
    UniformGrid const grid{record_.incident_polar};
    // Find is valid only below the start of the last bin: its result can
    // round up to the last grid point when theta is just below it
    size_type const last_bin = grid.size() - 2;
    size_type const bin = theta < grid[last_bin] ? grid.find(theta) : last_bin;
    real_type const result = data_.reals[record_.reflectivity][bin];

    // Values are probabilities and should be in [0,1]
    CELER_ENSURE(0 <= result && result <= 1);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Apply the executor to a track.
 */
CELER_FUNCTION ReflectivityAction DavisGridReflectivityExecutor::operator()(
    CoreTrackView const& track) const
{
    auto s_phys = track.surface_physics();
    auto sub_model_id
        = s_phys.interface(SurfacePhysicsOrder::reflectivity).internal_surface_id();

    // Incidence angle from the normal pointing into the incident volume
    real_type const cos_theta
        = clamp(-dot_product(track.geometry().dir(), s_phys.global_normal()),
                real_type{0},
                real_type{1});
    real_type const theta = std::acos(cos_theta);

    auto rng = track.rng();
    real_type const reflectivity
        = DavisGridReflectivityCalculator{data, sub_model_id}(theta);
    return BernoulliDistribution{reflectivity}(rng)
               ? ReflectivityAction::interact
               : ReflectivityAction::refract;
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
