//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/DavisGridReflectivityExecutor.hh
//! \sa test/celeritas/optical/DavisGridReflectivityModel.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>

#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/Turn.hh"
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
 * The incidence angle \f$ \theta \f$ from zero to \f$ \pi/2 \f$ is divided
 * into \em N uniform bins \f$ [\theta_i, \theta_{i+1}) \f$ and the
 * reflectivity is the constant \f$ R_i \f$ in each bin, with no
 * interpolation. The calculator takes the cosine of the angle without
 * clamping: a cosine of one or more (head-on) uses the first bin, and a
 * cosine of zero or less (grazing) uses the last bin. This is the lookup of
 * Geant4's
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

    // Calculate the reflection probability at an incidence angle cosine
    inline CELER_FUNCTION real_type operator()(real_type cos_theta) const;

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
 * probability \f$ R_i \f$ of the calculator the step selects
 * \c ReflectivityAction::interact, otherwise \c ReflectivityAction::refract.
 * A later interaction model uses the choice: it reflects the photon after
 * \c interact and transmits it after \c refract. The step itself neither
 * reflects nor transmits, and no photon is absorbed. The result does not
 * depend on photon energy.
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
 * Calculate the reflection probability at the cosine of an incidence angle.
 *
 * The cosine is not clamped by the caller: one or more is the first bin, zero
 * or less is the last bin.
 */
CELER_FUNCTION real_type DavisGridReflectivityCalculator::operator()(
    real_type cos_theta) const
{
    auto const refl = data_.reals[record_.reflectivity];
    size_type const last_bin = refl.size() - 1;

    size_type bin;
    if (cos_theta >= 1)
    {
        bin = 0;
    }
    else if (cos_theta <= 0)
    {
        bin = last_bin;
    }
    else
    {
        // Bins span a quarter turn. In single precision the quotient can round
        // up to the number of bins just below the last edge, so cap the index
        real_type const theta = std::acos(cos_theta);
        real_type const quotient = theta * static_cast<real_type>(refl.size())
                                   / native_value_from(Turn_t<real_type>{0.25});
        bin = min(static_cast<size_type>(quotient), last_bin);
    }
    real_type const result = refl[bin];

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

    // Cosine of the incidence angle from the normal pointing into the incident
    // volume
    real_type const cos_theta
        = -dot_product(track.geometry().dir(), s_phys.global_normal());

    auto rng = track.rng();
    real_type const reflectivity
        = DavisGridReflectivityCalculator{data, sub_model_id}(cos_theta);
    return BernoulliDistribution{reflectivity}(rng)
               ? ReflectivityAction::interact
               : ReflectivityAction::refract;
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
