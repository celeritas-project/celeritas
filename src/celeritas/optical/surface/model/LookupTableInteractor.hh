//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/LookupTableInteractor.hh
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>

#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/SoftEqual.hh"
#include "corecel/math/Turn.hh"
#include "corecel/random/distribution/BernoulliDistribution.hh"
#include "corecel/random/distribution/GenerateCanonical.hh"
#include "celeritas/optical/CoreTrackView.hh"
#include "celeritas/optical/surface/SurfacePhysicsUtils.hh"

#include "IncidentAngularBin.hh"
#include "LookupTableInteractionData.hh"
#include "SurfaceInteraction.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Sample the look-up-table interaction of a photon on a surface.
 *
 * A look-up table (see \c inp::SurfaceLookupTable) replaces the analytic
 * optical surface models with tabulated data, such as Geant4's Davis tables
 * \citep{roncali-integratedmodel-2017,
 * https://doi.org/10.1088/1361-6560/aa6ca5}. The incidence angle range is
 * divided into uniform
 * <em>incident angular bins</em>. Each bin has a reflectivity and two sets of
 * exiting directions, one for reflected and one for transmitted photons, and a
 * direction is an azimuth and a polar angle (both in turns). In the notation
 * below, \f$ \mathbf{d} \f$ is the unit incident direction, \f$ \mathbf{e}
 * \f$ the unit polarization (perpendicular to \f$ \mathbf{d} \f$ ),
 * \f$ \mathbf{n} \f$ the unit surface normal in global coordinates, pointing
 * into the incident volume, and primes mark the values after the interaction.
 *
 * The sampling is:
 *
 *  1. The cosine of the incidence angle, \f$ -\mathbf{d} \cdot \mathbf{n}
 *     \f$, selects the incident angular bin \f$ i \f$ (see \c
 *     find_incident_angular_bin).
 *  2. The photon is reflected with the probability \f$ R_i \f$ of the bin,
 *     and otherwise transmitted. A table without transmission data (the Davis
 *     \c Detector finish) absorbs a photon that is not reflected.
 *  3. One of the reflected or transmitted directions of the bin is chosen
 *     uniformly. The model checks when it is built that every bin has a
 *     reflected direction, and a transmitted direction unless \f$ R_i = 1
 *     \f$ or the table has no transmission data.
 *  4. With the axes named as in \c FresnelCalculator ,
 *     \f$ \mathbf{p} \f$ along \f$ \mathbf{n} \times \mathbf{d} \f$ and
 *     \f$ \mathbf{s} = \mathbf{p} \times \mathbf{n} \f$, the new direction is
 *     \f$ \mathbf{d}' = \sin\epsilon\cos\alpha\,\mathbf{s}
 *     + \sin\epsilon\sin\alpha\,\mathbf{p} + \cos\epsilon\,\mathbf{n} \f$
 *     for azimuth \f$ \alpha \f$ and polar angle \f$ \epsilon \f$.
 *     At normal incidence the azimuth origin is arbitrary:
 *     \f$ \mathbf{s} = \mathbf{e} \f$.
 *  5. The tables carry no polarization. A reflection mirrors it as a specular
 *     reflection does, \f$ \mathbf{e}' = -\mathbf{e}
 *     + 2 (\mathbf{e} \cdot \mathbf{f}) \mathbf{f} \f$ with
 *     \f$ \mathbf{f} \f$ the unit vector along
 *     \f$ \mathbf{d}' - \mathbf{d} \f$. A transmission rotates it with the
 *     direction (parallel transport), \f$ \mathbf{e}' = \mathbf{e}
 *     - \frac{\mathbf{e} \cdot \mathbf{d}'}{1 + \mathbf{d} \cdot \mathbf{d}'}
 *     (\mathbf{d} + \mathbf{d}') \f$. The result is made orthogonal to
 *     \f$ \mathbf{d}' \f$ and normalized to remove round-off. It is not just
 *     projected perpendicular to \f$ \mathbf{d}' \f$, as in the Mie and
 *     Rayleigh interactors, because that projection vanishes when
 *     \f$ \mathbf{e} \f$ is along \f$ \mathbf{d}' \f$.
 *  6. The polar angle must agree with the choice (\f$ \epsilon < \pi/2 \f$
 *     for a reflection, above it for a refraction), which is asserted.
 *
 * The tables are read by bin with no interpolation. One random number chooses
 * between reflection and transmission, and then, unless the photon is
 * absorbed, a second chooses the direction.
 *
 * The reflectivity step of a surface with a table must be the
 * \c AlwaysInteractReflectivityModel , so that no other step has absorbed or
 * transmitted the photon.
 *
 * Differences from Geant4 11.4.3 for tables imported from Davis data:
 *  - Polarization: Geant4 leaves the polarization of a reflected photon
 *    unchanged (its code notes "needs revision"), so the polarization need
 *    not be perpendicular to the new direction, and mirrors that of a
 *    transmitted photon. Here the polarization of a reflected photon is
 *    mirrored, and that of a transmitted photon is rotated with the
 *    direction, so that the polarization stays perpendicular to the new
 *    direction (see step 5).
 *  - Geant4 redraws a direction until the pair is not a placeholder (a
 *    (0, 0) padding pair, or a transmitted pair on the surface plane). The
 *    import removes placeholders, so no redrawing is needed.
 *  - Below one degree of incidence the table is used, where Geant4 sends the
 *    photon straight back or straight through (or absorbs it if
 *    \c EFFICIENCY is above zero).
 *  - A \c Detector table absorbs a photon that is not reflected, where Geant4
 *    with zero \c EFFICIENCY does not leave its loop over the empty
 *    transmitted directions.
 *
 * The result is used by \c SurfaceInteractionApplier to update the track.
 */
class LookupTableInteractor
{
  public:
    //!@{
    //! \name Type aliases
    using DataRef = NativeCRef<LookupTableInteractionData>;
    //!@}

    struct Executor
    {
        DataRef data;

        // Build and sample the interactor for a track
        inline CELER_FUNCTION SurfaceInteraction operator()(
            CoreTrackView const&) const;
    };

  public:
    // Construct from the table and track state
    inline CELER_FUNCTION LookupTableInteractor(DataRef const& data,
                                                LookupTableRecord const& table,
                                                Real3 const& direction,
                                                Real3 const& polarization,
                                                Real3 const& normal);

    // Sample the interaction
    template<class Engine>
    inline CELER_FUNCTION SurfaceInteraction operator()(Engine&) const;

  private:
    DataRef const& data_;
    LookupTableRecord const& table_;
    Real3 const& dir_;
    Real3 const& pol_;
    Real3 const& normal_;

    // Sample the new direction and polarization from a bin of directions
    template<class Engine>
    inline CELER_FUNCTION SurfaceInteraction sample_direction(
        LookupTableBin const& bin,
        SurfaceInteraction::Action action,
        Engine&) const;

    // Calculate the new direction from azimuth and polar angle
    inline CELER_FUNCTION Real3 calc_direction(RealTurn azimuth,
                                               RealTurn polar) const;

    // Mirror the polarization for a reflected photon
    inline CELER_FUNCTION Real3 reflect_polarization(
        Real3 const& new_dir) const;

    // Rotate the polarization with the direction for a transmitted photon
    inline CELER_FUNCTION Real3 rotate_polarization(Real3 const& new_dir) const;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Create an interactor and sample it for the given track.
 */
CELER_FUNCTION SurfaceInteraction LookupTableInteractor::Executor::operator()(
    CoreTrackView const& track) const
{
    auto s_phys = track.surface_physics();
    auto sub_model_id
        = s_phys.interface(SurfacePhysicsOrder::interaction).internal_surface_id();
    CELER_ASSERT(sub_model_id < data.table_ids.size());

    LookupTableId const table_id = data.table_ids[sub_model_id];
    CELER_ASSERT(table_id < data.tables.size());

    // The photon reaches the interaction only if the reflectivity step passed
    // it on
    CELER_ASSERT(s_phys.reflectivity_action() == ReflectivityAction::interact);

    auto rng = track.rng();
    auto const& dir = track.geometry().dir();
    auto const& pol = track.particle().polarization();
    auto const normal = s_phys.global_normal();
    return LookupTableInteractor{
        data, data.tables[table_id], dir, pol, normal}(rng);
}

//---------------------------------------------------------------------------//
/*!
 * Construct from the table and incident track state.
 *
 * The normal must be a unit vector pointing into the incident volume.
 */
CELER_FUNCTION LookupTableInteractor::LookupTableInteractor(
    DataRef const& data,
    LookupTableRecord const& table,
    Real3 const& direction,
    Real3 const& polarization,
    Real3 const& normal)
    : data_(data)
    , table_(table)
    , dir_(direction)
    , pol_(polarization)
    , normal_(normal)
{
    CELER_EXPECT(table_);
    CELER_EXPECT(is_soft_unit_vector(dir_));
    CELER_EXPECT(is_soft_unit_vector(normal_));
    CELER_EXPECT(is_entering_surface(dir_, normal_));
}

//---------------------------------------------------------------------------//
/*!
 * Sample the interaction.
 */
template<class Engine>
CELER_FUNCTION SurfaceInteraction LookupTableInteractor::operator()(
    Engine& rng) const
{
    size_type const bin = find_incident_angular_bin(
        -dot_product(dir_, normal_), table_.reflection.size());

    real_type const reflectivity = data_.reals[table_.reflectivity][bin];
    if (BernoulliDistribution{reflectivity}(rng))
    {
        return this->sample_direction(data_.bins[table_.reflection][bin],
                                      SurfaceInteraction::Action::reflected,
                                      rng);
    }

    if (table_.transmission.empty())
    {
        // No transmission data (detector finish)
        return SurfaceInteraction::from_absorption();
    }

    return this->sample_direction(data_.bins[table_.transmission][bin],
                                  SurfaceInteraction::Action::refracted,
                                  rng);
}

//---------------------------------------------------------------------------//
/*!
 * Sample a direction from a bin and calculate the new track state.
 *
 * The bin must not be empty. The action must be \c reflected or \c refracted ,
 * and the directions of the bin must agree with it: a polar angle below a
 * quarter turn if reflected, above it if refracted.
 */
template<class Engine>
CELER_FUNCTION SurfaceInteraction LookupTableInteractor::sample_direction(
    LookupTableBin const& bin,
    SurfaceInteraction::Action action,
    Engine& rng) const
{
    CELER_EXPECT(!bin.empty());
    CELER_EXPECT(action == SurfaceInteraction::Action::reflected
                 || action == SurfaceInteraction::Action::refracted);
    bool const reflected = action == SurfaceInteraction::Action::reflected;

    // Choose a direction uniformly
    size_type const num_dirs = bin.size();
    size_type index = min<size_type>(
        static_cast<size_type>(generate_canonical(rng) * num_dirs),
        num_dirs - 1);
    LookupTableDirection const& sampled = data_.directions[bin][index];

    SurfaceInteraction result;
    result.action = action;
    result.direction = this->calc_direction(sampled.azimuth, sampled.polar);
    CELER_ASSERT(reflected == (sampled.polar < Turn_t<float>{0.25f}));
    result.polarization = reflected
                              ? this->reflect_polarization(result.direction)
                              : this->rotate_polarization(result.direction);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the new direction from azimuth and polar angle.
 *
 * The axes are named as in \c FresnelCalculator : \em s is the incident
 * direction's component in the surface plane and \em p is normal to the plane
 * of incidence.
 */
CELER_FUNCTION Real3 LookupTableInteractor::calc_direction(
    RealTurn azimuth, RealTurn polar) const
{
    Real3 p_axis = cross_product(normal_, dir_);
    if (norm(p_axis) < sqrt_tol<real_type>)
    {
        // Normal incidence: the polarization is perpendicular to the
        // direction, and so to the normal
        p_axis = cross_product(normal_, pol_);
        CELER_ASSERT(norm(p_axis) > real_type{0.5});
    }
    p_axis = make_unit_vector(p_axis);
    Real3 const s_axis = cross_product(p_axis, normal_);

    // The sine and cosine come from the angle, not the other way around:
    // the cosine of an angle near the normal is one to within rounding
    real_type sin_polar, cos_polar;
    sincos(polar, &sin_polar, &cos_polar);
    real_type sin_az, cos_az;
    sincos(azimuth, &sin_az, &cos_az);

    return make_unit_vector(sin_polar * cos_az * s_axis
                            + sin_polar * sin_az * p_axis
                            + cos_polar * normal_);
}

//---------------------------------------------------------------------------//
/*!
 * Mirror the polarization in the plane that maps the old direction onto the
 * new one.
 */
CELER_FUNCTION Real3 LookupTableInteractor::reflect_polarization(
    Real3 const& new_dir) const
{
    // The new direction points away from the surface and the old one into it,
    // so the two differ
    Real3 const mirror_normal = make_unit_vector(new_dir - dir_);
    // Mirror image of the polarization in the plane of that normal
    Real3 const result = -geometric_reflected_from(pol_, mirror_normal);
    return make_unit_vector(make_orthogonal(result, new_dir));
}

//---------------------------------------------------------------------------//
/*!
 * Rotate the polarization with the direction (parallel transport).
 *
 * The rotation about \f$ \mathbf{d} \times \mathbf{d}' \f$ is singular if
 * the new direction is opposite the old one, which is impossible for a
 * transmitted photon unless both are tangent to the surface. In that case the
 * polarization is kept and made orthogonal to the new direction.
 */
CELER_FUNCTION Real3 LookupTableInteractor::rotate_polarization(
    Real3 const& new_dir) const
{
    real_type const denom = 1 + dot_product(dir_, new_dir);
    if (denom < sqrt_tol<real_type>)
    {
        return make_unit_vector(make_orthogonal(pol_, new_dir));
    }
    real_type const coeff = dot_product(pol_, new_dir) / denom;
    Real3 const result = pol_ - coeff * (dir_ + new_dir);
    return make_unit_vector(make_orthogonal(result, new_dir));
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
