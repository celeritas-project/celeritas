//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/LookupTableInteractor.hh
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>

#include "corecel/grid/UniformGrid.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/SoftEqual.hh"
#include "corecel/math/Turn.hh"
#include "corecel/random/distribution/GenerateCanonical.hh"
#include "celeritas/optical/CoreTrackView.hh"
#include "celeritas/optical/surface/SurfacePhysicsUtils.hh"

#include "DavisIncidentBin.hh"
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
 * (Roncali et al., 2017). The incidence angle range is divided into uniform
 * \em bins. Each bin has two \em lists of directions, one for reflected and
 * one for transmitted photons, and a direction is an azimuth and a polar angle
 * (both in turns). In the notation below, \f$ \mathbf{d} \f$ is
 * the unit incident direction, \f$ \mathbf{e} \f$ the unit polarization
 * (perpendicular to \f$ \mathbf{d} \f$ ), \f$ \mathbf{n} \f$ the unit surface
 * normal in global coordinates, pointing into the incident volume, and
 * primes mark the values after the interaction.
 *
 * The reflectivity step (see \c DavisGridReflectivityModel) has already chosen
 * between reflection and transmission, and the sampling is:
 *
 *  1. The incidence angle
 *     \f$ \theta = \arccos(-\mathbf{d} \cdot \mathbf{n}) \f$ selects the
 *     table bin \f$ i \f$ with \f$ \theta_i \le \theta < \theta_{i+1} \f$.
 *     An angle at or beyond the last grid point uses the last bin. A table
 *     with transmission lists takes the bin from \c davis_incident_bin ,
 *     the function of \c DavisGridReflectivityCalculator , so that the bin
 *     of the reflectivity and of the list are the same.
 *  2. If the reflectivity action is \c interact, the photon is reflected and
 *     the direction is sampled from the reflection list of the bin. If the
 *     action is \c refract, the photon is transmitted and the direction is
 *     sampled from the transmission list. A table without transmission data
 *     (for the Davis \c Detector finish, which detects photons that Geant4
 *     would transmit) absorbs a refracted photon.
 *  3. One direction is chosen from the list: with equal probability, or, if
 *     the list has direction weights \f$ w_k \f$, with probability
 *     \f$ w_k / \sum_j w_j \f$ by binary search of the cumulative
 *     distribution for the uniform number \f$ \xi \f$. The table must hold
 *     a direction in every reflection list (checked when the model is built)
 *     and in every transmission list a refracted photon can reach (asserted).
 *  4. With \f$ \mathbf{s} = \mathbf{n} \times \mathbf{d} \f$ normalized and
 *     \f$ \mathbf{t} = \mathbf{s} \times \mathbf{n} \f$, the new direction is
 *     \f$ \mathbf{d}' = \sin\epsilon\cos\alpha\,\mathbf{t}
 *     + \sin\epsilon\sin\alpha\,\mathbf{s} + \cos\epsilon\,\mathbf{n} \f$
 *     for azimuth \f$ \alpha \f$ and polar angle \f$ \epsilon \f$, with the
 *     sine and cosine calculated from the stored angle. At normal incidence
 *     \f$ \mathbf{n} \times \mathbf{d} \f$ vanishes, so
 *     \f$ \mathbf{s} \f$ is \f$ \mathbf{n} \times \mathbf{e} \f$ normalized
 *     and \f$ \mathbf{t} = \mathbf{e} \f$: the azimuth is measured from the
 *     polarization (\c FresnelCalculator uses \f$ \mathbf{e} \times
 *     \mathbf{n} \f$ ).
 *  5. The tables carry no polarization, so the polarization is moved with the
 *     direction and kept a unit vector perpendicular to \f$ \mathbf{d}' \f$ ,
 *     as the later steps require. For a reflected photon
 *     (\f$ \epsilon < \pi/2 \f$), \f$ \mathbf{e} \f$ is mirrored in the
 *     plane that maps \f$ \mathbf{d} \f$ onto \f$ \mathbf{d}' \f$ ,
 *     which is the polarization change of a specular reflection:
 *     \f$ \mathbf{e}' = -\mathbf{e}
 *     + 2 (\mathbf{e} \cdot \mathbf{f}) \mathbf{f} \f$ with
 *     \f$ \mathbf{f} \f$ the unit vector along
 *     \f$ \mathbf{d}' - \mathbf{d} \f$. For a transmitted photon, \f$
 *     \mathbf{e} \f$ is rotated with the direction about the axis
 *     \f$ \mathbf{d} \times \mathbf{d}' \f$ (parallel transport, the
 *     smallest rotation of \f$ \mathbf{d} \f$ onto \f$ \mathbf{d}' \f$ ):
 *     \f$ \mathbf{e}' = \mathbf{e} - \frac{\mathbf{e} \cdot
 *     \mathbf{d}'}{1 + \mathbf{d} \cdot \mathbf{d}'}
 *     (\mathbf{d} + \mathbf{d}') \f$. This is the identity for an
 *     undeflected photon and leaves the component perpendicular to the plane
 *     of \f$ \mathbf{d} \f$ and \f$ \mathbf{d}' \f$ unchanged. Both
 *     results are then made orthogonal to \f$ \mathbf{d}' \f$ and
 *     normalized, so that round-off in the incident polarization and in
 *     \f$ \mathbf{f} \f$ (inaccurate at grazing reflection, where
 *     \f$ \mathbf{d}' \approx \mathbf{d} \f$) does not accumulate.
 *  6. The result is a reflection if the reflectivity action is \c interact
 *     and a refraction otherwise. The polar angle of the sampled direction
 *     must agree: \f$ \epsilon < \pi/2 \f$ (the photon stays in the incident
 *     volume) for a reflection and above it for a refraction, which is
 *     asserted.
 *
 * The tables are read by bin with no interpolation.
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
 *
 * The LBNL tables use the weights of step 3; their differences from Geant4
 * are listed in \rstref{LBNL tables,optical_lbnl_properties} .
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
    // Construct from the table, reflectivity action, and track state
    inline CELER_FUNCTION LookupTableInteractor(DataRef const& data,
                                                LookupTableRecord const& table,
                                                ReflectivityAction action,
                                                Real3 const& direction,
                                                Real3 const& polarization,
                                                Real3 const& normal);

    // Sample the interaction
    template<class Engine>
    inline CELER_FUNCTION SurfaceInteraction operator()(Engine&) const;

    // Find the bin of a uniform incidence-angle grid that contains an angle
    static inline CELER_FUNCTION size_type find_incident_bin(
        UniformGrid const& grid, real_type theta);

  private:
    DataRef const& data_;
    LookupTableRecord const& table_;
    ReflectivityAction action_;
    Real3 const& dir_;
    Real3 const& pol_;
    Real3 const& normal_;

    // Sample the new direction and polarization from a list of directions
    template<class Engine>
    inline CELER_FUNCTION SurfaceInteraction sample_direction(
        LookupTableList const& list, bool reflected, Engine&) const;

    // Choose the index of a direction in a list
    template<class Engine>
    inline CELER_FUNCTION size_type sample_index(LookupTableList const& list,
                                                 Engine&) const;

    // Calculate the new direction from azimuth and polar angle (turns)
    inline CELER_FUNCTION Real3 calc_direction(real_type azimuth,
                                               real_type polar) const;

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
    CELER_ASSERT(sub_model_id < data.surfaces.size());

    LookupTableId const table_id = data.surfaces[sub_model_id];
    CELER_ASSERT(table_id < data.tables.size());

    auto rng = track.rng();
    auto const& dir = track.geometry().dir();
    auto const& pol = track.particle().polarization();
    auto const normal = s_phys.global_normal();
    return LookupTableInteractor{data,
                                 data.tables[table_id],
                                 s_phys.reflectivity_action(),
                                 dir,
                                 pol,
                                 normal}(rng);
}

//---------------------------------------------------------------------------//
/*!
 * Construct from the table, reflectivity action, and incident track state.
 *
 * The action must be \c interact or \c refract. The normal must be a unit
 * vector pointing into the incident volume.
 */
CELER_FUNCTION LookupTableInteractor::LookupTableInteractor(
    DataRef const& data,
    LookupTableRecord const& table,
    ReflectivityAction action,
    Real3 const& direction,
    Real3 const& polarization,
    Real3 const& normal)
    : data_(data)
    , table_(table)
    , action_(action)
    , dir_(direction)
    , pol_(polarization)
    , normal_(normal)
{
    CELER_EXPECT(table_);
    CELER_EXPECT(action_ == ReflectivityAction::interact
                 || action_ == ReflectivityAction::refract);
    CELER_EXPECT(is_soft_unit_vector(dir_));
    CELER_EXPECT(is_soft_unit_vector(normal_));
    CELER_EXPECT(is_entering_surface(dir_, normal_));
}

//---------------------------------------------------------------------------//
/*!
 * Find the bin of a uniform incidence-angle grid that contains an angle.
 *
 * Bin \em i is \f$ [\theta_i, \theta_{i+1}) \f$ , and an angle at or beyond
 * the last grid point is in the last bin. \c UniformGrid::find rounds: for an
 * angle just below a grid point (in single precision, an angle
 * of 1.57079625 against a last grid point of \f$ \pi/2 \f$ ) it can return
 * the index of that point, which is not a bin. Only angles below the start of
 * the last bin use \c find .
 */
CELER_FUNCTION size_type LookupTableInteractor::find_incident_bin(
    UniformGrid const& grid, real_type theta)
{
    CELER_EXPECT(theta >= 0);
    size_type const last_bin = grid.size() - 2;
    return theta < grid[last_bin] ? grid.find(theta) : last_bin;
}

//---------------------------------------------------------------------------//
/*!
 * Sample the interaction.
 */
template<class Engine>
CELER_FUNCTION SurfaceInteraction LookupTableInteractor::operator()(
    Engine& rng) const
{
    // Select the incidence angle bin
    real_type const cos_theta = -dot_product(dir_, normal_);
    UniformGrid const grid{table_.incident_polar};
    size_type bin;
    if (!table_.transmission.empty())
    {
        // The reflectivity is a Davis grid (checked at setup): use its bin
        // function so that the reflectivity and the table bins are equal
        bin = davis_incident_bin(cos_theta, grid.size() - 1);
    }
    else
    {
        real_type const theta
            = std::acos(clamp(cos_theta, real_type{0}, real_type{1}));
        bin = find_incident_bin(grid, theta);
    }

    if (action_ == ReflectivityAction::interact)
    {
        return this->sample_direction(
            data_.lists[table_.reflection][bin], true, rng);
    }

    if (table_.transmission.empty())
    {
        // No transmission data (detector finish)
        return SurfaceInteraction::from_absorption();
    }

    return this->sample_direction(
        data_.lists[table_.transmission][bin], false, rng);
}

//---------------------------------------------------------------------------//
/*!
 * Sample a direction from a list and calculate the new track state.
 *
 * The list must not be empty, and its directions must be reflected (polar
 * angle below a quarter turn) if \c reflected is true, transmitted otherwise.
 */
template<class Engine>
CELER_FUNCTION SurfaceInteraction LookupTableInteractor::sample_direction(
    LookupTableList const& list, bool reflected, Engine& rng) const
{
    CELER_EXPECT(!list.directions.empty());
    SurfaceInteraction result;

    size_type const index = this->sample_index(list, rng);
    LookupTableDirection const& sampled
        = data_.directions[list.directions][index];
    real_type const azimuth = sampled[0];
    real_type const polar = sampled[1];

    Real3 const new_dir = this->calc_direction(azimuth, polar);
    CELER_ASSERT(reflected == (polar < real_type{0.25}));

    result.action = reflected ? SurfaceInteraction::Action::reflected
                              : SurfaceInteraction::Action::refracted;
    result.direction = new_dir;
    result.polarization = reflected ? this->reflect_polarization(new_dir)
                                    : this->rotate_polarization(new_dir);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Choose the index of a direction in a list.
 *
 * The index is uniform unless the list has a cumulative distribution: then it
 * is the first entry that is greater than the uniform sample, so that entry
 * \em k has probability \f$ \mathrm{cdf}_k - \mathrm{cdf}_{k-1} \f$ .
 */
template<class Engine>
CELER_FUNCTION size_type LookupTableInteractor::sample_index(
    LookupTableList const& list, Engine& rng) const
{
    size_type const size = list.directions.size();
    real_type const xi = generate_canonical(rng);
    auto const cdf = data_.reals[list.cdf];
    if (!cdf.empty())
    {
        CELER_ASSERT(cdf.size() == size);
        auto const iter = upper_bound(cdf.begin(), cdf.end(), xi);
        return min<size_type>(static_cast<size_type>(iter - cdf.begin()),
                              size - 1);
    }
    return min<size_type>(static_cast<size_type>(xi * size), size - 1);
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the new direction from azimuth and polar angle (turns).
 *
 * The local frame has \em s as the in-plane perpendicular direction.
 */
CELER_FUNCTION Real3 LookupTableInteractor::calc_direction(
    real_type azimuth, real_type polar) const
{
    Real3 s = cross_product(normal_, dir_);
    if (norm(s) < sqrt_tol<real_type>)
    {
        // Normal incidence: the polarization is perpendicular to the
        // direction, and so to the normal
        s = cross_product(normal_, pol_);
        CELER_ASSERT(norm(s) > real_type{0.5});
    }
    s = make_unit_vector(s);
    Real3 const t = cross_product(s, normal_);

    // The sine and cosine come from the angle, not the other way around:
    // the cosine of an angle near the normal is one to within rounding
    real_type sin_polar, cos_polar;
    sincos(Turn{polar}, &sin_polar, &cos_polar);
    real_type sin_az, cos_az;
    sincos(Turn{azimuth}, &sin_az, &cos_az);

    Real3 new_dir;
    for (size_type i = 0; i < 3; ++i)
    {
        new_dir[i] = sin_polar * cos_az * t[i] + sin_polar * sin_az * s[i]
                     + cos_polar * normal_[i];
    }
    return make_unit_vector(new_dir);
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
    Real3 const diff = new_dir - dir_;
    real_type const diff_norm = norm(diff);
    CELER_ASSERT(diff_norm > 0);
    Real3 const f = diff / diff_norm;
    // Mirror image of the polarization in the plane perpendicular to f
    Real3 const result = -geometric_reflected_from(pol_, f);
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
    Real3 result;
    for (size_type i = 0; i < 3; ++i)
    {
        result[i] = pol_[i] - coeff * (dir_[i] + new_dir[i]);
    }
    return make_unit_vector(make_orthogonal(result, new_dir));
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
