//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/LookupTableInteractor.hh
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>

#include "corecel/grid/NonuniformGrid.hh"
#include "corecel/grid/UniformGrid.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/SoftEqual.hh"
#include "corecel/math/Turn.hh"
#include "corecel/random/distribution/BernoulliDistribution.hh"
#include "corecel/random/distribution/GenerateCanonical.hh"
#include "celeritas/grid/NonuniformGridCalculator.hh"
#include "celeritas/optical/CoreTrackView.hh"
#include "celeritas/optical/surface/SurfacePhysicsUtils.hh"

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
 * bins, and each bin has a reflectivity and a list of
 * directions (azimuth turn, cosine of the polar angle) for reflected and for
 * transmitted photons. The
 * sampling is:
 *
 *  1. The incidence angle
 *     \f$ \theta = \arccos(-\mathbf{d} \cdot \mathbf{n}) \f$ selects the
 *     table bin \f$ i \f$ with \f$ \theta_i \le \theta < \theta_{i+1} \f$.
 *     An angle at or beyond the last grid point uses the last bin. The \e
 * global normal \f$ \mathbf{n} \f$ points into the incident volume.
 *  2. The photon is reflected if \f$ \xi \le R_i \f$ for uniform \f$ \xi \f$.
 *  3. Otherwise, if the efficiency evaluated at the photon energy is greater
 *     than zero or the table has no transmission data, the photon is
 *     absorbed. An absorbed photon is "detected" with probability equal to
 *     the efficiency, and a detected photon is passed on as a transmission
 *     through the surface without change (as in \c GridReflectivityModel);
 *     an undetected photon is killed. If neither condition holds, the photon
 *     is transmitted.
 *  4. One direction is chosen from the reflection or transmission entry: with
 *     equal probability, or, if the entry has direction weights \f$ w_k \f$,
 *     with probability \f$ w_k / \sum_j w_j \f$ by binary search of the
 *     cumulative distribution for the uniform number \f$ \xi \f$. An entry
 *     without directions leaves the photon on its line: the
 *     direction is reversed on reflection, and direction and polarization are
 *     unchanged on transmission.
 *  5. With \f$ \mathbf{s} = \mathbf{n} \times \mathbf{d} \f$ normalized (any
 *     unit vector perpendicular to \f$ \mathbf{n} \f$ at normal incidence) and
 *     \f$ \mathbf{t} = \mathbf{s} \times \mathbf{n} \f$, the new direction is
 *     \f$ \mathbf{d}' = \sin\epsilon\cos\alpha\,\mathbf{t}
 *     + \sin\epsilon\sin\alpha\,\mathbf{s} + \cos\epsilon\,\mathbf{n} \f$
 *     for azimuth \f$ \alpha \f$ and polar angle \f$ \epsilon \f$, with
 *     \f$ \sin\epsilon = \sqrt{1 - \cos^2\epsilon} \f$.
 *  6. For a reflected photon (\f$ \cos\epsilon > 0 \f$), the polarization
 *     is mirrored in the plane that maps \f$ \mathbf{d} \f$ onto
 *     \f$ \mathbf{d}' \f$: \f$ \mathbf{e}' = -\mathbf{e}
 *     + 2 (\mathbf{e} \cdot \mathbf{f}) \mathbf{f} \f$ with
 *     \f$ \mathbf{f} \f$ the unit vector along
 *     \f$ \mathbf{d}' - \mathbf{d} \f$. For a transmitted photon, the
 *     polarization is rotated with the direction about the axis
 *     \f$ \mathbf{d} \times \mathbf{d}' \f$ (parallel transport):
 *     \f$ \mathbf{e}' = \mathbf{e} - \frac{\mathbf{e} \cdot
 *     \mathbf{d}'}{1 + \mathbf{d} \cdot \mathbf{d}'}
 *     (\mathbf{d} + \mathbf{d}') \f$. This is the identity for an
 *     undeflected photon and leaves the component perpendicular to the plane
 *     of \f$ \mathbf{d} \f$ and \f$ \mathbf{d}' \f$ unchanged. Both
 *     results are then made orthogonal to \f$ \mathbf{d}' \f$ and
 *     normalized, so that round-off in the incident polarization and in
 *     \f$ \mathbf{f} \f$ (inaccurate at grazing reflection, where
 *     \f$ \mathbf{d}' \approx \mathbf{d} \f$) does not accumulate.
 *  7. The result is a reflection if \f$ \cos\epsilon > 0 \f$ (the photon
 *     stays in the incident volume) and a refraction otherwise.
 *
 * Reflectivity and transmittance properties of the surface are not used, and
 * the tables are read by bin with no interpolation. The tables carry no
 * polarization information.
 *
 * Differences from Geant4 11.4.3 for tables imported from Davis data:
 *  - The reflected polarization is mirrored rather than left unchanged, and
 *    the transmitted polarization is rotated with the direction (Geant4
 *    mirrors the polarization for transmission as well).
 *  - A detected photon continues as a transmission through the surface,
 *    following the convention of \c GridReflectivityModel, where Geant4 kills
 *    the photon at the surface.
 *  - A detector finish with zero efficiency absorbs the photon (Geant4 loops
 *    forever).
 *  - Placeholder blocks and (0, 0) padding are removed on import, so no
 *    rejection loop is needed.
 *
 * The LBNL tables (see \c LbnlTableBuilder ) use the weights of step 4 and
 * their differences from Geant4 are listed there.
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
    // Construct from the table, efficiency, and track state
    inline CELER_FUNCTION LookupTableInteractor(DataRef const& data,
                                                LookupTableRecord const& table,
                                                real_type efficiency,
                                                Real3 const& direction,
                                                Real3 const& polarization,
                                                Real3 const& normal);

    // Sample the interaction
    template<class Engine>
    inline CELER_FUNCTION SurfaceInteraction operator()(Engine&) const;

  private:
    DataRef const& data_;
    LookupTableRecord const& table_;
    real_type efficiency_;
    Real3 const& dir_;
    Real3 const& pol_;
    Real3 const& normal_;

    using BlockId = ItemId<ItemRange<LookupTableDirection>>;

    // Sample the new direction and polarization from a block of directions
    template<class Engine>
    inline CELER_FUNCTION SurfaceInteraction sample_direction(
        BlockId block, SurfaceInteraction::Action empty_action, Engine&) const;

    // Choose the index of a direction in a block
    template<class Engine>
    inline CELER_FUNCTION size_type sample_index(
        BlockId block, size_type size, Engine&) const;

    // Calculate the new direction from azimuth turn and polar cosine
    inline CELER_FUNCTION Real3 calc_direction(real_type azimuth,
                                               real_type cos_polar) const;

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

    LookupTableSurfaceRecord const& surface = data.surfaces[sub_model_id];
    CELER_ASSERT(surface.table < data.tables.size());

    real_type efficiency{0};
    if (surface.efficiency)
    {
        efficiency = NonuniformGridCalculator{surface.efficiency, data.reals}(
            value_as<units::MevEnergy>(track.particle().energy()));
    }

    auto rng = track.rng();
    auto const& dir = track.geometry().dir();
    auto const& pol = track.particle().polarization();
    auto const normal = s_phys.global_normal();
    return LookupTableInteractor{
        data, data.tables[surface.table], efficiency, dir, pol, normal}(rng);
}

//---------------------------------------------------------------------------//
/*!
 * Construct from the table, efficiency, and incident track state.
 *
 * The normal must be a unit vector pointing into the incident volume.
 */
CELER_FUNCTION LookupTableInteractor::LookupTableInteractor(
    DataRef const& data,
    LookupTableRecord const& table,
    real_type efficiency,
    Real3 const& direction,
    Real3 const& polarization,
    Real3 const& normal)
    : data_(data)
    , table_(table)
    , efficiency_(efficiency)
    , dir_(direction)
    , pol_(polarization)
    , normal_(normal)
{
    CELER_EXPECT(table_);
    CELER_EXPECT(0 <= efficiency_ && efficiency_ <= 1);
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
    // Select the incidence angle bin
    real_type const theta = std::acos(
        clamp(-dot_product(dir_, normal_), real_type{0}, real_type{1}));
    UniformGrid const grid{table_.incident_polar};
    size_type const bin = theta < grid.back() ? grid.find(theta)
                                              : grid.size() - 2;

    // Sample reflection
    real_type reflectivity = data_.reals[table_.reflectivity][bin];
    if (generate_canonical(rng) <= reflectivity)
    {
        return this->sample_direction(table_.reflection[bin],
                                      SurfaceInteraction::Action::reflected,
                                      rng);
    }

    if (efficiency_ > 0 || table_.transmission.empty())
    {
        // Absorbed, with the possibility of detection
        if (efficiency_ > 0 && BernoulliDistribution{efficiency_}(rng))
        {
            return SurfaceInteraction::from_transmission();
        }
        return SurfaceInteraction::from_absorption();
    }

    return this->sample_direction(
        table_.transmission[bin], SurfaceInteraction::Action::refracted, rng);
}

//---------------------------------------------------------------------------//
/*!
 * Sample a direction from a block and calculate the new track state.
 *
 * An empty block leaves the photon on its line with the given action: the
 * direction is reversed if the action is a reflection.
 */
template<class Engine>
CELER_FUNCTION SurfaceInteraction LookupTableInteractor::sample_direction(
    BlockId block_id, SurfaceInteraction::Action empty_action, Engine& rng) const
{
    ItemRange<LookupTableDirection> const block = data_.blocks[block_id];
    SurfaceInteraction result;
    if (block.empty())
    {
        result.action = empty_action;
        result.direction
            = empty_action == SurfaceInteraction::Action::reflected ? -dir_
                                                                    : dir_;
        result.polarization = pol_;
        return result;
    }

    size_type const index = this->sample_index(block_id, block.size(), rng);
    LookupTableDirection const& sampled = data_.directions[block][index];
    real_type const azimuth = sampled[0];
    real_type const cos_polar = sampled[1];

    Real3 const new_dir = this->calc_direction(azimuth, cos_polar);
    bool const is_reflected = cos_polar > 0;

    result.action = is_reflected ? SurfaceInteraction::Action::reflected
                                 : SurfaceInteraction::Action::refracted;
    result.direction = new_dir;
    result.polarization = is_reflected ? this->reflect_polarization(new_dir)
                                       : this->rotate_polarization(new_dir);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Choose the index of a direction from a block of the given size.
 *
 * The index is uniform unless the block has a cumulative distribution: then it
 * is the first entry that is greater than the uniform sample, so that entry
 * \em k has probability \f$ \mathrm{cdf}_k - \mathrm{cdf}_{k-1} \f$ .
 */
template<class Engine>
CELER_FUNCTION size_type LookupTableInteractor::sample_index(
    BlockId block, size_type size, Engine& rng) const
{
    real_type const xi = generate_canonical(rng);
    if (!data_.block_cdfs.empty())
    {
        auto const cdf_range
            = data_.block_cdfs[ItemId<ItemRange<real_type>>{block.get()}];
        auto const cdf = data_.reals[cdf_range];
        if (!cdf.empty())
        {
            CELER_ASSERT(cdf.size() == size);
            auto const iter = upper_bound(cdf.begin(), cdf.end(), xi);
            return min<size_type>(static_cast<size_type>(iter - cdf.begin()),
                                  size - 1);
        }
    }
    return min<size_type>(static_cast<size_type>(xi * size), size - 1);
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the new direction from azimuth (turns) and polar cosine.
 *
 * The local frame has \em s as the in-plane perpendicular direction.
 */
CELER_FUNCTION Real3 LookupTableInteractor::calc_direction(
    real_type azimuth, real_type cos_polar) const
{
    Real3 s = cross_product(normal_, dir_);
    if (norm(s) < sqrt_tol<real_type>)
    {
        // Normal incidence: any unit vector perpendicular to the normal
        size_type axis = 0;
        for (size_type i = 1; i < 3; ++i)
        {
            if (std::fabs(normal_[i]) < std::fabs(normal_[axis]))
            {
                axis = i;
            }
        }
        Real3 unit{0, 0, 0};
        unit[axis] = 1;
        s = cross_product(normal_, unit);
    }
    s = make_unit_vector(s);
    Real3 const t = cross_product(s, normal_);

    real_type const sin_polar
        = std::sqrt(max<real_type>(1 - ipow<2>(cos_polar), 0));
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
    Real3 const diff = new_dir - dir_;
    real_type const diff_norm = norm(diff);
    if (diff_norm == 0)
    {
        return pol_;
    }
    Real3 const f = diff / diff_norm;
    real_type const e_dot_f = dot_product(pol_, f);
    Real3 result;
    for (size_type i = 0; i < 3; ++i)
    {
        result[i] = -pol_[i] + 2 * e_dot_f * f[i];
    }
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
