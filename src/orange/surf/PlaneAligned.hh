//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/surf/PlaneAligned.hh
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Array.hh"
#include "corecel/cont/Span.hh"
#include "orange/OrangeTypes.hh"
#include "orange/SenseUtils.hh"

#include "detail/IntersectionSolver.hh"
#include "detail/Quantity.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Axis-aligned plane with positive-facing normal.
 */
template<Axis T>
class PlaneAligned
{
  public:
    //@{
    //! \name Type aliases
    using Intersections = Array<real_type, 1>;
    using StorageSpan = Span<real_type const, 1>;
    using Gradient = detail::ScaledReal3<detail::Linear>;
    //@}

    //// CLASS ATTRIBUTES ////

    // Surface type identifier
    static CELER_CONSTEXPR_FUNCTION SurfaceType surface_type();

    //! Safety is intersection along surface normal
    static CELER_CONSTEXPR_FUNCTION bool simple_safety() { return true; }

  public:
    //// CONSTRUCTORS ////

    // Construct from axis intercept
    explicit inline CELER_FUNCTION PlaneAligned(real_type position);

    // Construct from raw data
    template<class R>
    explicit inline CELER_FUNCTION PlaneAligned(Span<R, StorageSpan::extent>);

    //// ACCESSORS ////

    //! Distance from the origin along the normal to the plane (deprecated)
    CELER_CONSTEXPR_FUNCTION real_type position() const
    {
        return this->displacement();
    }

    //! Distance from the origin along the normal to the plane
    CELER_CONSTEXPR_FUNCTION real_type displacement() const { return d_; }

    //! Get a view to the data for type-deleted storage
    CELER_FUNCTION StorageSpan data() const { return {&d_, 1}; }

    // Construct outward normal vector
    inline CELER_FUNCTION Real3 calc_normal() const;

    //// CALCULATION ////

    // Get the dot product with the normal
    inline CELER_FUNCTION real_type dot_normal(Real3 const& pos) const;

    // Determine the sense of the position relative to this surface
    inline CELER_FUNCTION SignedSense calc_sense(Real3 const& pos) const;

    // Calculate the plane expression at a point
    inline CELER_FUNCTION real_type calc_value(Real3 const& pos) const;

    // Prepare intersection inputs for the shared planar solver
    inline CELER_FUNCTION detail::PlanarIntersectionInput
    calc_intersection_planar(
        Real3 const& pos, Real3 const& dir, SurfaceState on_surface) const;

    // Calculate all possible straight-line intersections with this surface
    inline CELER_FUNCTION Intersections calc_intersections(
        Real3 const& pos, Real3 const& dir, SurfaceState on_surface) const;

    // Calculate outward normal at a position
    inline CELER_FUNCTION Real3 calc_normal(Real3 const& pos) const;

    // Evaluate the gradient at a point
    inline CELER_FUNCTION Gradient calc_gradient(Real3 const& pos) const;

    // Calculate the distance to the nearest point on the surface
    inline CELER_FUNCTION real_type calc_safety(Real3 const& pos) const;

  private:
    //! Intersection with the axis
    real_type d_;
};

//---------------------------------------------------------------------------//
// TYPE ALIASES
//---------------------------------------------------------------------------//

using PlaneX = PlaneAligned<Axis::x>;
using PlaneY = PlaneAligned<Axis::y>;
using PlaneZ = PlaneAligned<Axis::z>;

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Surface type identifier.
 */
template<Axis T>
CELER_CONSTEXPR_FUNCTION SurfaceType PlaneAligned<T>::surface_type()
{
    return T == Axis::x   ? SurfaceType::px
           : T == Axis::y ? SurfaceType::py
           : T == Axis::z ? SurfaceType::pz
                          : SurfaceType::size_;
}

//---------------------------------------------------------------------------//
/*!
 * Construct from axis intercept.
 */
template<Axis T>
CELER_FUNCTION PlaneAligned<T>::PlaneAligned(real_type position) : d_(position)
{
}

//---------------------------------------------------------------------------//
/*!
 * Construct from raw data.
 */
template<Axis T>
template<class R>
CELER_FUNCTION PlaneAligned<T>::PlaneAligned(Span<R, StorageSpan::extent> data)
    : d_(data[0])
{
}

//---------------------------------------------------------------------------//
/*!
 * Calculate outward normal.
 */
template<Axis T>
CELER_FUNCTION Real3 PlaneAligned<T>::calc_normal() const
{
    Real3 norm{0, 0, 0};

    norm[to_int(T)] = 1.;
    return norm;
}

//---------------------------------------------------------------------------//
/*!
 * Get the dot product with the normal.
 *
 * This is used for intersection, sense, and combined-plane methods.
 */
template<Axis T>
CELER_FORCEINLINE_FUNCTION real_type PlaneAligned<T>::dot_normal(
    Real3 const& x) const
{
    return x[to_int(T)];
}

//---------------------------------------------------------------------------//
/*!
 * Determine the sense of the position relative to this surface.
 */
template<Axis T>
CELER_FUNCTION SignedSense PlaneAligned<T>::calc_sense(Real3 const& pos) const
{
    return real_to_sense(this->calc_value(pos));
}

//---------------------------------------------------------------------------//
/*!
 * Evaluate the plane expression at a point.
 */
template<Axis T>
CELER_FUNCTION real_type PlaneAligned<T>::calc_value(Real3 const& pos) const
{
    return this->dot_normal(pos) - this->displacement();
}

//---------------------------------------------------------------------------//
/*!
 * Calculate all possible straight-line intersections with this surface.
 */
template<Axis T>
CELER_FUNCTION auto PlaneAligned<T>::calc_intersections(
    Real3 const& pos, Real3 const& dir, SurfaceState on_surface) const
    -> Intersections
{
    return detail::solve_intersections(
        this->calc_intersection_planar(pos, dir, on_surface));
}

//---------------------------------------------------------------------------//
/*!
 * Prepare input values for the shared planar intersection solver.
 */
template<Axis T>
CELER_FUNCTION auto PlaneAligned<T>::calc_intersection_planar(
    Real3 const& pos, Real3 const& dir, SurfaceState on_surface) const
    -> detail::PlanarIntersectionInput
{
    return {this->displacement(),
            this->dot_normal(pos),
            this->dot_normal(dir),
            on_surface};
}

//---------------------------------------------------------------------------//
/*!
 * Calculate outward normal at a position on the surface.
 */
template<Axis T>
CELER_FUNCTION Real3 PlaneAligned<T>::calc_normal(Real3 const&) const
{
    return this->calc_gradient({}).value();
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the gradient at a point.
 */
template<Axis T>
CELER_FUNCTION auto PlaneAligned<T>::calc_gradient(Real3 const&) const
    -> Gradient
{
    return Gradient{this->calc_normal()};
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the distance to the nearest point on the surface.
 *
 * This is the magnitude of the displacement along the normal:
 * \f$ |\hat{n} \cdot \mathbf{x} - d| \f$.
 */
template<Axis T>
CELER_FUNCTION real_type PlaneAligned<T>::calc_safety(Real3 const& pos) const
{
    return std::fabs(this->calc_value(pos));
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
