//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/surf/detail/AnyPlaneAligned.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Array.hh"
#include "orange/OrangeTypes.hh"
#include "orange/SenseUtils.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Axis-aligned plane whose axis is a runtime value.
 *
 * This has the same arithmetic as \c PlaneAligned<T>, but the axis is
 * chosen at run time so that px, py and pz faces share one code path, and
 * threads of a warp on planes of different axes do not diverge.
 */
class AnyPlaneAligned
{
  public:
    using Intersections = Array<real_type, 1>;

    CELER_FUNCTION AnyPlaneAligned(unsigned int axis, real_type position)
        : axis_{axis}, position_{position}
    {
    }

    //! Same as \c PlaneAligned<T>::calc_sense
    CELER_FUNCTION SignedSense calc_sense(Real3 const& pos) const
    {
        return real_to_sense(this->get(pos) - position_);
    }

    /*!
     * Same result as \c PlaneAligned<T>::calc_intersections .
     *
     * The division is skipped for planes behind the track, since the
     * distance can only be positive if \c num and \c n_dir have the same
     * sign.
     */
    CELER_FUNCTION Intersections calc_intersections(
        Real3 const& pos, Real3 const& dir, SurfaceState on_surface) const
    {
        real_type const n_dir = this->get(dir);
        if (on_surface == SurfaceState::off && n_dir != 0)
        {
            real_type const num = position_ - this->get(pos);
            if (num != 0 && ((num > 0) == (n_dir > 0)))
            {
                real_type const dist = num / n_dir;
                if (dist > 0)
                {
                    return {dist};
                }
            }
        }
        return {no_intersection()};
    }

  private:
    unsigned int axis_;
    real_type position_;

    CELER_FUNCTION real_type get(Real3 const& v) const
    {
        return axis_ == 0 ? v[0] : (axis_ == 1 ? v[1] : v[2]);
    }
};
}  // namespace detail
}  // namespace celeritas
