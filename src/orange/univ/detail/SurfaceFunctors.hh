//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/univ/detail/SurfaceFunctors.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Assert.hh"
#include "corecel/cont/Array.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/NumericLimits.hh"

#include "Types.hh"
#include "Utils.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
//! Calculate the sense of a surface at a given position.
struct CalcSense
{
    Real3 const& pos;

    template<class S>
    CELER_FUNCTION SignedSense operator()(S const& surf)
    {
        return surf.calc_sense(this->pos);
    }
};

//---------------------------------------------------------------------------//
//! Get the number of intersections of a surface
struct NumIntersections
{
    template<class ST>
    CELER_CONSTEXPR_FUNCTION size_type operator()(ST) const noexcept
    {
        using S = typename ST::type;
        return typename S::Intersections{}.size();
    }
};

//---------------------------------------------------------------------------//
/*!
 * Calculate the smallest distance from a point to the surface.
 *
 * Surface types that support "simple safety" provide the exact distance to
 * their nearest point in closed form (planes, spheres, cylinders, cones) or
 * a conservative lower bound on it (simple and general quadrics). All other
 * surfaces return a conservative distance of zero.
 */
struct CalcSafetyDistance
{
    Real3 const& pos;

    //! Operate on a surface
    template<class S>
    CELER_FUNCTION real_type operator()(S const& surf)
    {
        if constexpr (S::simple_safety())
        {
            return surf.calc_safety(this->pos);
        }
        else
        {
            return 0;
        }
    }
};

//---------------------------------------------------------------------------//
/*!
 * Fill an array with valid distances-to-intersection.
 *
 * \tparam F Predicate for returning whether the distance is allowable
 *
 * This assumes that each call is to the next face index, starting with face
 * zero.
 */
class CalcIntersections
{
  public:
    //! Construct from the particle point, direction, face ID, and temp storage
    CELER_FUNCTION CalcIntersections(real_type max_dist,
                                     Real3 const& pos,
                                     Real3 const& dir,
                                     FaceId on_face,
                                     bool is_simple,
                                     TempNextFace const& next_face)
        : is_valid_isect_(max_dist)
        , pos_(pos)
        , dir_(dir)
        , on_face_idx_(on_face.unchecked_get())
        , fill_isect_(!is_simple)
        , face_(next_face.face)
        , distance_(next_face.distance)
        , isect_(next_face.isect)
    {
        CELER_EXPECT(face_ && distance_);
    }

    //! Operate on a surface
    template<class S>
    CELER_FUNCTION void operator()(S const& surf)
    {
        auto on_surface = (on_face_idx_ == face_idx_) ? SurfaceState::on
                                                      : SurfaceState::off;
        if constexpr (typename S::Intersections{}.size() == 1)
        {
            if (on_surface == SurfaceState::on)
            {
                // On surface so cannot reintersect
                ++face_idx_;
                return;
            }
        }

        // Calculate distance to surface along this direction
        auto all_dist = surf.calc_intersections(pos_, dir_, on_surface);

        // Copy possible intersections and this surface to the output
        for (real_type dist : all_dist)
        {
            CELER_ASSERT(dist > 0);
            if (!is_valid_isect_(dist))
            {
                continue;
            }
            if (!fill_isect_)
            {
                // Simple volume: only the nearest intersection is used, so
                // keep a running minimum instead of storing the list. The
                // strict comparison keeps the first smallest distance, like
                // min_element.
                if (isect_idx_ == 0 || dist < min_distance_)
                {
                    min_distance_ = dist;
                    min_face_ = FaceId{face_idx_};
                    min_sense_ = this->cheap_sense(surf);
                }
            }
            else
            {
                // Save intersection in the list
                face_[isect_idx_] = FaceId{face_idx_};
                distance_[isect_idx_] = dist;
                isect_[isect_idx_] = isect_idx_;
            }
            ++isect_idx_;
        }
        // Increment to next face
        ++face_idx_;
    }

    CELER_FUNCTION size_type face_idx() const { return face_idx_; }
    CELER_FUNCTION size_type isect_idx() const { return isect_idx_; }
    //! Nearest valid intersection distance (simple volumes only)
    CELER_FUNCTION real_type min_distance() const { return min_distance_; }
    //! Face of the nearest valid intersection (simple volumes only)
    CELER_FUNCTION FaceId min_face() const { return min_face_; }
    //! Start sense for the nearest face if an aligned plane, else "on"
    CELER_FUNCTION SignedSense min_sense() const { return min_sense_; }

  private:
    //// DATA ////

    IsNotFurtherThan is_valid_isect_;
    Real3 const& pos_;
    Real3 const& dir_;
    size_type const on_face_idx_;
    bool const fill_isect_;
    FaceId* const face_;
    real_type* const distance_;
    size_type* const isect_;
    FaceId::size_type face_idx_{0};
    size_type isect_idx_{0};
    real_type min_distance_{0};
    FaceId min_face_{};
    SignedSense min_sense_{SignedSense::on};

    //// HELPER FUNCTIONS ////

    /*!
     * Sense of the start point for an axis-aligned plane, else "on".
     *
     * This saves \c SimpleUnitTracker::simple_intersect from reloading the
     * surface to calculate the sense of the nearest face.
     */
    template<class S>
    CELER_FUNCTION SignedSense cheap_sense(S const& surf) const
    {
        constexpr SurfaceType st = S::surface_type();
        if constexpr (st == SurfaceType::px || st == SurfaceType::py
                      || st == SurfaceType::pz)
        {
            return surf.calc_sense(pos_);
        }
        else
        {
            CELER_DISCARD(surf);
            return SignedSense::on;
        }
    }
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
