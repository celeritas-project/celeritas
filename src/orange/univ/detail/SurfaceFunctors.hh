//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/univ/detail/SurfaceFunctors.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "corecel/cont/Array.hh"
#include "orange/OrangeTypes.hh"
#include "orange/surf/detail/PlanarSolver.hh"
#include "orange/surf/detail/QuadraticSolver.hh"
#include "orange/surf/detail/QuarticSolver.hh"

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
        , face_(next_face.face)
        , distance_(next_face.distance)
        , isect_(!is_simple ? next_face.isect : nullptr)
    {
        CELER_EXPECT(face_ && distance_);
    }
    static CELER_CONSTEXPR_FUNCTION bool is_plane_on_surface(
        SurfaceType type, SurfaceState state)
    {
        return (surface_type_group(type) == SurfaceTypeGroup::planar)
               && (state == SurfaceState::on);
    }

    //! Operate on a surface
    template<class S>
    CELER_FUNCTION void operator()(S const& surf)
    {
        if constexpr (S::surface_type() != SurfaceType::inv)
        {
            this->intersect(surf.calc_intersection_input(pos_, dir_));
        }
        else
        {
            // Involute not used by runtime: see \c visit_surface_type
            CELER_ASSERT_UNREACHABLE();
        }
        ++face_idx_;
    }

    // Number of faces tested
    CELER_FUNCTION size_type face_idx() const { return face_idx_; }
    // Number of faces intersected
    CELER_FUNCTION size_type isect_idx() const { return isect_idx_; }

  private:
    //// DATA ////

    IsNotFurtherThan is_valid_isect_;
    Real3 const& pos_;
    Real3 const& dir_;
    size_type const on_face_idx_;
    FaceId* const face_;
    real_type* const distance_;
    size_type* const isect_;
    FaceId::size_type face_idx_{0};
    size_type isect_idx_{0};

    //// HELPERS ////

    template<class T>
    CELER_FUNCTION void intersect(T const& input)
    {
        static_assert(static_cast<bool>(SurfaceState::on) == true);
        auto on_surface = static_cast<SurfaceState>(on_face_idx_ == face_idx_);
        return this->store(detail::solve_intersections(input, on_surface));
    }

    template<std::size_t N>
    CELER_FUNCTION void store(Array<real_type, N> const& all_dist)
    {
        for (real_type dist : all_dist)
        {
            this->store(dist);
        }
    }

    CELER_FUNCTION void store(real_type dist)
    {
        CELER_EXPECT(dist > 0);
        if (is_valid_isect_(dist))
        {
            face_[isect_idx_] = FaceId{face_idx_};
            distance_[isect_idx_] = dist;
            if (isect_)
            {
                isect_[isect_idx_] = isect_idx_;
            }
            ++isect_idx_;
        }
    }
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
