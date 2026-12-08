//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/univ/SimpleUnitTracker.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Assert.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayUtils.hh"
#include "orange/OrangeData.hh"
#include "orange/OrangeTypes.hh"
#include "orange/SenseUtils.hh"
#include "orange/detail/BvhEnclosingVolFinder.hh"
#include "orange/detail/BvhIntersectingVolFinder.hh"
#include "orange/detail/BvhSafetyCalculator.hh"
#include "orange/surf/LocalSurfaceVisitor.hh"

#include "detail/InfixEvaluator.hh"
#include "detail/LogicEvaluator.hh"
#include "detail/SenseCalculator.hh"
#include "detail/SurfaceFunctors.hh"
#include "detail/Types.hh"
#include "detail/Utils.hh"

#if !CELER_DEVICE_COMPILE
#    include "corecel/io/Logger.hh"
#    include "corecel/io/Repr.hh"
#endif

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Track a particle in a universe of well-connected volumes.
 *
 * The simple unit tracker is based on a set of non-overlapping volumes
 * comprised of surfaces. It is a faster but less "user-friendly" version of
 * the masked unit tracker because it requires all volumes to be exactly
 * defined by their connected surfaces. It does \em not check for overlaps.
 *
 * All IDs inside the simple unit tracker are \em local and
 * implementation-specific,  with the exception that daughter IDs are *global*
 * (but also implementation-specific).
 */
class SimpleUnitTracker
{
  public:
    //!@{
    //! \name Type aliases
    using ParamsRef = NativeCRef<OrangeParamsData>;
    using Initialization = detail::Initialization;
    using Intersection = detail::Intersection;
    using LocalState = detail::LocalState;
    using LogicEvaluator
        = std::conditional_t<orange_tracking_logic == LogicNotation::infix,
                             detail::InfixEvaluator,
                             detail::PostfixEvaluator>;
    using VolumeView = detail::LocalVolumeView;
    //!@}

  public:
    // Construct with parameters (unit definitions and this one's ID)
    inline CELER_FUNCTION SimpleUnitTracker(ParamsRef const& params,
                                            SimpleUnitId id);

    //// ACCESSORS ////

    //! Number of local volumes
    CELER_FUNCTION LocalVolumeId::size_type num_volumes() const
    {
        return unit_record_.volumes.size();
    }

    //! Number of local surfaces
    CELER_FUNCTION LocalSurfaceId::size_type num_surfaces() const
    {
        return unit_record_.surfaces.size();
    }

    //! SimpleUnitRecord for this tracker
    CELER_FUNCTION SimpleUnitRecord const& unit_record() const
    {
        return unit_record_;
    }

    // DaughterId of universe embedded in a given volume
    inline CELER_FUNCTION DaughterId daughter(LocalVolumeId vol) const;

    // Volume level relative to the "top" canonical volume in the universe
    inline CELER_FUNCTION vol_level_uint local_vol_level(
        LocalVolumeId vol) const;

    // Local volume ID of the parent canonical volume, if any
    inline CELER_FUNCTION LocalVolumeId local_parent(LocalVolumeId vol) const;

    //// OPERATIONS ////

    // Find the local volume from a position
    inline CELER_FUNCTION Initialization initialize(
        LocalState const& state) const;

    // Find the new volume by crossing a surface
    inline CELER_FUNCTION Initialization cross_boundary(
        LocalState const& state) const;

    // DEPRECATED: search for intersection without limit
    inline CELER_FUNCTION Intersection intersect(LocalState const& state) const;

    // Calculate nearby distance to an exiting face for the current volume
    inline CELER_FUNCTION Intersection intersect(LocalState const& state,
                                                 real_type max_dist) const;

    // Calculate nearby distance to a surface in any direction
    inline CELER_FUNCTION real_type safety(
        Real3 const& pos, LocalVolumeId vol, real_type max_dist) const;

    // Calculate the local surface normal
    inline CELER_FUNCTION Real3 normal(Real3 const& pos,
                                       LocalSurfaceId surf) const;

  private:
    //// DATA ////

    ParamsRef const& params_;
    SimpleUnitRecord const& unit_record_;

    //// METHODS ////

    // Get volumes that have the given surface as a "face" (connectivity)
    inline CELER_FUNCTION LdgSpan<LocalVolumeId const> get_neighbors(
        LocalSurfaceId) const;

    template<class F>
    inline CELER_FUNCTION LocalVolumeId find_volume_where(Real3 const& pos,
                                                          F&& predicate) const;

    template<class F>
    static inline CELER_FUNCTION bool eval_logic(VolumeView const& vol,
                                                 F&& calc_sense);

    inline CELER_FUNCTION Intersection simple_intersect(
        LocalState const&, VolumeView const&, size_type) const;
    inline CELER_FUNCTION Intersection complex_intersect(
        LocalState const&, VolumeView const&, size_type, Sense, real_type) const;
    inline CELER_FUNCTION Intersection background_intersect(LocalState const&,
                                                            real_type) const;

    inline CELER_FUNCTION real_type simple_safety(Real3 const&,
                                                  VolumeView const&) const;
    inline CELER_FUNCTION real_type background_safety(Real3 const&,
                                                      real_type) const;

    // Create a Surfaces object from the params
    inline CELER_FUNCTION LocalSurfaceVisitor make_surface_visitor() const;

    // Create a Volumes object from the params
    inline CELER_FUNCTION VolumeView make_local_volume(
        LocalVolumeId vol_id) const;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct with reference to persistent parameter data.
 *
 * \todo When adding multiple universes, this will calculate range of
 * LocalVolumeIds that belong to this unit. For now we assume all volumes and
 * surfaces belong to us.
 */
CELER_FUNCTION SimpleUnitTracker::SimpleUnitTracker(ParamsRef const& params,
                                                    SimpleUnitId suid)
    : params_(params), unit_record_(params.simple_units[suid])
{
    CELER_EXPECT(params_);
}

//---------------------------------------------------------------------------//
/*!
 * Find the local volume from a position and direction.
 *
 * If the position is exactly on one of a volume's faces, the sense of that
 * face is taken to be the side of the surface the track is moving toward,
 * determined by the sign of the dot product of the local direction with the
 * local outward surface normal. The resulting state is logically on that
 * surface, as though it had just crossed into the volume.
 *
 * To avoid inconsistent logical/physical states, initialization is still
 * prohibited if the track is on a surface \em and moving exactly tangent to
 * it, since the side of the surface is undefined.
 */
CELER_FUNCTION auto SimpleUnitTracker::initialize(
    LocalState const& state) const -> Initialization
{
    CELER_EXPECT(params_);
    CELER_EXPECT(!state.surface && !state.volume);

    // Use the BVH to locate a position that's inside, and save whether it's on
    // a surface in the found volume
    detail::OnLocalSurface on_surface;
    auto is_inside = [this, &state, &on_surface](LocalVolumeId id) -> bool {
        detail::OnFace face;
        VolumeView vol = this->make_local_volume(id);
        auto calc_senses = detail::SenseCalculator(
            this->make_surface_visitor(), vol, state.pos, state.dir, face);
        bool inside = eval_logic(vol, calc_senses);
        on_surface = detail::get_surface(vol, face);
        return inside;
    };
    LocalVolumeId id = this->find_volume_where(state.pos, is_inside);

    if (!id)
    {
        // Not found: replace with background volume (if any)
        return Initialization{unit_record_.background, {}};
    }

    if (on_surface
        && dot_product(this->normal(state.pos, on_surface.id()), state.dir)
               == 0)
    {
        // Prohibit initialization on a surface when moving along it
        return Initialization{{}, on_surface};
    }

    return Initialization{id, on_surface};
}

//---------------------------------------------------------------------------//
/*!
 * Find the local volume on the opposite side of a surface.
 */
CELER_FUNCTION auto SimpleUnitTracker::cross_boundary(
    LocalState const& state) const -> Initialization
{
    CELER_EXPECT(state.surface && state.volume);

    detail::OnLocalSurface on_surface;
    auto is_inside
        = [this, &state, &on_surface](LocalVolumeId const& id) -> bool {
        if (id == state.volume)
        {
            // Cannot cross surface into the same volume
            return false;
        }

        VolumeView vol = this->make_local_volume(id);
        detail::OnFace face{detail::find_face(vol, state.surface)};
        auto calc_senses = detail::SenseCalculator(
            this->make_surface_visitor(), vol, state.pos, face);

        if (eval_logic(vol, calc_senses))
        {
            // Inside: find and save the local surface ID, and end the search
            on_surface = get_surface(vol, face);
            return true;
        }
        return false;
    };

    auto neighbors = this->get_neighbors(state.surface.id());

    // If this surface has 2 neighbors or fewer (excluding the current cell),
    // use linear search to check neighbors. Otherwise, traverse the BVH tree.
    if (neighbors.size() < 3)
    {
        for (LocalVolumeId id : neighbors)
        {
            if (is_inside(id))
            {
                return {id, on_surface};
            }
        }
    }
    else
    {
        if (LocalVolumeId id = this->find_volume_where(state.pos, is_inside))
        {
            return {id, on_surface};
        }
    }

    return {unit_record_.background, state.surface};
}

//---------------------------------------------------------------------------//
/*!
 * Search for an intersection without a distance limit.
 *
 * \deprecated Provide a physically reasonable upper bound to the distance
 * to reduce search cost and avoid a redundant method.
 */
CELER_FORCEINLINE_FUNCTION auto SimpleUnitTracker::intersect(
    LocalState const& state) const -> Intersection
{
    return this->intersect(state, NumericLimits<real_type>::max());
}

//---------------------------------------------------------------------------//
/*!
 * Calculate distance-to-intercept for the next local surface.
 *
 * The algorithm is:
 * - If the volume is the "background" then search externally for the next
 *   volume with \c background_intersect (equivalent of DistanceToIn for
 *   Geant4)
 * - Use the current volume to find potential intersecting surfaces and maximum
 *   number of intersections.
 * - Loop over all surfaces and calculate the distance to intercept based on
 *   the given physical and logical state. Save to the thread-local buffer
 *   *only* intersections that are valid (either finite *or* less than the
 *   user-supplied maximum). The buffer contains the distances, the face
 *   indices, and an index used for sorting (if the volume has internal
 *   surfaces).
 * - If no intersecting surfaces are found, return immediately. (Rely on the
 *   caller to set the "maximum distance" if we're not searching to infinity.)
 * - If the volume has no special cases, find the closest surface by calling \c
 *   simple_intersect.
 * - If the volume has internal surfaces call \c complex_intersect.
 */
CELER_FUNCTION auto SimpleUnitTracker::intersect(
    LocalState const& state, real_type max_dist) const -> Intersection
{
    CELER_EXPECT(state.volume);
    CELER_EXPECT(max_dist > 0);

    // Resize temporaries based on volume properties
    VolumeView vol = this->make_local_volume(state.volume);
    CELER_ASSERT(state.temp_next.size >= vol.max_intersections());

    if (vol.implicit_vol())
    {
        // Search all the volumes "externally"
        return this->background_intersect(state, max_dist);
    }

    // Find all valid (nearby or finite, depending on F) surface intersection
    // distances inside this volume. Fill the `isect` array if the tracking
    // algorithm requires sorting.
    detail::CalcIntersections calc_intersections{
        max_dist,
        state.pos,
        state.dir,
        state.surface ? vol.find_face(state.surface.id()) : FaceId{},
        vol.simple_intersection(),
        state.temp_next};
    LocalSurfaceVisitor visit_surface(params_, unit_record_.surfaces);
    for (LocalSurfaceId surface : vol.faces())
    {
        visit_surface.visit_aligned_fast(calc_intersections, surface);
    }
    CELER_ASSERT(calc_intersections.face_idx() == vol.num_faces());
    size_type num_isect = calc_intersections.isect_idx();
    CELER_ASSERT(num_isect <= vol.max_intersections());

    if (num_isect == 0)
    {
        // No intersection (no surfaces in this volume, no finite distances, or
        // no "nearby" distances depending on F)
        return {};
    }
    else if (vol.simple_intersection())
    {
        // No internal surfaces nor implicit volume: the closest distance is
        // the next boundary
        return this->simple_intersect(state, vol, num_isect);
    }
    else if (vol.internal_surfaces())
    {
        // Internal surfaces: sort valid intersection distances in ascending
        // order and find the closest surface that puts us outside.
        celeritas::sort(state.temp_next.isect,
                        state.temp_next.isect + num_isect,
                        [&state](size_type a, size_type b) {
                            return state.temp_next.distance[a]
                                   < state.temp_next.distance[b];
                        });
        // Call with a target sense of "inside," because we are seeking a
        // surface for which crossing will result leaving the volume
        return this->complex_intersect(state,
                                       vol,
                                       num_isect,
                                       Sense::outside,
                                       numeric_limits<real_type>::infinity());
    }

    CELER_ASSERT_UNREACHABLE();  // Unexpected set of flags
}

//---------------------------------------------------------------------------//
/*!
 * Calculate a lower bound on the distance to a surface in any direction.
 *
 * For an implicit background volume, search nearby volumes using
 * \c background_safety, limited by \c max_dist. Otherwise, calculate
 * \c simple_safety for the given volume. The result is no larger than
 * \c max_dist.
 */
CELER_FUNCTION real_type SimpleUnitTracker::safety(
    Real3 const& pos, LocalVolumeId vol_id, real_type max_dist) const
{
    CELER_EXPECT(vol_id);
    CELER_EXPECT(max_dist > 0);

    VolumeView vol = this->make_local_volume(vol_id);
    if (vol.implicit_vol())
    {
        // Search nearby volumes "externally"
        return this->background_safety(pos, max_dist);
    }
    return celeritas::min(this->simple_safety(pos, vol), max_dist);
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the local surface normal.
 */
CELER_FUNCTION auto SimpleUnitTracker::normal(
    Real3 const& pos, LocalSurfaceId surf) const -> Real3
{
    CELER_EXPECT(surf);

    LocalSurfaceVisitor visit_surface(params_, unit_record_.surfaces);
    bool is_normalized{false};
    Real3 result = visit_surface(
        [&pos, &is_normalized](auto&& s) {
            auto result = s.calc_gradient(pos);
            // Only planes have a unit factor: their gradient is pre-normalized
            is_normalized = decltype(result)::unit_type::value() == 1;
            return result.value();
        },
        surf);
    // Keep normalization *outside* the visitor to share code path across
    // quadric surfaces.
    if (!is_normalized)
    {
        result = make_unit_vector(result);
    }
    return result;
}

//---------------------------------------------------------------------------//
// PRIVATE INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Get volumes that have the given surface as a "face" (connectivity).
 */
CELER_FUNCTION auto SimpleUnitTracker::get_neighbors(LocalSurfaceId surf) const
    -> LdgSpan<LocalVolumeId const>
{
    CELER_EXPECT(surf < this->num_surfaces());

    ConnectivityRecord const& conn
        = params_.connectivity_records[unit_record_.connectivity[surf]];

    CELER_ENSURE(!conn.neighbors.empty());
    return params_.local_volume_ids[conn.neighbors];
}

//---------------------------------------------------------------------------//
/*!
 * Search the BVH to find where the predicate is true for the point.
 *
 * The predicate should have the signature \code bool(LocalVolumeId) \endcode.
 */
template<class F>
CELER_FUNCTION LocalVolumeId SimpleUnitTracker::find_volume_where(
    Real3 const& pos, F&& predicate) const
{
    detail::BvhEnclosingVolFinder find_volume{unit_record_.bvh_tree,
                                              params_.bvh_tree_data};
    return find_volume(pos, predicate);
}

//---------------------------------------------------------------------------//
/*!
 * Evaluate whether the volume's logic holds for the given senses.
 *
 * A pure-conjunction volume (see \c UnitInserter) loops over its packed
 * (face, sense) terms instead of interpreting the logic tokens.
 */
template<class F>
CELER_FUNCTION bool SimpleUnitTracker::eval_logic(VolumeView const& vol,
                                                  F&& calc_sense)
{
    if (vol.pure_conjunction())
    {
        std::uint64_t terms = vol.conjunction_terms();
        for (auto n = vol.num_faces(); n != 0; --n, terms >>= 5)
        {
            FaceId const face{static_cast<FaceId::size_type>(terms & 0xfu)};
            if (static_cast<bool>(calc_sense(face))
                != static_cast<bool>(terms & 0x10u))
            {
                return false;
            }
        }
        return true;
    }
    return LogicEvaluator(vol.logic())(calc_sense);
}

//---------------------------------------------------------------------------//
/*!
 * Calculate distance to the next boundary for nonreentrant volumes.
 */
CELER_FUNCTION auto SimpleUnitTracker::simple_intersect(
    LocalState const& state, VolumeView const& vol, size_type num_isect) const
    -> Intersection
{
    CELER_EXPECT(num_isect > 0);

    // Crossing any surface will leave the volume; perform a linear search for
    // the smallest (but positive) distance
    size_type distance_idx
        = celeritas::min_element(state.temp_next.distance,
                                 state.temp_next.distance + num_isect,
                                 Less<real_type>{})
          - state.temp_next.distance;
    CELER_ASSERT(distance_idx < num_isect);

    // Determine the crossing surface
    LocalSurfaceId surface;
    {
        FaceId face = state.temp_next.face[distance_idx];
        CELER_ASSERT(face);
        surface = vol.get_surface(face);
        CELER_ASSERT(surface);
    }

    Sense cur_sense;
    if (surface == state.surface.id())
    {
        // Crossing the same surface that we're currently on and inside (e.g.
        // on the inside surface of a sphere, and the next intersection is the
        // other side)
        cur_sense = state.surface.sense();
    }
    else
    {
        LocalSurfaceVisitor visit_surface(params_, unit_record_.surfaces);
        SignedSense ss = visit_surface(detail::CalcSense{state.pos}, surface);
        CELER_ASSERT(ss != SignedSense::on);
        cur_sense = to_sense(ss);
    }

    // Post-surface sense will be on the other side of the surface
    Intersection result;
    result.surface = {surface, cur_sense};
    result.distance = state.temp_next.distance[distance_idx];
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Calculate boundary distance if internal surfaces are present.
 *
 * In "complex" volumes, crossing a surface can still leave the particle in its
 * original state.
 *
 * We have to iteratively track through all surfaces, in order of minimum
 * distance, to determine whether crossing them in sequence will cause us
 * change our sense with respect to the volume.
 *
 * The target_sense argument denotes whether a valid intersection is one that
 * puts us inside or outside the volume.
 *
 * \pre The `state.temp_next.isect` array must be sorted by the caller by
 * ascending distance.
 */
CELER_FUNCTION auto SimpleUnitTracker::complex_intersect(
    LocalState const& state,
    VolumeView const& vol,
    size_type num_isect,
    Sense target_sense,
    real_type max_distance) const -> Intersection
{
    CELER_ASSERT(num_isect > 0);

    // Position and face state of the test point as we move across progressive
    // surfaces.
    // TODO: use rvalue references for local state since it's temporary; update
    // its \c pos in place
    Real3 pos{state.pos};
    detail::OnFace on_face(detail::find_face(vol, state.surface));

    detail::SenseCalculator calc_sense{
        this->make_surface_visitor(), vol, pos, on_face};

    // Calculate local senses, taking current face into account
    // Current senses should put us inside the volume

    // Log a warning if the current sense already matches the target sense
#if !CELER_DEVICE_COMPILE
    if constexpr (CELERITAS_DEBUG)
    {
        if (eval_logic(vol, calc_sense) == (target_sense == Sense::inside))
        {
            CELER_LOG_LOCAL(warning)
                << "Calculated surface sense at position " << repr(pos)
                << " already matches target sense";
        }
    }
#endif

    // previous isect distance for move delta
    real_type previous_distance{0};

    // Loop over distances and surface indices to cross by iterating over
    // temp_next.isect[:num_isect].
    // Evaluate the logic expression at each crossing to determine whether
    // we're actually leaving the volume.
    for (size_type isect_idx = 0; isect_idx != num_isect; ++isect_idx)
    {
        // Index into the distance/face arrays
        size_type const isect = state.temp_next.isect[isect_idx];
        real_type const distance = state.temp_next.distance[isect];

        if (distance >= max_distance)
        {
            // No intersection within search range; exit early
            return {};
        }

        // Update face state *before* movement, then position
        on_face = [&] {
            FaceId face{state.temp_next.face[isect]};

            // Calculate sense from old position
            return detail::OnFace{face, flip_sense(calc_sense(face))};
        }();
        axpy(distance - previous_distance, state.dir, &pos);

        // Intersection is found if is_inside is true and the target sense
        // is inside, or vice-versa
        if (eval_logic(vol, calc_sense) == (target_sense == Sense::inside))
        {
            // Flipping this sense puts us outside the current volume: in
            // other words, only after crossing all the internal surfaces along
            // this direction do we hit a surface that actually puts us
            // outside.
            CELER_ENSURE(distance > 0 && !std::isinf(distance));
            // Return the intersecting face and *pre*-crossing sense.
            return {
                {vol.get_surface(on_face.id()), flip_sense(on_face.sense())},
                distance};
        }
        previous_distance = distance;
    }

    // No intersection: perhaps leaving an exterior volume? Perhaps geometry
    // error.
    return {};
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the distance from the background volume to enter any other volume.
 *
 * This function is accelerated by the BVH, which is given a functor for
 * calculating the distance to intersection from *outside* a given volume. That
 * operation is implemented by calling complex_intersect, which checks that the
 * sense changes after crossing a candidate surface. A volume is "simple" when
 * it has no internal surfaces, from which it follows that for a ray
 * originating inside a simple volume, crossing the nearest surface is
 * guaranteed to change the sense to "outside." When the ray originates outside
 * the volume, however, the absence of internal surfaces is not sufficient to
 * guarantee a sense change will occur, so the candidate surfaces must still be
 * checked. The example below illustrates this: a ray originating at point P
 * does not undergo a sense change when it crosses the nearest surface of
 * volume V.
 * \verbatim
              ^          ^
       P ->   |          |
              |          |
       <------|----------|------>
              |          |
              | interior |
              | of V     |
              |          |
       <------|----------|------>
              |          |
              |          |
              v          v
   \endverbatim
 * For rays originating outside a volume, the sense-change check can be skipped
 * only if the volume is defined by a single closed surface, e.g., a sphere, an
 * ellipsoid, or a toroid. Because this function does not make this
 * distinction, it uses complex_intersect for all volumes.
 */
CELER_FUNCTION auto SimpleUnitTracker::background_intersect(
    LocalState const& state, real_type max_distance) const -> Intersection
{
    // Functor for calculating the distance to intersection, starting outside
    // the given volume.
    auto is_intersecting
        = [this, &state](LocalVolumeId vol_id,
                         real_type cur_max_dist) -> Intersection {
        VolumeView vol = this->make_local_volume(vol_id);

        // No volume is "simple" because we are starting from the outside
        constexpr bool is_simple = false;
        detail::CalcIntersections calc_intersections{
            cur_max_dist,
            state.pos,
            state.dir,
            state.surface ? vol.find_face(state.surface.id()) : FaceId{},
            is_simple,
            state.temp_next};

        LocalSurfaceVisitor visit_surface(params_, unit_record_.surfaces);
        for (LocalSurfaceId surface : vol.faces())
        {
            visit_surface.visit_aligned_fast(calc_intersections, surface);
        }

        size_type num_isect = calc_intersections.isect_idx();
        if (num_isect == 0)
        {
            // No intersection in this unit
            return {};
        }

        // Sort valid intersection distances in ascending order
        celeritas::sort(state.temp_next.isect,
                        state.temp_next.isect + num_isect,
                        [&state](size_type a, size_type b) {
                            return state.temp_next.distance[a]
                                   < state.temp_next.distance[b];
                        });

        // Call complex_intersect with a target sense of "inside," because we
        // are seeking a surface for which crossing will result in entering the
        // volume
        return this->complex_intersect(
            state, vol, num_isect, Sense::inside, cur_max_dist);
    };

    detail::BvhIntersectingVolFinder find_intersection{unit_record_.bvh_tree,
                                                       params_.bvh_tree_data};

    return find_intersection(
        {state.pos, state.dir}, is_intersecting, max_distance);
}

//---------------------------------------------------------------------------//
/*!
 * Calculate a lower bound on the distance to a surface in any direction.
 *
 * For each face, calculate a conservative estimate of the distance to its
 * surface. Some surface types provide exact distances, while others provide
 * lower bounds. If any surface does not support safety calculations this will
 * return zero. Complex surfaces might return the distance to internal surfaces
 * that do not represent the edge of a volume.
 */
CELER_FUNCTION real_type SimpleUnitTracker::simple_safety(
    Real3 const& pos, VolumeView const& vol) const
{
    if (!vol.simple_safety())
    {
        // Has a surface that doesn't have a simple algorithm to calculate the
        // safety, so return a conservative estimate.
        return 0;
    }

    // Calculate minimum distance to all local faces
    real_type result = numeric_limits<real_type>::infinity();
    LocalSurfaceVisitor visit_surface(params_, unit_record_.surfaces);
    detail::CalcSafetyDistance calc_safety{pos};
    for (LocalSurfaceId surface : vol.faces())
    {
        result = celeritas::min(result, visit_surface(calc_safety, surface));
    }

    CELER_ENSURE(result >= 0);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Calculate the safety from the background volume to any other volume.
 *
 * The background is everything in the unit that is outside the other volumes,
 * so its safety is the distance to the nearest of them. This function is
 * accelerated by the BVH, which skips volumes whose bounding boxes are further
 * than the nearest distance found so far or the maximum search distance. The
 * distance to a volume is bounded from below by both the distance to its
 * bounding box and its \c simple_safety, so the larger is used. In contrast
 * to the simple safety alone, the result can be nonzero for a volume with any
 * surface type as long as the point is outside its bounding box.
 */
CELER_FUNCTION real_type SimpleUnitTracker::background_safety(
    Real3 const& pos, real_type max_dist) const
{
    auto calc_simple_safety = [this, &pos](LocalVolumeId vol_id) {
        return this->simple_safety(pos, this->make_local_volume(vol_id));
    };

    detail::BvhSafetyCalculator calc_safety{unit_record_.bvh_tree,
                                            params_.bvh_tree_data};
    return calc_safety(pos, calc_simple_safety, max_dist);
}

//---------------------------------------------------------------------------//
/*!
 * Create a surface visitor from the params for this unit.
 */
CELER_FORCEINLINE_FUNCTION LocalSurfaceVisitor
SimpleUnitTracker::make_surface_visitor() const
{
    return LocalSurfaceVisitor{params_, unit_record_.surfaces};
}

//---------------------------------------------------------------------------//
/*!
 * Create a Volume view object from the params for this unit.
 */
CELER_FORCEINLINE_FUNCTION auto SimpleUnitTracker::make_local_volume(
    LocalVolumeId vol_id) const -> VolumeView
{
    return VolumeView{params_, unit_record_, vol_id};
}

//---------------------------------------------------------------------------//
/*!
 * DaughterId of universe embedded in a given volume.
 */
CELER_FUNCTION DaughterId SimpleUnitTracker::daughter(LocalVolumeId vol) const
{
    CELER_EXPECT(vol < unit_record_.volumes.size());
    return params_.volume_records[unit_record_.volumes[vol]].daughter_id;
}

//---------------------------------------------------------------------------//
/*!
 * Volume level relative to the "top" canonical volume in the universe.
 *
 * When representing a Geant4 geometry, this will be zero for the top-level
 * volume, one if it's a volume instance that's been "inlined" into this
 * universe as a volume, two if it's a volume inlined inside that one, etc.
 */
CELER_FUNCTION auto SimpleUnitTracker::local_vol_level(LocalVolumeId vol) const
    -> vol_level_uint
{
    CELER_EXPECT(unit_record_.local_vol_level.empty()
                 || vol < unit_record_.volumes.size());
    if (unit_record_.local_vol_level.empty())
        return 0;

    OpaqueId<vol_level_uint> level_ptr = unit_record_.local_vol_level[vol];
    vol_level_uint local_vol_level = params_.vl_uints[level_ptr];
    return local_vol_level;
}

//---------------------------------------------------------------------------//
/*!
 * Local volume ID of the parent canonical volume, if any.
 *
 * This gives the within-universe implementation volume ID of the canonical
 * volume that "encloses" (i.e., has a level one less than) the given local
 * volume. If the local parent volume is null, then the parent is the placement
 * of the current ORANGE universe as a daughter.
 */
CELER_FUNCTION LocalVolumeId SimpleUnitTracker::local_parent(
    LocalVolumeId vol) const
{
    CELER_EXPECT(unit_record_.local_parent.empty()
                 || vol < unit_record_.volumes.size());
    if (unit_record_.local_parent.empty())
        return {};

    OpaqueId<LocalVolumeId> lv_ptr = unit_record_.local_parent[vol];
    return params_.local_volume_ids[lv_ptr];
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
