//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/vg/VgBasicTrackView.hh
//---------------------------------------------------------------------------//
#pragma once

#include <VecGeom/navigation/NavView.h>

#include "corecel/Config.hh"

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Span.hh"
#include "corecel/math/ArraySoftUnit.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/sys/ThreadId.hh"
#include "geocel/Types.hh"

#include "VecgeomData.hh"
#include "VecgeomTypes.hh"

#if !CELER_DEVICE_COMPILE
#    include "corecel/io/Logger.hh"
#    include "corecel/io/Repr.hh"
#    include "geocel/detail/LengthUnits.hh"
#endif

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Wrap basic navigation functionality from VecGeom.
 *
 * This is a transitional interface between the more full-featured
 * VecgeomTrackView and the new NavView that lives in VecGeom.
 *
 * \par Removed
 *
 * - Mapping of Geant4 volumes
 * - Ability to call \c move_to_boundary without providing the distance
 *   previously calculated (this will later be passed from the main stepping
 *   loop)
 * - Assertion checking of the internal movement compared to last found (this
 *   will rely on CheckedGeoTrackView)
 *
 * \par Surface normals and reentrant crossings
 * The normal is calculated in \c move_to_boundary (VecGeom can only provide it
 * before relocation) and cached in the state. As in ORANGE, it always points
 * out of the volume the track is currently in, so \c cross_boundary flips its
 * sign. A persistent \c GeoStatus says whether the track is incident to the
 * surface. To support reflecting a track after the crossing and returning to
 * the previous volume without a new (expensive) boundary search, \c
 * cross_boundary stores the pre-crossing state in the "next" state with its
 * boundary flag cleared as a marker; a second crossing with the direction
 * reversed just swaps the states and the normal's sign. Calling \c
 * find_next_step between crossing and reflecting invalidates the saved state.
 *
 * \par Example
 *
 * \code
    VgBasicTrackView geom(vg_params_ref, vg_state_ref, trackslot_id);
   \endcode
 */
class VgBasicTrackView
{
  public:
    //!@{
    //! \name Type aliases
    using Initializer_t = GeoTrackInitializer;
    using ParamsRef = NativeCRef<VecgeomParamsData>;
    using StateRef = NativeRef<VecgeomStateData>;
    using NavView = vecgeom::NavView;
    using OpaquePath = NavView::OpaquePath;
    using real_type = vg_real_type;
    using ImplVolInstanceId = VgVolumeInstanceId;
    //!@}

  public:
    // Construct from persistent and state data
    inline CELER_FUNCTION VgBasicTrackView(
        ParamsRef const& data, StateRef const& stateview, TrackSlotId tid);

    // Initialize the state
    inline CELER_FUNCTION VgBasicTrackView& operator=(
        Initializer_t const& init);

    //// ACCESSORS ////

    // Get the current position
    inline CELER_FUNCTION Real3 const& pos() const;
    // Get the current direction
    inline CELER_FUNCTION Real3 const& dir() const;

    // Get the canonical volume ID in the current impl volume
    inline CELER_FUNCTION VolumeId volume_id() const;
    // Get the ID of the current volume instance
    inline CELER_FUNCTION VolumeInstanceId volume_instance_id() const;
    // Get the depth in the geometry hierarchy
    inline CELER_FUNCTION VolumeLevelId volume_level() const;
    // Get the volume instance ID for all levels
    inline CELER_FUNCTION void volume_instance_id(
        Span<VolumeInstanceId> levels) const;
    // Visit every volume instance in the track's path, including world
    template<class F>
    inline CELER_FUNCTION void foreach_volume_path(F&& visit) const;

    // Get the current volume's ID
    inline CELER_FUNCTION ImplVolumeId impl_volume_id() const;

    // Get the opaque nav path (index or tuple)
    inline CELER_FUNCTION OpaquePath opaque_path() const;

    // Whether the track is outside the valid geometry region
    inline CELER_FUNCTION bool is_outside() const;
    // Whether the track is exactly on a surface
    inline CELER_FUNCTION bool is_on_boundary() const;
    // Get the geometry status (interior, incident, outgoing, or error)
    inline CELER_FUNCTION GeoStatus geo_status() const;
    // Get the normal vector of the current surface
    inline CELER_FUNCTION Real3 const& normal() const;

    //// OPERATIONS ////

    // Find the distance to the next boundary, up to and including a step
    inline CELER_FUNCTION Propagation find_next_step(real_type max_step);

    // Find the safety at the current position up to a maximum step distance
    inline CELER_FUNCTION real_type find_safety(real_type max_step);

    // Move to the boundary in preparation for crossing it
    inline CELER_FUNCTION void move_to_boundary(real_type step);

    // Move within the volume
    inline CELER_FUNCTION void move_internal(real_type step);

    // Move within the volume to a specific point
    inline CELER_FUNCTION void move_internal(Real3 const& pos);

    // Cross from one side of the current surface to the other
    inline CELER_FUNCTION void cross_boundary();

    // Change direction
    inline CELER_FUNCTION void set_dir(Real3 const& newdir);

  private:
    //// TYPES ////

    using VgLogVol = VgLogicalVolume<MemSpace::native>;
    using VgPlacedVol = VgPlacedVolume<MemSpace::native>;

    //// DATA ////

    //! Shared/persistent geometry data
    ParamsRef const& params_;
    StateRef const& state_;
    TrackSlotId tid_;

    //// HELPER CLASSES ////

    struct LocalNavData;
    class LocalNav;

    //// HELPER FUNCTIONS ////

    // Get the navigation state for the current volume
    inline CELER_FUNCTION VgNavState& vgstate() const;

    // Get the saved/next navigation state
    inline CELER_FUNCTION VgNavState& vgnext() const;

    // Set the position
    inline CELER_FUNCTION void pos(Real3 const&);

    // Set the direction
    inline CELER_FUNCTION void dir(Real3 const&);

    // Set the persistent geometry status
    inline CELER_FUNCTION void geo_status(GeoStatus);

    // Set the cached normal
    inline CELER_FUNCTION void normal(Real3 const&);

    // Whether the next distance-to-boundary is to a surface
    inline CELER_FUNCTION bool is_next_boundary() const;

    // Get a reference to the current volume instance
    inline CELER_FUNCTION VgPlacedVol const& physical_volume() const;

    // Get a reference to the current volume
    inline CELER_FUNCTION VgLogVol const& logical_volume() const;

    // Create a temporary navigator
    inline CELER_FUNCTION LocalNav make_nav() const;
};

//---------------------------------------------------------------------------//
// LOCAL NAV
// This will be simplified when the upstream NavView supports true Span.
//---------------------------------------------------------------------------//

struct VgBasicTrackView::LocalNavData
{
    NavView::NavSetupT nav_params;
    VgReal3 temp_pos;
    VgReal3 temp_dir;
};

class VgBasicTrackView::LocalNav : public LocalNavData, public vecgeom::NavView
{
  public:
    explicit CELER_FUNCTION LocalNav(VgBasicTrackView const& vtv)
        : LocalNavData{{vtv.params_.scalars.world<MemSpace::native>()},
                       to_vgvector(vtv.pos()),
                       to_vgvector(vtv.dir())}
        , NavView{this->nav_params,
                  vtv.vgstate(),
                  vtv.vgnext(),
                  this->temp_pos,
                  this->temp_dir}
    {
    }
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct from persistent and state data.
 */
CELER_FUNCTION VgBasicTrackView::VgBasicTrackView(
    ParamsRef const& params, StateRef const& states, TrackSlotId tid)
    : params_(params), state_(states), tid_(tid)
{
}

//---------------------------------------------------------------------------//
/*!
 * Construct the state.
 *
 * If a valid parent ID is provided, the state is constructed from a direction
 * and a copy of the parent state.  This is a faster method of creating
 * secondaries from a parent that has just been absorbed, or when filling in an
 * empty track from a parent that is still alive.
 *
 * Otherwise, the state is initialized from a starting location and direction,
 * which is expensive.
 */
CELER_FUNCTION VgBasicTrackView& VgBasicTrackView::operator=(
    Initializer_t const& init)
{
    CELER_EXPECT(is_soft_unit_vector(init.dir));
    this->normal({0, 0, 0});
    this->geo_status(GeoStatus::interior);

    // Copy dir/pos: make_nav currently does array -> vgreal3 conversion
    this->dir(init.dir);
    this->pos(init.pos);
    auto nav = this->make_nav();
    if (init.parent)
    {
        VgBasicTrackView other(params_, state_, init.parent);
        nav.Initialize(
            vecgeom::FullPath{other.opaque_path(), other.is_on_boundary()},
            nav.temp_pos,
            nav.temp_dir);
    }
    else
    {
        nav.Initialize(vecgeom::UnknownPath{}, nav.temp_pos, nav.temp_dir);
    }

    if (CELER_UNLIKELY(nav.IsOutside()))
    {
#if !CELER_DEVICE_COMPILE
        auto msg = CELER_LOG_LOCAL(error);
        msg << "Failed to initialize geometry state at " << repr(this->pos())
            << ' ' << lengthunits::native_label;
#endif
        this->geo_status(GeoStatus::error);
    }
    else if (nav.IsOnBoundary())
    {
        this->geo_status(GeoStatus::boundary_out);
    }

    CELER_ENSURE(this->dir() == to_array(nav.GetDirection()));
    CELER_ENSURE(this->pos() == to_array(nav.GetPosition()));
    return *this;
}

//---------------------------------------------------------------------------//
/*!
 * Get the volume ID in the current cell.
 */
CELER_FORCEINLINE_FUNCTION ImplVolumeId VgBasicTrackView::impl_volume_id() const
{
    CELER_EXPECT(!this->is_outside());
    return id_cast<ImplVolumeId>(this->logical_volume().id());
}

//---------------------------------------------------------------------------//
/*!
 * After 'find_next_step', the next straight-line surface.
 */
CELER_FORCEINLINE_FUNCTION auto VgBasicTrackView::opaque_path() const
    -> OpaquePath
{
    return this->make_nav().GetOpaquePath();
}

//---------------------------------------------------------------------------//
/*!
 * Whether the track is outside the valid geometry region.
 */
CELER_FORCEINLINE_FUNCTION bool VgBasicTrackView::is_outside() const
{
    return this->vgstate().IsOutside();
}

//---------------------------------------------------------------------------//
/*!
 * Whether the track is on the boundary of a volume.
 */
CELER_FORCEINLINE_FUNCTION bool VgBasicTrackView::is_on_boundary() const
{
    return this->vgstate().IsOnBoundary();
}

//---------------------------------------------------------------------------//
/*!
 * Get the current position.
 */
CELER_FORCEINLINE_FUNCTION Real3 const& VgBasicTrackView::pos() const
{
    return state_.pos[tid_];
}

//---------------------------------------------------------------------------//
/*!
 * Get the current direction.
 */
CELER_FORCEINLINE_FUNCTION Real3 const& VgBasicTrackView::dir() const
{
    return state_.dir[tid_];
}

//---------------------------------------------------------------------------//
/*!
 * Get the geometry status.
 *
 * This is \c GeoStatus::error if the last operation failed.
 */
CELER_FORCEINLINE_FUNCTION GeoStatus VgBasicTrackView::geo_status() const
{
    return state_.status[tid_];
}

//---------------------------------------------------------------------------//
/*!
 * Get the surface normal of the boundary the track is currently on.
 *
 * The normal points out of the current volume.
 */
CELER_FORCEINLINE_FUNCTION Real3 const& VgBasicTrackView::normal() const
{
    return state_.normal[tid_];
}

//---------------------------------------------------------------------------//
/*!
 * Find the distance to the next geometric boundary.
 */
CELER_FUNCTION Propagation VgBasicTrackView::find_next_step(real_type max_step)
{
    CELER_EXPECT(!this->is_outside());
    CELER_EXPECT(max_step > 0);

    using Kind = vecgeom::NavFindResultKind;

    auto found = this->make_nav().FindNextBoundary(max_step);

    Propagation result;
    if (found.GetKind() == Kind::hit)
    {
        result.distance = found.GetDistance();
        result.boundary = true;
        CELER_ASSERT(found.GetDistance() < max_step);
    }
    else if (found.GetKind() == Kind::miss)
    {
        result.distance = max_step;
        result.boundary = false;
    }
    else if (found.GetKind() == Kind::reentrant)
    {
        result.distance = 0;
        result.boundary = true;
    }
    else if (CELER_UNLIKELY(found.GetKind() == Kind::error))
    {
#if !CELER_DEVICE_COMPILE
        auto msg = CELER_LOG_LOCAL(debug);
        msg << "Failed to find next step at " << repr(this->pos()) << ' '
            << lengthunits::native_label << " along " << repr(this->dir());
#endif
        this->geo_status(GeoStatus::error);
        result.distance = 0;
        result.boundary = true;
    }
    else
    {
        CELER_ASSERT_UNREACHABLE();
    }

    CELER_ENSURE(result.distance >= 0 && result.distance <= max_step);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Find the safety at the current position up to a maximum distance.
 *
 * The safety within a step is only needed up to the end of the physics step
 * length.
 */
CELER_FUNCTION real_type VgBasicTrackView::find_safety(real_type max_radius)
{
    CELER_EXPECT(!this->is_outside());
    CELER_EXPECT(!this->is_on_boundary());
    CELER_EXPECT(max_radius > 0);

    auto safety = this->make_nav().FindSafety(max_radius);
    CELER_ENSURE(safety >= 0 && safety <= max_radius);
    return safety;
}

//---------------------------------------------------------------------------//
/*!
 * Move to the next boundary but don't cross yet.
 *
 * Note that, unlike the regular move_internal, we allow zero distance in this
 * case since it results in a change in state (though that \em may allow a
 * cycle).
 */
CELER_FUNCTION void VgBasicTrackView::move_to_boundary(real_type dist)
{
    CELER_EXPECT(dist >= 0);
    CELER_EXPECT(!this->is_outside());
    CELER_EXPECT(this->is_next_boundary());

    auto nav = this->make_nav();
    nav.MoveToBoundary(dist);
    this->pos(to_array(nav.GetPosition()));

    // Calculate and cache the normal: VecGeom can't provide it after crossing
    this->normal(to_array(nav.CalcNextNormal()));
    this->geo_status(GeoStatus::boundary_inc);

    CELER_ENSURE(this->is_on_boundary());
}

//---------------------------------------------------------------------------//
/*!
 * Cross from one side of the current surface to the other.
 *
 * The position *must* be on the boundary following a move-to-boundary.
 */
CELER_FUNCTION void VgBasicTrackView::cross_boundary()
{
    CELER_EXPECT(!this->is_outside());
    CELER_EXPECT(this->is_on_boundary());

    if (this->geo_status() == GeoStatus::boundary_inc)
    {
        // Keep the pre-crossing state, since NavView discards it, and mark it
        // (boundary flag cleared) as available for a reentrant crossing
        VgNavState pre = this->vgstate();
        if (this->is_next_boundary())
        {
            this->make_nav().CrossBoundary();
        }
        else
        {
            // Reentrant crossing: swap in the state from before the last
            // crossing
            this->vgstate() = this->vgnext();
            this->vgstate().SetBoundaryState(true);
        }
        this->vgnext() = pre;
        this->vgnext().SetBoundaryState(false);

        // The normal always points out of the current volume
        auto const& n = this->normal();
        this->normal({-n[0], -n[1], -n[2]});
        this->geo_status(GeoStatus::boundary_out);
    }
    // Otherwise the track is heading away from the surface: nothing to do

    CELER_ENSURE(this->is_on_boundary());
}

//---------------------------------------------------------------------------//
/*!
 * Move within the current volume.
 *
 * The straight-line distance *must* be less than the distance to the
 * boundary.
 */
CELER_FUNCTION void VgBasicTrackView::move_internal(real_type dist)
{
    CELER_EXPECT(dist > 0);

    auto nav = this->make_nav();
    nav.MoveInternal(dist);
    this->pos(to_array(nav.GetPosition()));
    this->geo_status(GeoStatus::interior);

    CELER_ENSURE(!this->is_on_boundary());
}

//---------------------------------------------------------------------------//
/*!
 * Move within the current volume to a nearby point.
 *
 * The caller must ensure that the position is "nearby" and within the same
 * volume.
 */
CELER_FUNCTION void VgBasicTrackView::move_internal(Real3 const& pos)
{
    this->pos(pos);
    auto nav = this->make_nav();
    nav.MoveInternal(to_vgvector(pos));
    this->pos(to_array(nav.GetPosition()));
    this->geo_status(GeoStatus::interior);
    CELER_ENSURE(!this->is_on_boundary());
}

//---------------------------------------------------------------------------//
/*!
 * Change the track's direction.
 *
 * This happens after a scattering event or movement inside a magnetic field.
 * It resets the calculated distance-to-boundary.
 */
CELER_FUNCTION void VgBasicTrackView::set_dir(Real3 const& newdir)
{
    CELER_EXPECT(is_soft_unit_vector(newdir));
    auto nav = this->make_nav();
    nav.ChangeDirection(to_vgvector(newdir));
    this->dir(to_array(nav.GetDirection()));
    if (celeritas::is_on_boundary(this->geo_status()))
    {
        // The normal points out of the current volume
        this->geo_status(dot_product(this->dir(), this->normal()) >= 0
                             ? GeoStatus::boundary_inc
                             : GeoStatus::boundary_out);
    }
}

//---------------------------------------------------------------------------//
// PRIVATE MEMBER FUNCTIONS
//---------------------------------------------------------------------------//
/*!
 * Get the navigation state for the current volume.
 */
CELER_FORCEINLINE_FUNCTION VgNavState& VgBasicTrackView::vgstate() const
{
    return state_.state[tid_];
}

//---------------------------------------------------------------------------//
/*!
 * Get the saved/next navigation state.
 */
CELER_FORCEINLINE_FUNCTION VgNavState& VgBasicTrackView::vgnext() const
{
    return state_.next_state[tid_];
}

//---------------------------------------------------------------------------//
/*!
 * Set the position.
 */
CELER_FORCEINLINE_FUNCTION void VgBasicTrackView::pos(Real3 const& pos)
{
    state_.pos[tid_] = pos;
}

//---------------------------------------------------------------------------//
/*!
 * Set the direction.
 */
CELER_FORCEINLINE_FUNCTION void VgBasicTrackView::dir(Real3 const& dir)
{
    state_.dir[tid_] = dir;
}

//---------------------------------------------------------------------------//
/*!
 * Set the persistent geometry status.
 */
CELER_FORCEINLINE_FUNCTION void VgBasicTrackView::geo_status(GeoStatus status)
{
    state_.status[tid_] = status;
}

//---------------------------------------------------------------------------//
/*!
 * Set the cached normal.
 */
CELER_FORCEINLINE_FUNCTION void VgBasicTrackView::normal(Real3 const& n)
{
    state_.normal[tid_] = n;
}

//---------------------------------------------------------------------------//
/*!
 * Whether the calculated next step will take track to next boundary.
 */
CELER_FORCEINLINE_FUNCTION bool VgBasicTrackView::is_next_boundary() const
{
    return this->vgnext().IsOnBoundary();
}

//---------------------------------------------------------------------------//
/*!
 * Get a reference to the current volume.
 */
CELER_FUNCTION auto VgBasicTrackView::physical_volume() const
    -> VgPlacedVol const&
{
    VgPlacedVol const* physvol_ptr = this->vgstate().Top();
    CELER_ENSURE(physvol_ptr);
    return *physvol_ptr;
}

//---------------------------------------------------------------------------//
/*!
 * Get a reference to the current volume, or to world volume if outside.
 */
CELER_FORCEINLINE_FUNCTION auto VgBasicTrackView::logical_volume() const
    -> VgLogVol const&
{
    return *this->physical_volume().GetLogicalVolume();
}

// Create a temporary navigator
CELER_FUNCTION auto VgBasicTrackView::make_nav() const -> LocalNav
{
    return LocalNav{*this};
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
