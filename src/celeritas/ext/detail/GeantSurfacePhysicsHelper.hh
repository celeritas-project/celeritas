//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantSurfacePhysicsHelper.hh
//---------------------------------------------------------------------------//
#pragma once

#include <ostream>
#include <G4LogicalSurface.hh>
#include <G4OpticalSurface.hh>

#include "geocel/GeantGeoParams.hh"
#include "geocel/Types.hh"

#include "GeantMaterialPropertyGetter.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Helper class to load optical surface properties.
 *
 * Used by \c GeantSurfacePhysicsLoader .
 */
class GeantSurfacePhysicsHelper
{
  public:
    // Construct with SurfaceId; this expects a valid GeantGeoParams
    explicit inline GeantSurfacePhysicsHelper(SurfaceId sid);

    //! True if optical surface properties are attached
    explicit operator bool() const { return surface_ != nullptr; }

    // Get optical surface id
    SurfaceId surface_id() const { return sid_; }

    // Get Geant4 optical surface
    inline G4OpticalSurface const& surface() const;

    // Access the raw property getter for this surface
    GeantMaterialPropertyGetter const& property_getter() const
    {
        CELER_ASSERT(*this);
        return get_property_;
    }

    //! Write surface name and surface id to a stream
    friend std::ostream& operator<<(std::ostream& os,
                                    GeantSurfacePhysicsHelper const& h)
    {
        os << h.property_getter()
           << " (surface id=" << h.surface_id().unchecked_get() << ")";
        return os;
    }

  private:
    SurfaceId sid_;
    G4OpticalSurface const* surface_;
    GeantMaterialPropertyGetter get_property_;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct with valid SurfaceId. A GeantGeoParams in a valid state is also
 * required.
 */
GeantSurfacePhysicsHelper::GeantSurfacePhysicsHelper(SurfaceId sid) : sid_(sid)
{
    CELER_EXPECT(sid_);
    auto geo = celeritas::global_geant_geo().lock();
    CELER_ASSERT(geo);
    auto const* g4log_surf = geo->id_to_geant(sid);
    CELER_ASSERT(g4log_surf);
    auto* g4surf_prop = g4log_surf->GetSurfaceProperty();
    CELER_ASSERT(g4surf_prop);
    surface_ = dynamic_cast<G4OpticalSurface*>(g4surf_prop);
    if (surface_)
    {
        // The surface may not be an optical surface, or it might have no
        // properties
        get_property_ = GeantMaterialPropertyGetter{
            surface_->GetMaterialPropertiesTable(), surface_->GetName()};
    }
}

//---------------------------------------------------------------------------//
/*!
 * Get Geant4 optical surface.
 */
G4OpticalSurface const& GeantSurfacePhysicsHelper::surface() const
{
    CELER_ASSERT(*this);
    return *surface_;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
