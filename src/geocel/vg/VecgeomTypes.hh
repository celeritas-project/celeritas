//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/vg/VecgeomTypes.hh
//---------------------------------------------------------------------------//
#pragma once

#include <type_traits>
#include <VecGeom/base/Global.h>
#include <VecGeom/navigation/NavStateFwd.h>
#include <VecGeom/volumes/PlacedVolume.h>

#include "corecel/Config.hh"

#include "corecel/Macros.hh"
#include "corecel/OpaqueId.hh"
#include "corecel/Types.hh"

#if CELERITAS_VECGEOM_VERSION >= 0x020300
#    include <VecGeom/base/Device.h>
#    include <VecGeom/volumes/VolumesFwd.h>
#else
#    include <VecGeom/base/Cuda.h>
#endif

#define CELER_VGNAV_TUPLE 1
#define CELER_VGNAV_INDEX 2
#define CELER_VGNAV_PATH 3

#if defined(VECGEOM_USE_NAVTUPLE)
#    define CELER_VGNAV CELER_VGNAV_TUPLE
#elif defined(VECGEOM_USE_NAVINDEX)
#    define CELER_VGNAV CELER_VGNAV_INDEX
#else
#    define CELER_VGNAV CELER_VGNAV_PATH
#endif

#ifdef VECGEOM_SINGLE_PRECISION
static_assert(CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_FLOAT);
#else
static_assert(CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_DOUBLE);
#endif

namespace vecgeom
{
#if CELERITAS_VECGEOM_VERSION >= 0x020000
template<vecgeom::uint MD>
struct NavTuple;
class NavStateTuple;
#endif
#if CELERITAS_VECGEOM_VERSION < 0x020300
VECGEOM_HOST_FORWARD_DECLARE(class LogicalVolume;);
VECGEOM_DEVICE_FORWARD_DECLARE(class LogicalVolume;);
VECGEOM_HOST_FORWARD_DECLARE(class VPlacedVolume;);
VECGEOM_DEVICE_FORWARD_DECLARE(class VPlacedVolume;);
VECGEOM_HOST_FORWARD_DECLARE(template<class T> class Vector3D;);
VECGEOM_DEVICE_FORWARD_DECLARE(template<class T> class Vector3D;);
#endif
}  // namespace vecgeom

namespace celeritas
{
//---------------------------------------------------------------------------//

using VgPlacedVolumeInt = int;

#if CELERITAS_VECGEOM_VERSION >= 0x020000
using vg_real_type = vecgeom::Precision;
#else
using vg_real_type = ::Precision;
#endif

#if defined(VECGEOM_BVH_SINGLE) || defined(__DOXYGEN__)
using vgbvh_real_type = float;
#else
using vgbvh_real_type = double;
#endif

#if CELERITAS_VECGEOM_VERSION >= 0x020000
// Allow trivial copying of tuple between device/host
template<vecgeom::uint MD>
struct IsTriviallyCopyable<vecgeom::NavTuple<MD>> : std::true_type
{
};

// Allow trivial copying of *state* between device/host
template<>
struct IsTriviallyCopyable<vecgeom::NavStateTuple> : std::true_type
{
};
#endif

//---------------------------------------------------------------------------//
// LOW-LEVEL TYPES
//---------------------------------------------------------------------------//

//! VecGeom::VPlacedVolume::id is unsigned int
using VgVolumeInstanceId = OpaqueId<struct VecgeomPlacedVolume_,
                                    std::make_unsigned_t<VgPlacedVolumeInt>>;

//---------------------------------------------------------------------------//
// VOLUME/VECTOR TYPES
//---------------------------------------------------------------------------//

#if CELERITAS_VECGEOM_VERSION >= 0x020300
//! Convert a Celeritas memory space to the VecGeom one
CELER_CONSTEXPR_FUNCTION vecgeom::MemSpace to_vgmemspace(MemSpace m)
{
    static_assert(static_cast<int>(vecgeom::MemSpace::host)
                      == static_cast<int>(MemSpace::host)
                  && static_cast<int>(vecgeom::MemSpace::device)
                         == static_cast<int>(MemSpace::device));
    return static_cast<vecgeom::MemSpace>(m);
}

// Since VecGeom 2.3 the volume classes are templates on the memory space and
// vectors have the same type on host and device
template<MemSpace M>
using VgLogicalVolume = vecgeom::LogicalVolumeT<to_vgmemspace(M)>;

template<MemSpace M>
using VgPlacedVolume = vecgeom::VPlacedVolumeT<to_vgmemspace(M)>;

template<class T, MemSpace M>
using VgVector3 = vecgeom::Vector3D<T>;
#else
template<MemSpace M>
using VgLogicalVolume
    = MemSpaceCond_t<M, vecgeom::cxx::LogicalVolume, vecgeom::cuda::LogicalVolume>;

template<MemSpace M>
using VgPlacedVolume
    = MemSpaceCond_t<M, vecgeom::cxx::VPlacedVolume, vecgeom::cuda::VPlacedVolume>;

template<class T, MemSpace M>
using VgVector3
    = MemSpaceCond_t<M, vecgeom::cxx::Vector3D<T>, vecgeom::cuda::Vector3D<T>>;
#endif

using VgReal3 = VgVector3<vg_real_type, MemSpace::native>;

//---------------------------------------------------------------------------//
// NAVIGATION TYPES
//---------------------------------------------------------------------------//

#if CELERITAS_VECGEOM_VERSION >= 0x020000
using VgNavIndex = vecgeom::NavIndex_t;
#else
using VgNavIndex = ::NavIndex_t;
#endif

/*!
 * VecGeom navigation state.
 *
 * This is \c NavStateTuple or \c NavStateIndex (VecGeom 2) or \c
 * NavStateIndex or \c NavStatePath (VecGeom 1). The index and tuple states
 * are stored directly in Celeritas state collections and include the boundary
 * flag and last-exited state.
 */
using VgNavState = vecgeom::NavigationState;

//---------------------------------------------------------------------------//
// CONVERSION FUNCTIONS
//---------------------------------------------------------------------------//
/*!
 * Create a Vector3D from a length-3 array.
 */
template<class T>
inline CELER_FUNCTION auto to_vgvector(Array<T, 3> const& a)
    -> VgVector3<T, MemSpace::native>
{
    return {a[0], a[1], a[2]};
}

//---------------------------------------------------------------------------//
/*!
 * Create a length-3 array from a VecGeom vector.
 */
template<class T>
inline CELER_FUNCTION auto to_array(vecgeom::Vector3D<T> const& vgv)
    -> Array<T, 3>
{
    return {vgv[0], vgv[1], vgv[2]};
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
