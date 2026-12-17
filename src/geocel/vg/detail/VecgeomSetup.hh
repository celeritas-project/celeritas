//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/vg/detail/VecgeomSetup.hh
//---------------------------------------------------------------------------//
#pragma once

#include <VecGeom/base/Config.h>

#if defined(VECGEOM_NAVIGATION_INDEXED_BVH)
#    include <VecGeom/base/IndexedBVH.h>
#else
#    include <VecGeom/base/BVH.h>
#endif

#include "corecel/Config.hh"

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "corecel/cont/Span.hh"
#include "corecel/sys/ThreadId.hh"
#include "geocel/vg/VecgeomTypes.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
#if CELERITAS_VECGEOM_VERSION >= 0x020300
// Since VecGeom 2.3 there is no separate namespace for the device types
namespace vgdevice = ::vecgeom;
#else
namespace vgdevice = ::vecgeom::cuda;
#endif

#if defined(VECGEOM_NAVIGATION_INDEXED_BVH)
using DeviceBVH_t = vgdevice::IndexedBVH<vgbvh_real_type>;
#elif CELERITAS_VECGEOM_VERSION >= 0x020000
using DeviceBVH_t = vgdevice::BVH<vgbvh_real_type>;
#else
using DeviceBVH_t = vgdevice::BVH;
#endif

//---------------------------------------------------------------------------//
/*!
 * Pointers to device data, obtained from a kernel launch or from runtime.
 *
 * The \c kernel data is copied from inside a kernel to global heap memory, and
 * thence to this result. The \c symbol data is copied via the CUDA/HIP
 * \c MemcpyFromSymbol runtime function.
 */
template<class T>
struct DevicePointers
{
    T* kernel{nullptr};
    T* symbol{nullptr};
};

//---------------------------------------------------------------------------//
// Get pointers to the device BVH after setup, for consistency checking
DevicePointers<detail::DeviceBVH_t const> bvh_pointers_device();

//---------------------------------------------------------------------------//
// Get pointers to the global nav index after setup, for consistency checking
DevicePointers<VgNavIndex const> navindex_pointers_device();

//---------------------------------------------------------------------------//
// Check consistency of BVH pointers for device data in vecgeom 2.x
void check_other_device_pointers();

//---------------------------------------------------------------------------//
// Default-initialize navigation state because DeviceVector doesn't
void init_navstate_device(Span<VgNavState> nav, StreamId);

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
#if !CELER_USE_DEVICE
inline DevicePointers<DeviceBVH_t const> bvh_pointers_device()
{
    CELER_ASSERT_UNREACHABLE();
}

inline DevicePointers<VgNavIndex const> navindex_pointers_device()
{
    CELER_ASSERT_UNREACHABLE();
}

inline void check_other_device_pointers()
{
    CELER_ASSERT_UNREACHABLE();
}

#endif

#if !CELER_USE_DEVICE || CELER_VGNAV != CELER_VGNAV_TUPLE
inline void init_navstate_device(Span<VgNavState>, StreamId)
{
    // Null-op: not navtuple or device not enabled
}
#endif

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
