//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/surf/LocalSurfaceVisitor.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"
#include "corecel/math/Algorithms.hh"
#include "orange/OrangeData.hh"

#include "SurfaceTypeTraits.hh"

#include "detail/AllSurfaces.hh"
#include "detail/AnyPlaneAligned.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Apply a functor to a type-deleted local surface.
 *
 * An instance of this class is like \c std::visit but accepting a
 * \c LocalSurfaceId rather than a \c std::variant .
 *
 * Example: \code
 LocalSurfaceVisitor visit_surface{params_};
 auto sense = visit_surface(
    [&pos](auto const& s) { return s.calc_sense(pos); },
    surface_id);
 \endcode
 */
class LocalSurfaceVisitor
{
  public:
    //!@{
    //! \name Type aliases
    using ParamsRef = NativeCRef<OrangeParamsData>;
    //!@}

  public:
    // Construct from ORANGE params and surfaces redord
    inline CELER_FUNCTION LocalSurfaceVisitor(
        ParamsRef const& params, SurfacesRecord const& local_surfaces);

    // Construct from ORANGE params and simple unit ID
    inline CELER_FUNCTION LocalSurfaceVisitor(ParamsRef const& params,
                                              SimpleUnitId unit);

    // Apply the function to the surface specified by the given ID
    template<class F>
    inline CELER_FUNCTION decltype(auto) operator()(F&& typed_visitor,
                                                    LocalSurfaceId t);

    // Apply the function, with one shared path for px/py/pz planes on device
    template<class F>
    inline CELER_FUNCTION decltype(auto) visit_aligned_fast(F&& typed_visitor,
                                                            LocalSurfaceId t);

  private:
    //// TYPES ////

    template<class T>
    using Items = Collection<T, Ownership::const_reference, MemSpace::native>;
    using Reals = Items<real_type>;

    //// DATA ////

    ParamsRef const& params_;
    SurfacesRecord const& surfaces_;

    //// HELPER FUNCTIONS ////

    // Construct a surface from a data offset
    template<class T>
    inline CELER_FUNCTION T make_surface(LocalSurfaceId data_offset) const;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct from ORANGE data and local surfaces.
 *
 * This is meant to be called from inside a simple unit tracker.
 */
CELER_FORCEINLINE_FUNCTION LocalSurfaceVisitor::LocalSurfaceVisitor(
    ParamsRef const& params, SurfacesRecord const& local_surfaces)
    : params_{params}, surfaces_{local_surfaces}
{
}

//---------------------------------------------------------------------------//
/*!
 * Construct from ORANGE data with surfaces from a simple unit.
 */
CELER_FORCEINLINE_FUNCTION LocalSurfaceVisitor::LocalSurfaceVisitor(
    ParamsRef const& params, SimpleUnitId unit)
    : LocalSurfaceVisitor{params, params.simple_units[unit].surfaces}
{
}

#if !defined(__DOXYGEN__) || __DOXYGEN__ > 0x010908
//---------------------------------------------------------------------------//
/*!
 * Apply the function to the surface specified by the given ID.
 */
template<class F>
CELER_FUNCTION decltype(auto) LocalSurfaceVisitor::operator()(
    F&& func, LocalSurfaceId id)
{
    CELER_EXPECT(id < surfaces_.size());

    // Apply type-deleted functor based on type
    return visit_surface_type(
        [this, &func, id](auto s_traits) {
            // Call the user-provided action using the reconstructed surface
            using S = typename decltype(s_traits)::type;
            return func(this->make_surface<S>(id));
        },
        params_.surface_types[surfaces_.types[id]]);
}

//---------------------------------------------------------------------------//
/*!
 * Apply the function, sharing one path for all axis-aligned planes on device.
 *
 * On device, px, py and pz surfaces are all passed as
 * \c detail::AnyPlaneAligned so that threads on planes of different axes do
 * not diverge. On host each surface keeps its own type, which is faster there.
 * The functor must accept \c detail::AnyPlaneAligned as well as every
 * surface type and must treat it exactly like \c PlaneAligned<T> .
 */
template<class F>
CELER_FUNCTION decltype(auto) LocalSurfaceVisitor::visit_aligned_fast(
    F&& func, LocalSurfaceId id)
{
    CELER_EXPECT(id < surfaces_.size());

    static_assert(static_cast<int>(SurfaceType::px) == 0
                  && static_cast<int>(SurfaceType::py) == 1
                  && static_cast<int>(SurfaceType::pz) == 2);
    SurfaceType const st = params_.surface_types[surfaces_.types[id]];
#    if CELER_DEVICE_COMPILE
    if (static_cast<unsigned int>(st) <= 2u)
    {
        // Same storage as PlaneAligned<T>: one real, the plane position
        auto offset = params_.real_ids[surfaces_.data_offsets[id]];
        return func(detail::AnyPlaneAligned{static_cast<unsigned int>(st),
                                            params_.reals[offset]});
    }
#    endif
    return visit_surface_type(
        [this, &func, id](auto s_traits) {
            using S = typename decltype(s_traits)::type;
            return func(this->make_surface<S>(id));
        },
        st);
}
#endif

//---------------------------------------------------------------------------//
// PRIVATE HELPER FUNCTIONS
//---------------------------------------------------------------------------//
/*!
 * Construct a surface of a given type using the data at a specific ID.
 */
template<class T>
CELER_FUNCTION T LocalSurfaceVisitor::make_surface(LocalSurfaceId id) const
{
    using RealIdT = Reals::ItemIdT;
    using RealRangeT = Reals::ItemRangeT;
    RealIdT offset = params_.real_ids[surfaces_.data_offsets[id]];
    constexpr size_type size{T::StorageSpan::extent};
    CELER_ASSERT(offset + size <= params_.reals.size());
    auto storage_span = params_.reals[RealRangeT{offset, offset + size}];
    // Convert to a statically sized span using the first() member template
    // function, then construct a surface, for LdgSpan to work correctly.
    return T{storage_span.template first<size>()};
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
