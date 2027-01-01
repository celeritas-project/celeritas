//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/surf/LocalSurfaceVisitor.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Config.hh"

#include "corecel/Types.hh"
#include "corecel/data/Ldg.hh"
#include "orange/OrangeData.hh"

#include "SurfaceTypeTraits.hh"

#include "detail/AllSurfaces.hh"  // IWYU pragma: keep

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

  private:
    //// TYPES ////

    template<class T>
    using Items = Collection<T, Ownership::const_reference, MemSpace::native>;
    using Reals = Items<real_type>;

    //// DATA ////

    // Reference to the params (in kernel parameter/constant memory): the data
    // base pointers are reloaded on demand rather than kept live in registers,
    // which causes local memory spills in register-limited kernels
    ParamsRef const& params_;

    // Offsets into the surface data for the local unit
    size_type surface_types_offset_;
    size_type real_ids_offset_;

#if CELERITAS_DEBUG
    // Size of local surfaces for bounds checking
    size_type surfaces_size_{0};
#endif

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
    : params_{params}
    , surface_types_offset_{local_surfaces.types.offset()}
    , real_ids_offset_{local_surfaces.data_offsets.offset()}
{
#if CELERITAS_DEBUG
    surfaces_size_ = local_surfaces.size();
#endif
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
#    if CELERITAS_DEBUG
    CELER_EXPECT(id < surfaces_size_);
#    endif

    // Apply type-deleted functor based on type
    return visit_surface_type(
        [this, &func, id](auto s_traits) {
            // Call the user-provided action using the reconstructed surface
            using S = typename decltype(s_traits)::type;
            return func(this->make_surface<S>(id));
        },
        ldg(params_.surface_types.data().get() + surface_types_offset_
            + id.unchecked_get()));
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
    CELER_ASSERT(real_ids_offset_ + id.unchecked_get()
                 < params_.real_ids.size());
    RealIdT offset = ldg(
        params_.real_ids.data().get() + real_ids_offset_ + id.unchecked_get());
    constexpr size_type size{T::StorageSpan::extent};
    CELER_ASSERT(offset + size <= params_.reals.size());
    auto storage_span =
        typename Reals::SpanConstT{params_.reals.data().get() + *offset, size};
    // Convert to a statically sized span using the first() member template
    // function, then construct a surface, for LdgSpan to work correctly.
    return T{storage_span.template first<size>()};
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
