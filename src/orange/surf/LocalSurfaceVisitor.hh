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

    // Data pointers (native memspace)
    SurfaceType const* surface_types_{nullptr};
    SurfacesRecord::RealId const* real_ids_{nullptr};
    real_type const* reals_{nullptr};

    // Data offsets
    size_type surface_types_offset_{0};
    size_type real_ids_offset_{0};

    // Data sizes for bounds checking
    size_type surface_types_size_;
    size_type real_ids_size_;
    size_type reals_size_;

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
    : surface_types_{params.surface_types.data()}
    , real_ids_{params.real_ids.data()}
    , reals_{params.reals.data()}
    , surface_types_offset_{local_surfaces.types.offset()}
    , real_ids_offset_{local_surfaces.data_offsets.offset()}
{
    if constexpr (CELERITAS_DEBUG)
    {
        surface_types_size_ = local_surfaces.size();
        real_ids_size_ = params.real_ids.size();
        reals_size_ = params.reals.size();
    }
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
    CELER_EXPECT(id < surface_types_size_);

    // Apply type-deleted functor based on type
    return visit_surface_type(
        [this, &func, id](auto s_traits) {
            // Call the user-provided action using the reconstructed surface
            using S = typename decltype(s_traits)::type;
            return func(this->make_surface<S>(id));
        },
        ldg(surface_types_ + surface_types_offset_ + id.unchecked_get()));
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
    CELER_ASSERT(real_ids_offset_ + id.unchecked_get() < real_ids_size_);
    RealIdT offset = ldg(real_ids_ + real_ids_offset_ + id.unchecked_get());
    constexpr size_type size{T::StorageSpan::extent};
    CELER_ASSERT(offset + size <= reals_size_);
    auto storage_span = typename Reals::SpanConstT{reals_ + *offset, size};
    // Convert to a statically sized span using the first() member template
    // function, then construct a surface, for LdgSpan to work correctly.
    return T{storage_span.template first<size>()};
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
