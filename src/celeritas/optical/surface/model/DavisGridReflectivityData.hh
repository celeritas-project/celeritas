//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/DavisGridReflectivityData.hh
//! \sa test/celeritas/optical/DavisGridReflectivityModel.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/data/Collection.hh"
#include "corecel/grid/UniformGridData.hh"
#include "celeritas/Types.hh"
#include "celeritas/optical/Types.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Reflectivity of one surface as a function of incidence angle.
 *
 * The \c incident_polar grid has \em N + 1 points (bin edges) in radians, and
 * \c reflectivity has the \em N probabilities of reflection, one per bin.
 */
struct DavisGridReflectivityRecord
{
    UniformGridData incident_polar;
    ItemRange<real_type> reflectivity;

    //! Whether the record is assigned and consistent
    explicit CELER_FUNCTION operator bool() const
    {
        return incident_polar && reflectivity.size() + 1 == incident_polar.size;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Storage for Davis grid reflectivity data.
 */
template<Ownership W, MemSpace M>
struct DavisGridReflectivityData
{
    //!@{
    //! \name Type aliases
    template<class T>
    using Items = Collection<T, W, M>;

    template<class T>
    using SurfaceItems = Collection<T, W, M, SubModelId>;
    //!@}

    //// DATA ////

    //! Per-surface incidence angle grid and reflectivity range
    SurfaceItems<DavisGridReflectivityRecord> surfaces;

    //! Backend storage
    Items<real_type> reals;

    //// METHODS ////

    //! True if assigned
    explicit CELER_FUNCTION operator bool() const
    {
        return !surfaces.empty() && !reals.empty();
    }

    //! Assign from another set of data
    template<Ownership W2, MemSpace M2>
    DavisGridReflectivityData& operator=(
        DavisGridReflectivityData<W2, M2> const& other)
    {
        CELER_EXPECT(other);
        surfaces = other.surfaces;
        reals = other.reals;
        return *this;
    }
};

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
