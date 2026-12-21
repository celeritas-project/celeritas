//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/model/LookupTableInteractionData.hh
//! \sa test/celeritas/optical/LookupTableInteractionModel.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Array.hh"
#include "corecel/data/Collection.hh"
#include "corecel/grid/UniformGridData.hh"
#include "celeritas/Types.hh"
#include "celeritas/optical/Types.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
//! Azimuth and polar angle (both in turns) of a sampled photon, stored
//! in single precision regardless of \c real_type because a table holds
//! millions of directions
using LookupTableDirection = Array<float, 2>;

//---------------------------------------------------------------------------//
/*!
 * The directions of one bin of a table, and their weights.
 *
 * The directions are equally likely if \c cdf is empty. Otherwise \c cdf has
 * one entry per direction, the cumulative probability of the directions up to
 * and including that one.
 */
struct LookupTableList
{
    ItemRange<LookupTableDirection> directions;
    ItemRange<real_type> cdf;
};

//---------------------------------------------------------------------------//
/*!
 * Look-up table of a surface interaction.
 *
 * The \c incident_polar grid has \em N bins (\em N + 1 grid points) uniform
 * in the incidence polar angle (radians). The \c reflection and
 * \c transmission members each have one \em list of directions per bin. A
 * list (\c LookupTableList ) is a range in the
 * \c LookupTableInteractionData::directions collection and a range of
 * cumulative probabilities, and the \c LookupTableInteractionData::lists
 * collection holds the lists, so a member is a range with one list per bin.
 * Every reflection list holds a direction; a transmission list may be empty
 * for a bin that is never transmitted. An empty \c transmission member means
 * the table has no transmission data.
 */
struct LookupTableRecord
{
    UniformGridData incident_polar;
    ItemRange<LookupTableList> reflection;
    ItemRange<LookupTableList> transmission;

    //! Whether the record is assigned
    explicit CELER_FUNCTION operator bool() const
    {
        return incident_polar && reflection.size() == incident_polar.size - 1
               && (transmission.empty()
                   || transmission.size() == reflection.size());
    }
};

//---------------------------------------------------------------------------//
/*!
 * Storage for the look-up-table interaction model.
 */
template<Ownership W, MemSpace M>
struct LookupTableInteractionData
{
    //!@{
    //! \name Type aliases
    template<class T>
    using Items = Collection<T, W, M>;
    template<class T>
    using SurfaceItems = Collection<T, W, M, SubModelId>;
    template<class T>
    using TableItems = Collection<T, W, M, LookupTableId>;
    //!@}

    //// DATA ////

    //! Table used by each surface
    SurfaceItems<LookupTableId> surfaces;
    TableItems<LookupTableRecord> tables;

    //! Lists for each bin of each table
    Items<LookupTableList> lists;
    Items<LookupTableDirection> directions;
    //! Cumulative probabilities referenced by the lists
    Items<real_type> reals;

    //// METHODS ////

    //! Whether data are assigned and valid
    explicit CELER_FUNCTION operator bool() const
    {
        return !surfaces.empty() && !tables.empty() && !lists.empty()
               && !directions.empty();
    }

    //! Assign from another set of data
    template<Ownership W2, MemSpace M2>
    LookupTableInteractionData<W, M>& operator=(
        LookupTableInteractionData<W2, M2> const& other)
    {
        CELER_EXPECT(other);
        surfaces = other.surfaces;
        tables = other.tables;
        lists = other.lists;
        directions = other.directions;
        reals = other.reals;
        CELER_ENSURE(*this);
        return *this;
    }
};

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
