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
#include "corecel/data/Collection.hh"
#include "celeritas/Types.hh"
#include "celeritas/optical/Types.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
//! Exiting directions of one incident angular bin
using LookupTableBin = ItemRange<LookupTableDirection>;

//---------------------------------------------------------------------------//
/*!
 * Look-up table of a surface interaction.
 *
 * The incidence angle range from zero to a quarter turn is divided into
 * \em N uniform incident angular bins. The \c reflectivity has the
 * probability of reflection of each bin, a range in the
 * \c LookupTableInteractionData::reals collection. The \c reflection and
 * \c transmission members each have one \c LookupTableBin per incident
 * angular bin: a range in the \c LookupTableInteractionData::directions
 * collection. The \c LookupTableInteractionData::bins collection holds
 * these ranges, so a member is a range (one item per bin) of ranges. Every
 * reflection bin holds a direction; a transmission bin may be empty where the
 * reflectivity is one. An empty \c transmission member means the table has no
 * transmission data.
 */
struct LookupTableRecord
{
    ItemRange<real_type> reflectivity;
    ItemRange<LookupTableBin> reflection;
    ItemRange<LookupTableBin> transmission;

    //! Whether the record is assigned
    explicit CELER_FUNCTION operator bool() const
    {
        return !reflection.empty() && reflectivity.size() == reflection.size()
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
    SurfaceItems<LookupTableId> table_ids;
    TableItems<LookupTableRecord> tables;

    //! Reflectivity of each bin of each table
    Items<real_type> reals;
    //! Ranges of \c directions for each bin of each table
    Items<LookupTableBin> bins;
    Items<LookupTableDirection> directions;

    //// METHODS ////

    //! Whether data are assigned and valid
    explicit CELER_FUNCTION operator bool() const
    {
        return !table_ids.empty() && !tables.empty() && !reals.empty()
               && !bins.empty() && !directions.empty();
    }

    //! Assign from another set of data
    template<Ownership W2, MemSpace M2>
    LookupTableInteractionData<W, M>& operator=(
        LookupTableInteractionData<W2, M2> const& other)
    {
        CELER_EXPECT(other);
        table_ids = other.table_ids;
        tables = other.tables;
        reals = other.reals;
        bins = other.bins;
        directions = other.directions;
        CELER_ENSURE(*this);
        return *this;
    }
};

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
