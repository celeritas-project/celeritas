//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/io/detail/ImportDataConverter.cc
//---------------------------------------------------------------------------//
#include "ImportDataConverter.hh"

#include "corecel/Assert.hh"
#include "celeritas/UnitTypes.hh"

#include "../ImportData.hh"
#include "../ImportUnits.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Construct with a unit system.
 */
ImportDataConverter::ImportDataConverter(UnitSystem usys)
    : usys_{usys}
    , len_(native_value_from(usys_, ImportUnits::len))
    , numdens_(native_value_from(usys_, ImportUnits::inv_len_cb))
    , time_(native_value_from(usys_, ImportUnits::time))
    , xs_(native_value_from(usys_, ImportModelMaterial::xs_units))
{
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportData* data)
{
    for (auto& p : data->particles)
    {
        (*this)(&p);
    }

    for (auto& m : data->geo_materials)
    {
        (*this)(&m);
    }

    for (auto& m : data->phys_materials)
    {
        (*this)(&m);
    }

    for (auto& m : data->optical_materials)
    {
        (*this)(&m);
    }

    for (auto& p : data->processes)
    {
        (*this)(&p);
    }

    for (auto& m : data->msc_models)
    {
        (*this)(&m);
    }

    (*this)(&data->em_options);

    // NOTE: optical data is not currently stored into ROOT so no
    // conversion needs to be done

    data->units = units::NativeTraits::label();
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportElement* data)
{
    CELER_EXPECT(data);
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(inp::EmPhysicsOptions* data)
{
    CELER_EXPECT(data);
    data->eloss.light.min_range *= len_;
    data->eloss.heavy.min_range *= len_;
    data->msc.lambda_limit *= len_;
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportGeoMaterial* data)
{
    CELER_EXPECT(data);

    data->number_density *= numdens_;
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportPhysMaterial* data)
{
    CELER_EXPECT(data);

    for (auto& [pdg, cut] : data->pdg_cutoffs)
    {
        cut.range *= len_;
    }
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportOpticalMaterial* data)
{
    CELER_EXPECT(data);

    // No conversions currently needed for optical material properties
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportModelMaterial* data)
{
    CELER_EXPECT(data);

    for (auto& xs_grid : data->micro_xs)
    {
        for (double& xs : xs_grid.y)
        {
            xs *= xs_;
        }
    }
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportModel* data)
{
    CELER_EXPECT(data);

    for (auto& mm : data->materials)
    {
        (*this)(&mm);
    }
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportMscModel* data)
{
    CELER_EXPECT(data);

    (*this)(&data->xs_table);
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(inp::Particle* data)
{
    CELER_EXPECT(data);

    data->decay_constant /= time_;
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportPhysicsTable* data)
{
    CELER_EXPECT(data);

    if (!*data)
    {
        // Empty table: units may not be set
        return;
    }

    // The grid x values are log(E/MeV), and energy is always in MeV, so they
    // never need conversion
    CELER_VALIDATE(data->x_units == ImportUnits::mev,
                   << "unexpected physics table x units '"
                   << to_cstring(data->x_units) << "' (expected '"
                   << to_cstring(ImportUnits::mev) << "')");

    if (double const units = native_value_from(usys_, data->y_units);
        units != 1)
    {
        for (auto& v : data->grids)
        {
            for (auto& yval : v.y)
            {
                yval *= units;
            }
        }
    }
}

//---------------------------------------------------------------------------//
void ImportDataConverter::operator()(ImportProcess* data)
{
    CELER_EXPECT(data);

    for (auto& m : data->models)
    {
        (*this)(&m);
    }

    (*this)(&data->lambda);
    (*this)(&data->lambda_prim);
    (*this)(&data->dedx);
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
