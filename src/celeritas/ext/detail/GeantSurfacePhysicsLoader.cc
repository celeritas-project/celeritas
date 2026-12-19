//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantSurfacePhysicsLoader.cc
//---------------------------------------------------------------------------//
#include "GeantSurfacePhysicsLoader.hh"

#include <sstream>
#include <string>
#include <vector>
#include <G4LogicalSurface.hh>
#include <G4OpticalSurface.hh>
#include <G4Version.hh>

#include "corecel/Assert.hh"
#include "corecel/inp/Grid.hh"
#include "corecel/io/Join.hh"
#include "corecel/io/Logger.hh"

#include "DavisTableBuilder.hh"
#include "GeantSurfacePhysicsHelper.hh"
#include "LbnlTableBuilder.hh"

using G4ST = G4SurfaceType;
using G4OSF = G4OpticalSurfaceFinish;
using G4OSM = G4OpticalSurfaceModel;

namespace celeritas
{
namespace detail
{
namespace
{
//---------------------------------------------------------------------------//
// HELPER FUNCTIONS
//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to the \c G4OpticalSurfaceModel selection.
 */
char const* to_cstring(G4OpticalSurfaceModel value)
{
#define GSPL_OSM_PAIR(ENUMVALUE) \
    { \
        G4OSM::ENUMVALUE, #ENUMVALUE \
    }

    static std::unordered_map<G4OSM, char const*> const names = {
        GSPL_OSM_PAIR(glisur),
        GSPL_OSM_PAIR(unified),
        GSPL_OSM_PAIR(LUT),
        GSPL_OSM_PAIR(DAVIS),
        GSPL_OSM_PAIR(dichroic),
    };

    if (auto iter = names.find(value); iter != names.end())
    {
        return names.find(value)->second;
    }
    return "UNKNOWN";

#undef GSPL_OSM_PAIR
}

//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to the \c G4SurfaceType selection.
 */
char const* to_cstring(G4SurfaceType value)
{
#define GSPL_ST_PAIR(ENUMVALUE) \
    { \
        G4ST::ENUMVALUE, #ENUMVALUE \
    }

    static std::unordered_map<G4ST, char const*> const names = {
        GSPL_ST_PAIR(dielectric_metal),
        GSPL_ST_PAIR(dielectric_dielectric),
        GSPL_ST_PAIR(dielectric_LUT),
        GSPL_ST_PAIR(dielectric_LUTDAVIS),
        GSPL_ST_PAIR(dielectric_dichroic),
        GSPL_ST_PAIR(firsov),
        GSPL_ST_PAIR(x_ray),
#if G4VERSION_NUMBER >= 1110
        GSPL_ST_PAIR(coated),
#endif
    };
    if (auto iter = names.find(value); iter != names.end())
    {
        return names.find(value)->second;
    }
    return "UNKNOWN";

#undef GSPL_ST_PAIR
}

//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to the \c G4OpticalSurfaceFinish selection.
 */
char const* to_cstring(G4OpticalSurfaceFinish value)
{
#define GSPL_OSF_PAIR(ENUMVALUE) \
    { \
        G4OSF::ENUMVALUE, #ENUMVALUE \
    }

    static std::unordered_map<G4OSF, char const*> const names = {
        GSPL_OSF_PAIR(polished),
        GSPL_OSF_PAIR(polishedfrontpainted),
        GSPL_OSF_PAIR(polishedbackpainted),

        GSPL_OSF_PAIR(ground),
        GSPL_OSF_PAIR(groundfrontpainted),
        GSPL_OSF_PAIR(groundbackpainted),

        GSPL_OSF_PAIR(polishedlumirrorair),
        GSPL_OSF_PAIR(polishedlumirrorglue),
        GSPL_OSF_PAIR(polishedair),
        GSPL_OSF_PAIR(polishedteflonair),
        GSPL_OSF_PAIR(polishedtioair),
        GSPL_OSF_PAIR(polishedtyvekair),
        GSPL_OSF_PAIR(polishedvm2000air),
        GSPL_OSF_PAIR(polishedvm2000glue),

        GSPL_OSF_PAIR(etchedlumirrorair),
        GSPL_OSF_PAIR(etchedlumirrorglue),
        GSPL_OSF_PAIR(etchedair),
        GSPL_OSF_PAIR(etchedteflonair),
        GSPL_OSF_PAIR(etchedtioair),
        GSPL_OSF_PAIR(etchedtyvekair),
        GSPL_OSF_PAIR(etchedvm2000air),
        GSPL_OSF_PAIR(etchedvm2000glue),

        GSPL_OSF_PAIR(groundlumirrorair),
        GSPL_OSF_PAIR(groundlumirrorglue),
        GSPL_OSF_PAIR(groundair),
        GSPL_OSF_PAIR(groundteflonair),
        GSPL_OSF_PAIR(groundtioair),
        GSPL_OSF_PAIR(groundtyvekair),
        GSPL_OSF_PAIR(groundvm2000air),
        GSPL_OSF_PAIR(groundvm2000glue),

        GSPL_OSF_PAIR(Rough_LUT),
        GSPL_OSF_PAIR(RoughTeflon_LUT),
        GSPL_OSF_PAIR(RoughESR_LUT),
        GSPL_OSF_PAIR(RoughESRGrease_LUT),

        GSPL_OSF_PAIR(Polished_LUT),
        GSPL_OSF_PAIR(PolishedTeflon_LUT),
        GSPL_OSF_PAIR(PolishedESR_LUT),
        GSPL_OSF_PAIR(PolishedESRGrease_LUT),

        GSPL_OSF_PAIR(Detector_LUT),
    };

    if (auto iter = names.find(value); iter != names.end())
    {
        return names.find(value)->second;
    }
    return "UNKNOWN";

#undef GSPL_OSF_PAIR
}

//---------------------------------------------------------------------------//
/*!
 * Verify that all elements of a grid are within range [0, 1].
 *
 * Used to verify that \c ReflectionForm Grids are within the expected range.
 */
bool is_probability(inp::Grid const& grid)
{
    return std::all_of(grid.y.begin(), grid.y.end(), [](real_type const& val) {
        return val >= 0 && val <= 1;
    });
}

//---------------------------------------------------------------------------//
/*!
 * Read the Davis look-up table of an optical surface from Geant4.
 */
DavisTableBuilder::Result load_davis_table(G4OpticalSurface const& surf)
{
    // Geant4's accessors give the table sizes
    auto* g4surf = const_cast<G4OpticalSurface*>(&surf);
    size_type const num_refl = g4surf->GetRefMax();
    size_type const num_pairs = g4surf->GetLUTbins();
    // Geant4's table length is one more than the data: use the largest whole
    // number of blocks per section (two sections, two floats per pair)
    size_type const group = 4 * num_pairs;
    size_type const num_lut = g4surf->GetInmax() / group * group;

    // Copy from double (G4's accessor) to float (the file's precision)
    std::vector<float> lut(num_lut);
    for (size_type i = 0; i < num_lut; ++i)
    {
        lut[i] = static_cast<float>(
            g4surf->GetAngularDistributionValueLUT(static_cast<int>(i)));
    }
    std::vector<float> refl(num_refl);
    for (size_type i = 0; i < num_refl; ++i)
    {
        refl[i] = static_cast<float>(
            g4surf->GetReflectivityLUTValue(static_cast<int>(i)));
    }
    return DavisTableBuilder{}(
        surf.GetFinish(), make_span(lut), make_span(refl), num_pairs);
}

//---------------------------------------------------------------------------//
/*!
 * Read the LBNL look-up table of an optical surface from Geant4.
 */
inp::SurfaceLookupTable load_lbnl_table(G4OpticalSurface const& surf)
{
    using Builder = LbnlTableBuilder;
    auto* g4surf = const_cast<G4OpticalSurface*>(&surf);

    // Geant4's accessors give the table sizes (the builder checks them)
    int const num_theta = g4surf->GetThetaIndexMax();
    int const num_phi = g4surf->GetPhiIndexMax();
    CELER_VALIDATE(num_theta > 0 && num_phi > 0,
                   << "LBNL angular distribution table of '" << surf.GetName()
                   << "' has " << num_theta << " theta and " << num_phi
                   << " phi indices");

    // Copy from double (G4's accessor) to float (the file's precision), in
    // the order of Geant4's array: incidence fastest, then theta, then phi
    std::vector<float> values(Builder::num_incident
                              * static_cast<size_type>(num_theta)
                              * static_cast<size_type>(num_phi));
    size_type i = 0;
    for (int p = 0; p < num_phi; ++p)
    {
        for (int t = 0; t < num_theta; ++t)
        {
            for (int a = 0; a < static_cast<int>(Builder::num_incident); ++a)
            {
                values[i++] = static_cast<float>(
                    g4surf->GetAngularDistributionValue(a, t, p));
            }
        }
    }
    return Builder{}(make_span(values),
                     static_cast<size_type>(num_theta),
                     static_cast<size_type>(num_phi));
}

//---------------------------------------------------------------------------//
/*!
 * Whether the surface has any of the properties \c REFLECTIVITY, \c
 * TRANSMITTANCE, or \c EFFICIENCY.
 */
bool has_reflectivity_property(GeantSurfacePhysicsHelper const& helper)
{
    inp::Grid grid;
    bool result = false;
    for (char const* name : {"REFLECTIVITY", "TRANSMITTANCE", "EFFICIENCY"})
    {
        result = helper.get_property(grid, name) || result;
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Whether Geant4 has an LBNL table file for the finish.
 *
 * The LBNL finishes are contiguous in the enumeration, but \c polishedair ,
 * \c etchedair , and \c groundair have no file.
 */
bool has_lbnl_table(G4OpticalSurfaceFinish finish)
{
    return finish >= G4OSF::polishedlumirrorair
           && finish <= G4OSF::groundvm2000glue && finish != G4OSF::polishedair
           && finish != G4OSF::etchedair && finish != G4OSF::groundair;
}

//---------------------------------------------------------------------------//
/*!
 * Reject Davis surface properties that the model would ignore.
 *
 * All unsupported properties are reported in one message.
 */
void validate_davis_properties(GeantSurfacePhysicsHelper const& helper)
{
    auto const& surf = helper.surface();
    inp::Grid temp;
    std::vector<std::string> unsupported;
    for (std::string name : {"REFLECTIVITY", "TRANSMITTANCE", "EFFICIENCY"})
    {
        if (helper.get_property(temp, name))
        {
            unsupported.push_back("'" + name + "'");
        }
    }
    CELER_VALIDATE(unsupported.empty(),
                   << "unsupported "
                   << join(unsupported.begin(), unsupported.end(), ", ")
                   << " on Davis surface '" << surf.GetName()
                   << "' (surface id=" << helper.surface_id().unchecked_get()
                   << "): the Davis model takes reflectivity and "
                      "transmission from its look-up table and does not "
                      "model efficiency");
}

//---------------------------------------------------------------------------//
/*!
 * Populate all \c ReflectionForm parameters for the Unified model.
 */
inp::ReflectionForm load_unified_refl_form(
    GeantSurfacePhysicsHelper const& helper)
{
    static EnumArray<optical::ReflectionMode, char const*> labels{
        "SPECULARSPIKECONSTANT", "SPECULARLOBECONSTANT", "BACKSCATTERCONSTANT"};

    inp::ReflectionForm refl_form;

    for (auto mode : range(optical::ReflectionMode::size_))
    {
        auto& grid = refl_form.reflection_grids[mode];
        helper.get_property(grid, labels[mode]);
        CELER_VALIDATE(is_probability(grid),
                       << "parameter '" << to_cstring(mode)
                       << "' is not within [0, 1] range");
    }

    CELER_VALIDATE(refl_form, << "missing UNIFIED model reflection form grids");

    return refl_form;
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Construct with \c SurfacePhysics input to be filled by \c operator() .
 */
GeantSurfacePhysicsLoader::GeantSurfacePhysicsLoader(
    inp::OpticalSurfacePhysics& models,
    std::vector<ImportOpticalMaterial>& materials)
    : models_(models), materials_(materials)
{
}

//---------------------------------------------------------------------------//
/*!
 * Populate surface physics data for a given \c SurfaceId .
 *
 * On return, \c current_surface_ is the first physics surface ID not yet
 * used. This also holds if loading the surface throws: the counter is moved
 * past any data the failed surface already inserted, so that the caller,
 * which collects the errors from all surfaces before rethrowing, can load the
 * next surface without a spurious duplicate-ID assertion.
 */
void GeantSurfacePhysicsLoader::operator()(SurfaceId sid)
{
    CELER_EXPECT(sid);

    GeantSurfacePhysicsHelper helper(sid);
    if (!helper)
    {
        CELER_LOG(warning) << "Surface " << sid.get()
                           << " has no optical surface properties";
        return;
    }

    models_.materials.push_back({});

    auto const& surf = helper.surface();
    auto const model = surf.GetModel();
    try
    {
        this->check_unimplemented_properties(helper);
        // Geant4 10.7 and newer read the Davis tables only for the Davis
        // model (older versions for the Davis type): require both
        CELER_VALIDATE(surf.GetType() != G4ST::dielectric_LUTDAVIS
                           || model == G4OSM::DAVIS,
                       << "optical surface '" << surf.GetName()
                       << "' (surface id=" << sid.unchecked_get()
                       << ") has type " << to_cstring(surf.GetType())
                       << " but model '" << to_cstring(model)
                       << "': Davis look-up tables are imported only for the "
                          "Davis model, so set the surface model to Geant4's "
                          "G4OpticalSurfaceModel DAVIS");
        CELER_VALIDATE(
            surf.GetType() != G4ST::dielectric_LUT || model == G4OSM::LUT,
            << "optical surface '" << surf.GetName()
            << "' (surface id=" << sid.unchecked_get() << ") has type "
            << to_cstring(surf.GetType()) << " but model '" << to_cstring(model)
            << "': LBNL look-up tables are imported only for the "
               "LUT model, so set the surface model to Geant4's "
               "G4OpticalSurfaceModel LUT");
        switch (model)
        {
            case G4OSM::glisur:
                this->insert_glisur(helper);
                break;
            case G4OSM::unified:
                this->insert_unified(helper);
                break;
            case G4OSM::DAVIS:
                this->insert_davis(helper);
                break;
            case G4OSM::LUT:
                this->insert_lbnl(helper);
                break;
            default:
                CELER_NOT_IMPLEMENTED(
                    std::string{"Model "} + to_cstring(model));
        }
    }
    catch (std::exception const& e)
    {
        CELER_LOG(error) << "Failed to load surface " << helper << " with "
                         << to_cstring(surf.GetFinish()) << "/"
                         << to_cstring(surf.GetType())
                         << " finish/type and model '"
                         << to_cstring(surf.GetModel()) << "'";
        // Move past any data this surface already inserted (e.g. roughness
        // before a reflectivity error) so that the next surface's data does
        // not collide with it and its own error is reported
        ++current_surface_;
        throw;
    }

    CELER_LOG(debug) << "Inserted " << to_cstring(model) << " surface '"
                     << surf.GetName() << "' (id=" << sid.unchecked_get()
                     << ")";

    // Update to the next surface
    ++current_surface_;
}

//---------------------------------------------------------------------------//
// PRIVATE MEMBER FUNCTIONS
//---------------------------------------------------------------------------//
/*!
 * Check that unimplemented properties are not present.
 */
void GeantSurfacePhysicsLoader::check_unimplemented_properties(
    GeantSurfacePhysicsHelper const& helper) const
{
    inp::Grid temp;
    // Geant4 calculates the reflectivity of metals from a complex refractive
    // index. (GROUPVEL is not checked: Geant4 adds it whenever RINDEX is
    // given, as for back-painted surfaces.)
    for (std::string name : {"REALRINDEX", "IMAGINARYRINDEX"})
    {
        // Check if the property exists on the surface
        if (helper.get_property(temp, name))
        {
            std::ostringstream os;
            os << "unsupported optical '" << name << "' surface property on "
               << helper;
            CELER_NOT_IMPLEMENTED(os.str());
        }
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert a value for the current surface into a model map in place.
 */
template<class T>
void GeantSurfacePhysicsLoader::emplace(std::map<PhysSurfaceId, T>& m,
                                        T&& value)
{
    auto result = m.emplace(current_surface_, std::forward<T>(value));
    // Duplicate surfaces are prohibited
    CELER_ASSERT(result.second);
}

//---------------------------------------------------------------------------//
/*!
 * Insert GLISUR model surface.
 */
void GeantSurfacePhysicsLoader::insert_glisur(
    GeantSurfacePhysicsHelper const& helper)
{
    auto const& surf = helper.surface();
    switch (surf.GetFinish())
    {
        case G4OSF::polished:
            this->emplace(models_.roughness.polished, inp::NoRoughness{});
            this->insert_reflectivity(helper);
            this->insert_interaction(helper, inp::ReflectionForm::from_spike());
            break;
        case G4OSF::ground:
            this->emplace(models_.roughness.smear,
                          inp::SmearRoughness{1. - surf.GetPolish()});
            this->insert_reflectivity(helper);
            this->insert_interaction(helper, inp::ReflectionForm::from_lobe());
            break;
        default:
            CELER_VALIDATE(false,
                           << "invalid surface finish "
                           << to_cstring(surf.GetFinish())
                           << " for GLISUR model");
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert unified model surface.
 *
 * Data is populated according to the table from Celeritas issue #1512:
 * https://github.com/celeritas-project/celeritas/issues/1512#issuecomment-3019564068
 */
void GeantSurfacePhysicsLoader::insert_unified(
    GeantSurfacePhysicsHelper const& helper)
{
    auto const& surf = helper.surface();
    auto finish = surf.GetFinish();
    switch (finish)
    {
        // ENUMS USED BY DIELECTRIC-DIELECTRIC AND DIELECTRIC-METAL INTERFACES
        case G4OSF::polished:
            this->emplace(models_.roughness.polished, inp::NoRoughness{});
            this->insert_reflectivity(helper);
            this->insert_interaction(helper, inp::ReflectionForm::from_spike());
            break;
        case G4OSF::ground:
            this->emplace(models_.roughness.gaussian,
                          inp::GaussianRoughness{surf.GetSigmaAlpha()});
            this->insert_reflectivity(helper);
            this->insert_interaction(helper, load_unified_refl_form(helper));
            break;

        // ENUMS ONLY AVAILABLE TO DIELECTRIC-DIELECTRIC INTERFACES
        case G4OSF::polishedfrontpainted:
            this->insert_reflectivity(helper);
            this->insert_painted_surface(
                optical::ReflectionMode::specular_spike);
            break;
        case G4OSF::groundfrontpainted:
            this->insert_reflectivity(helper);
            this->insert_painted_surface(optical::ReflectionMode::diffuse_lobe);
            break;
        case G4OSF::polishedbackpainted:
            this->insert_gap_material(helper);
            this->emplace(models_.reflectivity.fresnel,
                          inp::FresnelReflection{});
            this->insert_painted_surface(
                optical::ReflectionMode::specular_spike);
            break;
        case G4OSF::groundbackpainted:
            this->insert_gap_material(helper);
            this->emplace(models_.reflectivity.fresnel,
                          inp::FresnelReflection{});
            this->insert_painted_surface(optical::ReflectionMode::diffuse_lobe);
            break;
        default:
            CELER_VALIDATE(false,
                           << "invalid surface finish " << to_cstring(finish)
                           << " for UNIFIED model");
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert Davis look-up-table model surface.
 *
 * The surface is polished. Its reflectivity is a \c DavisGridReflection ,
 * constant in wavelength and piecewise constant in incidence angle, which
 * chooses between reflection and transmission; the interaction then samples
 * the outgoing direction from the table of the surface's finish. The table
 * and the reflectivity are read from Geant4 (RealSurface data) once per
 * finish, and each surface gets its own copy of the reflectivity.
 */
void GeantSurfacePhysicsLoader::insert_davis(
    GeantSurfacePhysicsHelper const& helper)
{
    auto const& surf = helper.surface();
    CELER_VALIDATE(surf.GetType() == G4ST::dielectric_LUTDAVIS,
                   << "invalid surface type " << to_cstring(surf.GetType())
                   << " for Davis model on '" << surf.GetName()
                   << "' (surface id=" << helper.surface_id().unchecked_get()
                   << "): expected dielectric_LUTDAVIS");

    validate_davis_properties(helper);

    // Geant4 reads a table only for the Davis finishes
    auto const finish = surf.GetFinish();
    CELER_VALIDATE(finish >= G4OSF::Rough_LUT && finish <= G4OSF::Detector_LUT,
                   << "invalid surface finish " << to_cstring(finish)
                   << " for Davis model on '" << surf.GetName()
                   << "' (surface id=" << helper.surface_id().unchecked_get()
                   << ")");

    // Build the table for this finish if it is new. If the build fails, the
    // empty entry stays: setup stops after loading, and surfaces that share
    // the bad table report the error once.
    auto [iter, inserted] = davis_finishes_.emplace(finish, DavisFinish{});
    auto& tables = models_.interaction.lookup_tables;
    if (inserted)
    {
        iter->second.table = optical::LookupTableId(tables.size());
        tables.emplace_back();
        auto built = load_davis_table(surf);
        built.table.label = to_cstring(finish);
        tables.back() = std::move(built.table);
        iter->second.reflectivity = std::move(built.reflectivity);
    }

    inp::LookupTableInteraction interaction;
    interaction.table = iter->second.table;

    this->emplace(models_.roughness.polished, inp::NoRoughness{});
    this->emplace(models_.reflectivity.davis_grid,
                  inp::DavisGridReflection(iter->second.reflectivity));
    this->emplace(models_.interaction.lookup_table, std::move(interaction));
}

//---------------------------------------------------------------------------//
/*!
 * Insert LBNL look-up-table model surface.
 *
 * As in Geant4's \c DielectricLUT , the reflectivity and transmittance
 * properties (and the efficiency of absorbed photons) decide between
 * reflection, transmission, and absorption, using the grid reflectivity
 * (Geant4's defaults of reflectivity one and transmittance zero apply if
 * none is given). A transmitted photon crosses the surface unchanged, as in
 * Geant4, so the look-up table only gives the direction of each reflected
 * photon. The tables are read from Geant4 (RealSurface data) once per
 * finish.
 */
void GeantSurfacePhysicsLoader::insert_lbnl(
    GeantSurfacePhysicsHelper const& helper)
{
    auto const& surf = helper.surface();
    CELER_VALIDATE(surf.GetType() == G4ST::dielectric_LUT,
                   << "invalid surface type " << to_cstring(surf.GetType())
                   << " for LUT model on '" << surf.GetName()
                   << "' (surface id=" << helper.surface_id().unchecked_get()
                   << "): expected dielectric_LUT");

    // Geant4 reads a table only for the LBNL finishes that have a file
    auto const finish = surf.GetFinish();
    CELER_VALIDATE(has_lbnl_table(finish),
                   << "invalid surface finish " << to_cstring(finish)
                   << " for LUT model on '" << surf.GetName()
                   << "' (surface id=" << helper.surface_id().unchecked_get()
                   << "): expected one of the LBNL finishes with a data "
                      "file (polishedlumirrorair to groundvm2000glue, except "
                      "polishedair, etchedair and groundair)");

    // Build the table for this finish if it is new. If the build fails, the
    // empty entry stays: setup stops after loading (as for Davis tables).
    auto& tables = models_.interaction.lookup_tables;
    auto [iter, inserted]
        = lut_tables_.emplace(finish, optical::LookupTableId(tables.size()));
    if (inserted)
    {
        tables.emplace_back();
        tables.back() = load_lbnl_table(surf);
        tables.back().label = to_cstring(finish);
    }
    inp::LookupTableInteraction interaction;
    interaction.table = iter->second;

    this->emplace(models_.roughness.polished, inp::NoRoughness{});
    if (has_reflectivity_property(helper))
    {
        this->insert_reflectivity(helper);
    }
    else
    {
        // Geant4's look-up-table surfaces reflect every photon unless a
        // property says otherwise
        inp::GridReflection refl_grid;
        refl_grid.reflectivity = inp::Grid::from_constant(1);
        refl_grid.transmittance = inp::Grid::from_constant(0);
        this->emplace(models_.reflectivity.grid, std::move(refl_grid));
    }
    this->emplace(models_.interaction.lookup_table, std::move(interaction));
}

//---------------------------------------------------------------------------//
/*!
 * Insert grid or analytic reflectivity into \c models_ .
 *
 * If none of \c REFLECTIVITY, \c TRANSMITTANCE, or \c EFFICIENCY is given,
 * use the analytic (Fresnel) model. Otherwise use the
 * grid model, which requires \c REFLECTIVITY: without it Geant4's
 * \c G4OpBoundaryProcess uses a reflectivity of unity, so \c TRANSMITTANCE
 * and \c EFFICIENCY alone are ambiguous and an error. \c TRANSMITTANCE
 * defaults to zero.
 */
void GeantSurfacePhysicsLoader::insert_reflectivity(
    GeantSurfacePhysicsHelper const& helper)
{
    auto& reflectivity = models_.reflectivity;
    inp::GridReflection refl_grid;

    bool has_refl = helper.get_property(refl_grid.reflectivity, "REFLECTIVITY");
    bool has_trans
        = helper.get_property(refl_grid.transmittance, "TRANSMITTANCE");
    bool has_eff = helper.get_property(refl_grid.efficiency, "EFFICIENCY");

    if (has_refl || has_trans || has_eff)
    {
        CELER_VALIDATE(has_refl,
                       << "optical surface " << helper
                       << " is missing REFLECTIVITY, which the "
                          "grid-reflectivity model requires when "
                          "TRANSMITTANCE or EFFICIENCY is given");
        if (!has_trans)
        {
            // Default to no transmission
            refl_grid.transmittance = inp::Grid::from_constant(0);
        }

        this->emplace(reflectivity.grid, std::move(refl_grid));
    }
    else
    {
        this->emplace(reflectivity.fresnel, inp::FresnelReflection{});
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert an interaction based on the surface's type .
 */
void GeantSurfacePhysicsLoader::insert_interaction(
    GeantSurfacePhysicsHelper const& helper, inp::ReflectionForm&& rf)
{
    auto& interaction = models_.interaction;
    switch (helper.surface().GetType())
    {
        case G4ST::dielectric_dielectric:
            this->emplace(
                interaction.dielectric,
                inp::DielectricInteraction::from_dielectric(std::move(rf)));
            break;
        case G4ST::dielectric_metal:
            this->emplace(
                interaction.dielectric,
                inp::DielectricInteraction::from_metal(std::move(rf)));
            break;
        default:
            CELER_VALIDATE(false,
                           << "invalid surface type "
                           << to_cstring(helper.surface().GetType())
                           << " for surface model");
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert a gap material and surface for back-painted surfaces.
 *
 * In Geant4's UNIFIED model, back painted surfaces have an implicit gap
 * material with its own index of refraction specified in the surface's
 * material property table. The surface between the original volume and the gap
 * material is always dielectric-dielectric with Gaussian roughness and uses
 * the specified grid reflectivity if available. The gap material has a painted
 * (reflection only) surface between it and the latter material.
 */
void GeantSurfacePhysicsLoader::insert_gap_material(
    GeantSurfacePhysicsHelper const& helper)
{
    // Add initial-gap surface
    this->emplace(models_.roughness.gaussian,
                  inp::GaussianRoughness{helper.surface().GetSigmaAlpha()});
    this->insert_reflectivity(helper);
    this->emplace(models_.interaction.dielectric,
                  inp::DielectricInteraction::from_dielectric(
                      load_unified_refl_form(helper)));

    // Add material
    models_.materials.back().push_back(OptMatId(materials_.size()));
    ++current_surface_;
    {
        ImportOpticalMaterial material;
        bool has_rindex = helper.get_property(
            material.properties.refractive_index, "RINDEX");

        CELER_VALIDATE(has_rindex,
                       << "back-painted surfaces require RINDEX defined for "
                          "the interstitial material.");
        materials_.push_back(std::move(material));
    }
}

//---------------------------------------------------------------------------//
/*!
 * Insert a painted surface.
 *
 * Painted surfaces are strictly reflective interactions that are either spike
 * or diffuse lobe. Since these only rely on the global normal, in Celeritas we
 * model these as "polished" (since they don't need a local facet normal) and
 * with the only reflection interaction.
 */
void GeantSurfacePhysicsLoader::insert_painted_surface(
    optical::ReflectionMode mode)
{
    this->emplace(models_.roughness.polished, inp::NoRoughness{});
    this->emplace(models_.interaction.only_reflection, std::move(mode));
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
