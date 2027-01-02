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
 * Whether a finish is front- or back-painted.
 */
bool is_painted_finish(G4OpticalSurfaceFinish value)
{
    return value == G4OSF::polishedfrontpainted
           || value == G4OSF::polishedbackpainted
           || value == G4OSF::groundfrontpainted
           || value == G4OSF::groundbackpainted;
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
inp::SurfaceLookupTable load_davis_table(G4OpticalSurface const& surf)
{
    // Geant4's accessors give the table sizes
    auto* g4surf = const_cast<G4OpticalSurface*>(&surf);
    size_type const num_refl = g4surf->GetRefMax();
    size_type const num_pairs = g4surf->GetLUTbins();
    // Geant4 declares the table one value longer than the data files
    // (indexmax = 7280001 for 7280000 values): drop the last, unread value
    CELER_VALIDATE(g4surf->GetInmax() > 0,
                   << "empty Davis angular distribution table");
    size_type const num_lut = g4surf->GetInmax() - 1;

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
        if (!helper.get_property(grid, labels[mode]))
        {
            // Geant4 defaults each absent UNIFIED reflection probability to zero.
            grid = inp::Grid::from_constant(0);
        }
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
    // Geant4 implements paint only for dielectric-dielectric surfaces
    CELER_VALIDATE(!is_painted_finish(finish)
                       || surf.GetType() == G4ST::dielectric_dielectric,
                   << "invalid surface type " << to_cstring(surf.GetType())
                   << " for painted finish " << to_cstring(finish) << " on '"
                   << surf.GetName()
                   << "' (surface id=" << helper.surface_id().unchecked_get()
                   << "): expected dielectric_dielectric");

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
 * No roughness is sampled, because the table already includes the roughness
 * of the finish. The table of the surface's finish holds the outgoing
 * directions and the reflectivity, constant in wavelength and piecewise
 * constant in incidence angle. The table is read from Geant4 (RealSurface
 * data) once per finish and shared by the surfaces with that finish.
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
    auto [iter, inserted]
        = davis_finishes_.emplace(finish, optical::LookupTableId{});
    auto& tables = models_.interaction.lookup_tables;
    if (inserted)
    {
        iter->second = optical::LookupTableId(tables.size());
        tables.emplace_back();
        auto table = load_davis_table(surf);
        table.label = to_cstring(finish);
        tables.back() = std::move(table);
    }

    inp::LookupTableInteraction interaction;
    interaction.table = iter->second;

    this->emplace(models_.roughness.polished, inp::NoRoughness{});
    this->emplace(models_.interaction.lookup_table, std::move(interaction));
}

//---------------------------------------------------------------------------//
/*!
 * Insert grid or analytic reflectivity into \c models_ .
 *
 * If none of \c REFLECTIVITY, \c TRANSMITTANCE, or \c EFFICIENCY is given,
 * use the analytic (Fresnel) model. Otherwise use the grid model, which
 * requires \c REFLECTIVITY: without it Geant4's \c G4OpBoundaryProcess uses a
 * reflectivity of unity, so \c TRANSMITTANCE and \c EFFICIENCY alone are
 * ambiguous. \c TRANSMITTANCE defaults to zero.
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
