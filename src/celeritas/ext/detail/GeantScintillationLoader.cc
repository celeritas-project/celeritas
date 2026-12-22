//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantScintillationLoader.cc
//---------------------------------------------------------------------------//
#include "GeantScintillationLoader.hh"

#include <vector>

#include "corecel/Assert.hh"
#include "corecel/cont/Range.hh"
#include "corecel/io/Logger.hh"
#include "corecel/math/Quantity.hh"
#include "corecel/math/UnitUtils.hh"
#include "celeritas/UnitTypes.hh"
#include "celeritas/inp/Quantities.hh"

#include "GeantMaterialPropertyGetter.hh"
#include "GeantOpticalMatHelper.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Construct with a reference to the scintillation process to populate.
 */
GeantScintillationLoader::GeantScintillationLoader(
    inp::ScintillationProcess& process)
    : process_{process}
{
}

//---------------------------------------------------------------------------//
/*!
 * Load scintillation data for one optical material, printing context on error.
 */
void GeantScintillationLoader::operator()(GeantOpticalMatHelper const& helper)
{
    try
    {
        this->load_one(helper);
    }
    catch (std::exception const&)
    {
        CELER_LOG(error) << "Failed to load scintillation for " << helper;
        throw;
    }
}

//---------------------------------------------------------------------------//
/*!
 * Load scintillation data for one optical material.
 *
 * If the material has no scintillation yield the method returns without
 * modifying \c process_ .
 */
void GeantScintillationLoader::load_one(GeantOpticalMatHelper const& helper)
{
    auto const& get_property = helper.property_getter();

    // Load material-wide properties
    Quantity<UnitInverse<inp::Energy::unit_type>, double> total_yield;
    if (!get_property(total_yield, "SCINTILLATIONYIELD"))
    {
        // No scintillation in this material
        // TODO: check that no other properties are present
        return;
    }
    CELER_VALIDATE(total_yield.value() > 0,
                   << "invalid scintillation yield " << total_yield.value()
                   << " [1/MeV]");

    inp::ScintillationMaterial scint_mat;
    get_property(scint_mat.resolution_scale, "RESOLUTIONSCALE");

    // Loop over scintillation components (up to 3), saving their
    // yields to renormalize based on total yield. As in Geant4, a missing
    // component yield defaults to 1 for the first component and 0 otherwise.
    double renorm_yield{0};
    for (int comp_idx : range(1, 4))
    {
        double const default_yield = (comp_idx == 1 ? 1 : 0);
        auto s = load_spectrum(get_property,
                               "SCINTILLATION",
                               std::to_string(comp_idx),
                               default_yield);
        if (!s)
        {
            continue;
        }
        CELER_VALIDATE(s->yield >= 0,
                       << "invalid yield " << s->yield
                       << " for scintillation component " << comp_idx);
        if (s->yield == 0)
        {
            // Component emits no photons
            continue;
        }
        renorm_yield += s->yield;
        scint_mat.components.push_back(std::move(*s));
    }

    // Check for deprecated components
    std::vector<inp::ScintillationSpectrum> deprecated_components;
    for (auto prefix : {"FAST", "SLOW"})
    {
        if (auto s = load_spectrum(get_property, prefix, "", 0))
        {
            deprecated_components.push_back(*s);
        }
    }
    if (!deprecated_components.empty())
    {
        // TODO: could check whether YIELDRATIO is given (legacy [G410 and
        // earlier] case with 2 components: fraction of *fast* component) and
        // fill in scintillation data accordingly
        CELER_LOG(warning)
            << "Ignoring deprecated scintillation component properties";
    }

    CELER_VALIDATE(!scint_mat.components.empty(),
                   << "no scintillation components with nonzero yield were "
                      "present (perhaps the "
                      "material has only unsupported particle scintillation "
                      "or legacy G4 fast/slow components?)");

    // Normalize component yields
    for (auto& s : scint_mat.components)
    {
        s.yield *= total_yield.value() / renorm_yield;
    }
    process_.materials.emplace(helper.opt_mat_id(), std::move(scint_mat));
}

//---------------------------------------------------------------------------//
/*!
 * Load a Gaussian wavelength spectrum approximation for a scintillation
 * component.
 *
 * Returns nullopt if neither the deprecated nor the CELER_-prefixed variant of
 * the property is present.
 */
std::optional<inp::NormalDistribution> GeantScintillationLoader::load_gaussian(
    GeantMaterialPropertyGetter const& get,
    std::string const& prefix,
    std::string const& suffix)
{
    inp::NormalDistribution gaussian;
    auto load_gaussian_impl = [&](std::string const& newprefix) {
        auto mean_name = newprefix + "LAMBDAMEAN" + suffix;
        auto sigma_name = newprefix + "LAMBDASIGMA" + suffix;

        // The distribution has no unit type: load wavelengths as lengths
        inp::Length mean;
        inp::Length sigma;
        bool has_mean = get(mean, mean_name);
        bool has_sigma = get(sigma, sigma_name);

        CELER_VALIDATE(has_mean == has_sigma,
                       << "incomplete Gaussian spectrum for " << newprefix
                       << suffix << ": both mean and sigma must be present");
        if (has_mean)
        {
            gaussian.mean = mean.value();
            gaussian.stddev = sigma.value();
        }
        return has_mean;
    };
    // Load, preferring new variable name
    bool has_depr_gaussian = load_gaussian_impl(prefix);
    bool has_gaussian = load_gaussian_impl("CELER_" + prefix);
    if (!has_gaussian && !has_depr_gaussian)
    {
        // Neither is provided
        return std::nullopt;
    }

    if (has_depr_gaussian)
    {
        if (has_gaussian)
        {
            CELER_LOG(warning) << "Ignoring deprecated optical property "
                                  "(missing CELER_ prefix): "
                               << prefix << suffix;
        }
        else
        {
            CELER_LOG(warning) << "Omitting CELER_ prefix is deprecated: "
                                  "rename optical property to 'CELER_"
                               << prefix << suffix << '\'';
        }
    }
    return gaussian;
}

//---------------------------------------------------------------------------//
/*!
 * Load a single scintillation component spectrum.
 *
 * Returns an optional spectrum. If no spectrum data is found, returns nullopt.
 * If the spectrum is present but its yield is not, the yield is set to the
 * given default, with a warning if a numbered component defaults to zero.
 */
std::optional<inp::ScintillationSpectrum>
GeantScintillationLoader::load_spectrum(GeantMaterialPropertyGetter const& get,
                                        std::string const& prefix,
                                        std::string const& suffix,
                                        double default_yield)
{
    CELER_EXPECT(get);

    auto prop = [&prefix, &suffix](char const* base) {
        std::string result = prefix;
        result += base;
        result += suffix;
        return result;
    };

    inp::ScintillationSpectrum s;
    s.yield = default_yield;

    // Component yields are dimensionless relative weights
    bool const has_yield = get(s.yield, prop("YIELD"));
    bool has_props = has_yield;
    has_props = get(s.rise_time, prop("RISETIME")) || has_props;
    has_props = get(s.fall_time, prop("TIMECONSTANT")) || has_props;

    // Load spectrum: explicit grid or Gaussian approximation
    inp::Grid grid;
    bool has_grid = get(grid, prop("COMPONENT"));

    auto gaussian = load_gaussian(get, prefix, suffix);
    if (has_grid && gaussian)
    {
        CELER_LOG(warning)
            << "Ignoring scintillation grid spectrum definition (" << prefix
            << "COMPONENT" << suffix << "): using gaussian lambda/sigma";
    }

    CELER_VALIDATE(has_props == (has_grid || gaussian),
                   << "incomplete spectrum parameters provided");

    if (gaussian)
    {
        s.spectrum_distribution = std::move(*gaussian);
        s.spectrum_argument = inp::SpectrumArgument::wavelength;
    }
    else if (has_grid)
    {
        s.spectrum_distribution = std::move(grid);
        s.spectrum_argument = inp::SpectrumArgument::energy;
    }
    else
    {
        return std::nullopt;
    }

    if (!has_yield && default_yield == 0 && !suffix.empty())
    {
        // Geant4 silently gives components 2 and 3 a zero default yield
        CELER_LOG(warning) << "Scintillation component " << suffix
                           << " has a spectrum but no " << prop("YIELD")
                           << ": it will emit no photons";
    }

    return s;
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
