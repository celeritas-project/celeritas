//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/SurfaceImporter.test.cc
//---------------------------------------------------------------------------//

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "corecel/ScopedLogStorer.hh"
#include "corecel/cont/Range.hh"
#include "corecel/io/Logger.hh"
#include "corecel/math/Turn.hh"
#include "corecel/sys/Environment.hh"
#include "geocel/SurfaceParams.hh"
#include "celeritas/GeantTestBase.hh"
#include "celeritas/ext/GeantImporter.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/inp/OpticalPhysics.hh"
#include "celeritas/inp/Physics.hh"
#include "celeritas/io/ImportData.hh"
#include "celeritas/optical/surface/model/LookupTableInteractionModel.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//

class SurfaceImporterTest : public ::celeritas::test::GeantTestBase
{
  public:
    std::string_view gdml_basename() const override
    {
        return "full-optical-surfaces";
    }

    GeantPhysicsOptions build_geant_options() const override
    {
        auto result = GeantTestBase::build_geant_options();
        result.optical.emplace();
        return result;
    }

    GeantImportDataSelection build_import_data_selection() const override
    {
        auto result = GeantTestBase::build_import_data_selection();
        result.processes |= GeantImportDataSelection::optical;
        return result;
    }
};

//---------------------------------------------------------------------------//

template<class T>
void check_input(T const& expected, T const& actual)
{
    EXPECT_EQ(expected, actual);
}

#define CHECK_DECL(TYPE) \
    template<> \
    void check_input<TYPE>(TYPE const& expected, TYPE const& actual)

CHECK_DECL(inp::Grid)
{
    EXPECT_VEC_SOFT_EQ(expected.x, actual.x);
    EXPECT_VEC_SOFT_EQ(expected.y, actual.y);
}

CHECK_DECL(inp::NoRoughness)
{
    CELER_DISCARD(expected);
    CELER_DISCARD(actual);
}

CHECK_DECL(inp::SmearRoughness)
{
    EXPECT_SOFT_EQ(expected.roughness, actual.roughness);
}

CHECK_DECL(inp::GaussianRoughness)
{
    EXPECT_SOFT_EQ(expected.sigma_alpha, actual.sigma_alpha);
}

CHECK_DECL(inp::FresnelReflection)
{
    CELER_DISCARD(expected);
    CELER_DISCARD(actual);
}

CHECK_DECL(inp::GridReflection)
{
    check_input(expected.reflectivity, actual.reflectivity);
    check_input(expected.transmittance, actual.transmittance);
    check_input(expected.efficiency, actual.efficiency);
}

CHECK_DECL(inp::ReflectionForm)
{
    for (auto mode : range(optical::ReflectionMode::size_))
    {
        check_input(expected.reflection_grids[mode],
                    actual.reflection_grids[mode]);
    }
}

CHECK_DECL(inp::DielectricInteraction)
{
    EXPECT_EQ(expected.is_metal, actual.is_metal);
    check_input(expected.reflection, actual.reflection);
}

#undef CHECK_DECL

template<class T>
void check_map(std::map<PhysSurfaceId, T> const& expected,
               std::map<PhysSurfaceId, T> const& actual)
{
    EXPECT_EQ(expected.size(), actual.size());

    for (auto const& [phys_surface, expected_input] : expected)
    {
        auto actual_input = actual.find(phys_surface);
        EXPECT_TRUE(actual_input != actual.end());
        if (actual_input != actual.end())
        {
            check_input(expected_input, actual_input->second);
        }
        else
        {
            std::cout << "  Expected surface " << phys_surface.unchecked_get()
                      << " missing\n";
        }
    }

    for (auto const& [phys_surface, _] : actual)
    {
        auto expected_iter = expected.find(phys_surface);
        if (expected_iter == expected.end())
        {
            std::cout << "  Unexpected surface "
                      << phys_surface.unchecked_get() << " found\n";
        }
    }
}

void check_input(inp::OpticalSurfacePhysics const& expected,
                 inp::OpticalSurfacePhysics const& actual)
{
    // Check number of geometric surfaces
    ASSERT_EQ(expected.materials.size(), actual.materials.size());

    // Compare interstitial materials
    for (auto surface_id : range(expected.materials.size()))
    {
        EXPECT_VEC_EQ(expected.materials[surface_id],
                      actual.materials[surface_id]);
    }

    std::cout << "Checking roughness polished\n";
    check_map(expected.roughness.polished, actual.roughness.polished);
    std::cout << "Checking roughness smear\n";
    check_map(expected.roughness.smear, actual.roughness.smear);
    std::cout << "Checking roughness gaussian\n";
    check_map(expected.roughness.gaussian, actual.roughness.gaussian);

    std::cout << "Checking reflectivity fresnel\n";
    check_map(expected.reflectivity.fresnel, actual.reflectivity.fresnel);
    std::cout << "Checking reflectivity grid\n";
    check_map(expected.reflectivity.grid, actual.reflectivity.grid);

    std::cout << "Checking interaction trivial\n";
    check_map(expected.interaction.trivial, actual.interaction.trivial);
    std::cout << "Checking interaction dielectric\n";
    check_map(expected.interaction.dielectric, actual.interaction.dielectric);
    std::cout << "Checking interaction only reflection\n";
    check_map(expected.interaction.only_reflection,
              actual.interaction.only_reflection);
}

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//
TEST_F(SurfaceImporterTest, full_optical_surfaces)
{
    using PSI = PhysSurfaceId;
    using namespace ::celeritas::inp;

    GridReflection refl{
        Grid{{1e-06, 1e-05}, {1, 1}}, Grid::from_constant(0), Grid{}};

    GridReflection explicit_refl{Grid{{1e-06, 1e-05}, {0.5, 0.5}},
                                 Grid{{1e-06, 1e-05}, {0.4, 0.4}},
                                 Grid{{1e-06, 1e-05}, {0.3, 0.3}}};

    using Mode = optical::ReflectionMode;
    ReflectionForm unified_ground;
    unified_ground.reflection_grids[Mode::specular_spike]
        = {{1e-06, 1e-05}, {0.1, 0.3}};
    unified_ground.reflection_grids[Mode::specular_lobe]
        = {{1e-06, 1e-05}, {0.2, 0.2}};
    unified_ground.reflection_grids[Mode::backscatter]
        = {{1e-06, 1e-05}, {0.3, 0.1}};

    OpticalSurfacePhysics expected_input;

#define MATERIALS(VALUE) expected_input.materials.push_back(VALUE)
#define ROUGHNESS(TYPE, VALUE) \
    expected_input.roughness.TYPE.emplace(surf, VALUE)
#define REFLECTIVITY(TYPE, VALUE) \
    expected_input.reflectivity.TYPE.emplace(surf, VALUE)
#define INTERACTION(TYPE, VALUE) \
    expected_input.interaction.TYPE.emplace(surf, VALUE)

    auto from_dielectric = DielectricInteraction::from_dielectric;
    auto from_metal = DielectricInteraction::from_metal;
    auto from_spike = ReflectionForm::from_spike;
    auto from_lobe = ReflectionForm::from_lobe;

    PSI surf{0};
    {
        // GLISUR dielectric-dielectric polished
        MATERIALS({});
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(dielectric, from_dielectric(from_spike()));
    }
    {
        ++surf;
        // GLISUR dielectric-dielectric ground
        MATERIALS({});
        ROUGHNESS(smear, SmearRoughness{0.1});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(dielectric, from_dielectric(from_lobe()));
    }
    {
        ++surf;
        // GLISUR dielectric-metal polished
        MATERIALS({});
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(dielectric, from_metal(from_spike()));
    }
    {
        ++surf;
        // GLISUR dielectric-metal ground
        MATERIALS({});
        ROUGHNESS(smear, SmearRoughness{0.3});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(dielectric, from_metal(from_lobe()));
    }
    {
        ++surf;
        // UNIFIED dielectric-dielectric polished
        MATERIALS({});
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(dielectric, from_dielectric(from_spike()));
    }
    {
        ++surf;
        // UNIFIED dielectric-dielectric ground
        MATERIALS({});
        ROUGHNESS(gaussian, GaussianRoughness{0.4});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(dielectric, from_dielectric(unified_ground));
    }
    {
        ++surf;
        // UNIFIED dielectric-dielectric polished front painted
        MATERIALS({});
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(only_reflection, Mode::specular_spike);
    }
    {
        ++surf;
        // UNIFIED dielectric-dielectric ground front painted
        MATERIALS({});
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(only_reflection, Mode::diffuse_lobe);
    }
    {
        ++surf;
        // UNIFIED dielectric-dielectric polished back painted
        MATERIALS({OptMatId{2}});

        // material-gap surface
        ROUGHNESS(gaussian, GaussianRoughness{0.7});
        REFLECTIVITY(grid, refl);
        INTERACTION(dielectric, from_dielectric(unified_ground));

        ++surf;
        // gap-wrapping surface
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(only_reflection, Mode::specular_spike);
    }
    {
        ++surf;
        // UNIFIED dielectric-dielectric ground back painted
        MATERIALS({OptMatId{3}});

        // material-gap surface
        ROUGHNESS(gaussian, GaussianRoughness{0.8});
        REFLECTIVITY(grid, refl);
        INTERACTION(dielectric, from_dielectric(unified_ground));

        ++surf;
        // gap-wrapping surface
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(only_reflection, Mode::diffuse_lobe);
    }
    {
        ++surf;
        // UNIFIED dielectric-metal polished
        MATERIALS({});
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(grid, refl);
        INTERACTION(dielectric, from_metal(from_spike()));
    }
    {
        ++surf;
        // UNIFIED dielectric-metal ground
        MATERIALS({});
        ROUGHNESS(gaussian, GaussianRoughness{1.0});
        REFLECTIVITY(grid, refl);
        INTERACTION(dielectric, from_metal(unified_ground));
    }
    {
        ++surf;
        // UNIFIED dielectric-metal polished with all reflectivity grids
        MATERIALS({});
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(grid, explicit_refl);
        INTERACTION(dielectric, from_metal(from_spike()));
    }
    {
        ++surf;
        // Default Surface
        MATERIALS({});
        ROUGHNESS(polished, NoRoughness{});
        REFLECTIVITY(fresnel, FresnelReflection{});
        INTERACTION(dielectric, from_dielectric(from_spike()));
    }

#undef MATERIALS
#undef ROUGHNESS
#undef REFLECTIVITY
#undef INTERACTION

    check_input(expected_input, this->imported_data().optical_physics.surfaces);
}

//---------------------------------------------------------------------------//
class InvalidSurfaceImporterTest : public SurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override
    {
        return "invalid-optical-surfaces";
    }
};

// All invalid surfaces should be reported by a single import. The surfaces
// have the same roughness type to check that a failed surface does not cause
// spurious errors in the next one.
TEST_F(InvalidSurfaceImporterTest, errors)
{
    ScopedLogStorer scoped_log{&celeritas::self_logger(), LogLevel::critical};
    EXPECT_THROW(this->imported_data(), RuntimeError);

    // Surface name and the error it should give
    static std::pair<char const*, char const*> const expected[] = {
        {"eff_only", "missing REFLECTIVITY"},
        {"tra_only", "missing REFLECTIVITY"},
        {"tra_and_eff", "missing REFLECTIVITY"},
        {"complex_only", "unsupported optical 'REALRINDEX'"},
        {"complex_and_refl", "unsupported optical 'REALRINDEX'"},
        {"complex_and_tra", "unsupported optical 'REALRINDEX'"},
        {"davis_wrong_type", "expected dielectric_LUTDAVIS"},
    };

    auto const& messages = scoped_log.messages();
    EXPECT_EQ(std::size(expected), messages.size()) << scoped_log;

    // Surface order may depend on the Geant4 version
    for (auto const& [name, error] : expected)
    {
        auto iter = std::find_if(
            messages.begin(), messages.end(), [n = name](auto const& msg) {
                return msg.find(n) != std::string::npos;
            });
        if (iter == messages.end())
        {
            ADD_FAILURE() << "missing error for " << name << ":\n"
                          << scoped_log;
            continue;
        }
        EXPECT_NE(std::string::npos, iter->find(error)) << *iter;
    }
}

//---------------------------------------------------------------------------//
/*!
 * Import Davis surfaces, which needs the Geant4 RealSurface data files.
 *
 * The test is skipped (before the geometry is loaded) unless the environment
 * variable \c G4REALSURFACEDATA points to a directory with the data. The
 * exact table values are those of RealSurface 2.2; they are checked only if
 * the data directory is named \c RealSurface2.2 (Geant4 installs it so).
 */
class DavisSurfaceImporterTest : public SurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override { return "optical-davis"; }

    void SetUp() override
    {
        SurfaceImporterTest::SetUp();
#if CELERITAS_GEANT4_VERSION < 0x0a0700
        GTEST_SKIP() << "The GDML reader of Geant4 before 10.7 does not know "
                        "the Davis model";
#endif
        std::string const dir = celeritas::getenv("G4REALSURFACEDATA");
        if (!std::filesystem::is_directory(dir))
        {
            GTEST_SKIP() << "Geant4 RealSurface data is not available "
                            "(G4REALSURFACEDATA)";
        }
    }

    using DirectionBin = inp::SurfaceLookupTable::DirectionBin;

    //! One degree
    static constexpr Turn_t<double> degree{1.0 / 360};

    //! Mean polar angle of the directions in a bin
    static Turn_t<double> mean_polar(DirectionBin const& bin)
    {
        double sum = 0;
        for (auto const& dir : bin)
        {
            sum += dir.polar.value();
        }
        return Turn_t<double>{sum / bin.size()};
    }

    using ErrorList
        = std::vector<std::pair<char const*, std::vector<char const*>>>;

    //! Import and expect one critical message for each surface, containing
    //! the given texts
    void expect_import_errors(ErrorList const& expected)
    {
        ScopedLogStorer scoped_log{&celeritas::self_logger(),
                                   LogLevel::critical};
        EXPECT_THROW(this->imported_data(), RuntimeError);

        auto const& messages = scoped_log.messages();
        EXPECT_EQ(expected.size(), messages.size()) << scoped_log;
        for (auto const& [name, errors] : expected)
        {
            auto iter = std::find_if(
                messages.begin(), messages.end(), [n = name](auto const& msg) {
                    return msg.find(n) != std::string::npos;
                });
            if (iter == messages.end())
            {
                ADD_FAILURE() << "missing error for " << name << ":\n"
                              << scoped_log;
                continue;
            }
            for (char const* text : errors)
            {
                EXPECT_NE(std::string::npos, iter->find(text)) << *iter;
            }
        }
    }

    //! Whether the data are RealSurface 2.2, which the exact values assume
    static bool is_data_2_2()
    {
        std::filesystem::path dir = celeritas::getenv("G4REALSURFACEDATA");
        dir = dir.lexically_normal();
        if (!dir.has_filename())
        {
            dir = dir.parent_path();
        }
        return dir.filename() == "RealSurface2.2";
    }
};

TEST_F(DavisSurfaceImporterTest, import)
{
    // The geometry and data are loaded once per process, by this first call
    auto const& surfaces = this->imported_data().optical_physics.surfaces;
    auto const& interaction = surfaces.interaction;
    ASSERT_EQ(2, interaction.lookup_table.size());

    // Each Davis surface is also covered by the other surface sub-steps, and
    // only the default surface has analytic reflectivity
    EXPECT_EQ(interaction.lookup_table.size() + 1,
              surfaces.roughness.polished.size());
    EXPECT_EQ(1, surfaces.reflectivity.fresnel.size());
    EXPECT_EQ(interaction.lookup_table.size(),
              surfaces.reflectivity.davis_grid.size());
    EXPECT_EQ(1, interaction.dielectric.size());

    // Both surfaces share the one table of their finish
    ASSERT_EQ(1, interaction.lookup_tables.size());
    for (auto const& [surf, lut] : interaction.lookup_table)
    {
        EXPECT_TRUE(lut);
        EXPECT_EQ(0, lut.table.get());
    }

    // The Geant4 tables (with transmission) pass the model's validation
    EXPECT_NO_THROW(optical::LookupTableInteractionModel(
        SurfaceModelId{0}, interaction.lookup_table, interaction.lookup_tables));

    bool const exact = this->is_data_2_2();
    if (!exact)
    {
        std::cout << "Skipping exact table values: G4REALSURFACEDATA is not "
                     "named RealSurface2.2\n";
    }

    // Each surface has a copy of the reflectivity of the finish
    for (auto const& [surf, refl] : surfaces.reflectivity.davis_grid)
    {
        EXPECT_TRUE(refl);
        ASSERT_EQ(90, refl.reflectivity.size());
        if (exact)
        {
            // Geant4 stores the file values (0.087875, ...) as single
            // precision
            EXPECT_EQ(double{0.087875f}, refl.reflectivity[0]);
            EXPECT_EQ(double{0.082768f}, refl.reflectivity[1]);
            EXPECT_EQ(double{0.083924f}, refl.reflectivity[2]);
            // Total reflection past the critical angle
            EXPECT_EQ(1.0, refl.reflectivity[41]);
        }
    }

    auto const& polished = interaction.lookup_tables.front();
    ASSERT_TRUE(polished);
    EXPECT_EQ("Polished_LUT", polished.label);
    EXPECT_EQ(91, polished.incident_polar_grid.num);
    EXPECT_SOFT_EQ(0.0, polished.incident_polar_grid.min.value());
    EXPECT_SOFT_EQ(0.25, polished.incident_polar_grid.max.value());
    ASSERT_EQ(90, polished.reflection.size());
    ASSERT_EQ(90, polished.transmission.size());

    // Bin i reads block i + 1 of both sections (polished finish), with
    // padding removed
    EXPECT_FALSE(polished.reflection[0].empty());
    EXPECT_FALSE(polished.transmission[0].empty());
    if (exact)
    {
        // Counts of nonzero pairs in the data file, from Python
        EXPECT_EQ(16872, polished.reflection[0].size());
        EXPECT_EQ(15760, polished.reflection[1].size());
        EXPECT_EQ(16168, polished.reflection[2].size());
        EXPECT_EQ(20000, polished.reflection[41].size());
    }
    EXPECT_FALSE(polished.transmission[1].empty());
    EXPECT_FALSE(polished.transmission[20].empty());
    // Past the critical angle the file has no transmitted directions
    if (exact)
    {
        // Entry 35 (reflectivity 0.999933) has no transmitted direction in
        // its block 36: it takes those of bin 34
        ASSERT_FALSE(polished.transmission[35].empty());
        EXPECT_EQ(polished.transmission[34].size(),
                  polished.transmission[35].size());
        EXPECT_EQ(polished.transmission[34][0].polar.value(),
                  polished.transmission[35][0].polar.value());
        EXPECT_TRUE(polished.transmission[41].empty());
    }
    if (exact)
    {
        // A polished surface reflects specularly, so the reflected polar
        // angle must match the incidence bin. Block k of the data reflects at
        // about k - 0.87 degrees: bin i, of centre i + 0.5 degrees, is within
        // 0.5 degrees. Geant4's block i - 1 would be 2.37 degrees away, and
        // block i + 2 would be 0.63 degrees away.
        for (size_type i = 1; i <= 40; ++i)
        {
            auto const mean = this->mean_polar(polished.reflection[i]);
            EXPECT_LT(std::fabs(mean.value() - (i + 0.5) * degree.value()),
                      0.5 * degree.value())
                << i;
        }
    }
    if (exact)
    {
        // The transmitted directions of the polished finish follow Snell's
        // law for the index ratio 1.82 (LYSO, the medium the data were made
        // for): sin(transmitted) = 1.82 sin(incident). The incidence angle
        // implied by the mean sine of the transmitted polar angle must be
        // within 0.5 degrees of the bin centre. Block k of the data
        // transmits at the incidence angle k - 0.87 degrees, so this checks
        // that the transmission section is read at block i + 1: block i
        // would be 1.37 degrees away, and block i + 2 would be 0.63 degrees
        // away.
        constexpr double index_ratio = 1.82;
        for (size_type i = 1; i <= 32; ++i)
        {
            auto const& bin = polished.transmission[i];
            ASSERT_FALSE(bin.empty()) << i;
            double sum = 0;
            for (auto const& dir : bin)
            {
                sum += std::sin(
                    native_value_from(Turn_t<double>{dir.polar.value()}));
            }
            auto const incident = native_value_to<Turn_t<double>>(
                std::asin(sum / bin.size() / index_ratio));
            EXPECT_LT(std::fabs(incident.value() - (i + 0.5) * degree.value()),
                      0.5 * degree.value())
                << i;
        }
    }
    for (auto const& dir : polished.reflection[41])
    {
        EXPECT_LT(dir.polar.value(), 0.25f);
    }
    for (auto const& dir : polished.transmission[20])
    {
        EXPECT_GT(dir.polar.value(), 0.25f);
    }
}

//---------------------------------------------------------------------------//
// A second finish, in its own geometry: Geant4 takes seconds to read the table
// files of each optical surface
class DavisDetectorSurfaceImporterTest : public DavisSurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override
    {
        return "optical-davis-detector";
    }
};

TEST_F(DavisDetectorSurfaceImporterTest, import)
{
    auto const& surfaces = this->imported_data().optical_physics.surfaces;
    auto const& interaction = surfaces.interaction;
    ASSERT_EQ(2, interaction.lookup_table.size());
    ASSERT_EQ(2, interaction.lookup_tables.size());
    ASSERT_EQ(2, surfaces.reflectivity.davis_grid.size());

    // Each surface has the table and the reflectivity of its own finish
    size_type num_detector{0};
    size_type num_polished{0};
    for (auto const& [surf, lut] : interaction.lookup_table)
    {
        EXPECT_TRUE(lut);
        ASSERT_LT(lut.table.get(), interaction.lookup_tables.size());
        auto const& table = interaction.lookup_tables[lut.table.get()];
        ASSERT_TRUE(table);
        auto const& refl = surfaces.reflectivity.davis_grid.at(surf);
        ASSERT_EQ(90, refl.reflectivity.size());
        if (table.label == "Detector_LUT")
        {
            ++num_detector;
            EXPECT_EQ(90, table.reflection.size());
            EXPECT_TRUE(table.transmission.empty());
            if (this->is_data_2_2())
            {
                EXPECT_EQ(double{0.0075f}, refl.reflectivity[0]);
                EXPECT_EQ(double{0.006582f}, refl.reflectivity[1]);
            }
        }
        else
        {
            EXPECT_EQ("Polished_LUT", table.label);
            ++num_polished;
            EXPECT_EQ(90, table.transmission.size());
            if (this->is_data_2_2())
            {
                EXPECT_EQ(double{0.087875f}, refl.reflectivity[0]);
                EXPECT_EQ(double{0.082768f}, refl.reflectivity[1]);
            }
        }
    }
    EXPECT_EQ(1, num_detector);
    EXPECT_EQ(1, num_polished);

    auto const& detector = *std::find_if(
        interaction.lookup_tables.begin(),
        interaction.lookup_tables.end(),
        [](auto const& t) { return t.label == "Detector_LUT"; });
    EXPECT_EQ(91, detector.incident_polar_grid.num);

    // The Geant4 tables pass the validation of the interaction model
    EXPECT_NO_THROW(optical::LookupTableInteractionModel(
        SurfaceModelId{0}, interaction.lookup_table, interaction.lookup_tables));

    if (this->is_data_2_2())
    {
        // Detector has offset zero: bin i reads block i, so bin 0 has the
        // normal-incidence block 0 (identical to block 1) and bin 41 reads
        // block 41. Counts of nonzero pairs and mean polar angles of the
        // blocks, from Python on Detector_LUT; bin 89 is the last block read
        EXPECT_EQ(15360, detector.reflection[0].size());
        EXPECT_EQ(15360, detector.reflection[1].size());
        EXPECT_EQ(11776, detector.reflection[2].size());
        EXPECT_EQ(10880, detector.reflection[41].size());
        EXPECT_EQ(15816, detector.reflection[89].size());
        EXPECT_NEAR(0.3944642519761302 * degree.value(),
                    this->mean_polar(detector.reflection[0]).value(),
                    1e-2 * degree.value());
        EXPECT_NEAR(41.00976697218928 * degree.value(),
                    this->mean_polar(detector.reflection[41]).value(),
                    1e-2 * degree.value());
        EXPECT_NEAR(87.04286281329654 * degree.value(),
                    this->mean_polar(detector.reflection[89]).value(),
                    1e-2 * degree.value());
    }
}

//---------------------------------------------------------------------------//
/*!
 * Import an LBNL surface, which needs the Geant4 RealSurface data files.
 *
 * The expected counts, sums and first cell are from reading \c GroundTeflon.z
 * directly: cells with theta indices 1 to 43, phi indices 1 to 35, and a
 * nonzero value, for incidence angles 0, 45, and 90 degrees.
 */
class LbnlSurfaceImporterTest : public DavisSurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override { return "optical-lbnl"; }
};

TEST_F(LbnlSurfaceImporterTest, import)
{
    auto const& surfaces = this->imported_data().optical_physics.surfaces;
    auto const& interaction = surfaces.interaction;
    ASSERT_EQ(1, interaction.lookup_table.size());

    // The reflectivity step is the grid reflectivity of the surface (and the
    // default surface)
    EXPECT_EQ(1, surfaces.reflectivity.grid.size());
    EXPECT_EQ(2, surfaces.roughness.polished.size());
    auto const& lut = interaction.lookup_table.begin()->second;
    EXPECT_TRUE(lut);
    EXPECT_EQ(0, lut.table.get());
    auto const& grid = surfaces.reflectivity.grid.begin()->second;
    EXPECT_VEC_SOFT_EQ((std::vector<double>{0.9, 0.9}), grid.reflectivity.y);
    EXPECT_VEC_SOFT_EQ((std::vector<double>{0.05, 0.05}), grid.transmittance.y);
    EXPECT_VEC_SOFT_EQ((std::vector<double>{0.5, 0.5}), grid.efficiency.y);

    ASSERT_EQ(1, interaction.lookup_tables.size());
    auto const& table = interaction.lookup_tables.front();
    ASSERT_TRUE(table);
    EXPECT_EQ("groundteflonair", table.label);
    EXPECT_EQ(92, table.incident_polar_grid.num);
    EXPECT_SOFT_EQ(-0.5 / 360, table.incident_polar_grid.min.value());
    EXPECT_SOFT_EQ(90.5 / 360, table.incident_polar_grid.max.value());
    ASSERT_EQ(91, table.reflection.size());
    EXPECT_TRUE(table.transmission.empty());

    // The exact values are those of the GroundTeflon file of RealSurface 2.2
    if (this->is_data_2_2())
    {
        // Cells with nonzero value in the used part of rows 0, 45, 90
        EXPECT_EQ(551, table.reflection[0].size());
        EXPECT_EQ(547, table.reflection[45].size());
        EXPECT_EQ(9, table.reflection[90].size());
        for (auto [bin, sum] : {std::pair<size_type, double>{0, 191.7232},
                                {45, 210.1591},
                                {90, 1.7841}})
        {
            double total = 0;
            for (auto const& dir : table.reflection[bin])
            {
                EXPECT_LT(dir.polar.value(), 0.25f);
                EXPECT_GT(dir.weight, 0);
                EXPECT_LE(dir.weight, 1);
                total += dir.weight;
            }
            EXPECT_SOFT_NEAR(sum, total, 1e-5) << bin;
        }

        // First cell of row 0: theta index 21, phi index 6, value 0.2062
        auto const& first = table.reflection[0].front();
        EXPECT_EQ(0.2062f, first.weight);
        EXPECT_SOFT_NEAR(
            0.497261,
            std::cos(native_value_from(Turn_t<double>{first.polar.value()})),
            1e-5);
        EXPECT_SOFT_NEAR(-0.240407, double{first.azimuth.value()}, 1e-5);
    }

    // The Geant4 tables pass the validation of the interaction model, and
    // weighted bins have a cumulative distribution
    optical::LookupTableInteractionModel model(SurfaceModelId{0},
                                               interaction.lookup_table,
                                               interaction.lookup_tables);
    auto const& lists = model.host_ref().lists;
    size_type num_weighted = 0;
    for (auto i : range(lists.size()))
    {
        num_weighted += !lists[ItemId<optical::LookupTableList>{i}].cdf.empty();
    }
    EXPECT_GT(num_weighted, 0);
}

//---------------------------------------------------------------------------//
// Two LBNL surfaces with one finish share one table, and a surface without
// properties reflects every photon
class LbnlSharedSurfaceImporterTest : public DavisSurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override
    {
        return "optical-lbnl-shared";
    }
};

TEST_F(LbnlSharedSurfaceImporterTest, import)
{
    auto const& surfaces = this->imported_data().optical_physics.surfaces;
    auto const& interaction = surfaces.interaction;
    ASSERT_EQ(2, interaction.lookup_table.size());

    // One table, used by both surfaces
    ASSERT_EQ(1, interaction.lookup_tables.size());
    for (auto const& [surf, lut] : interaction.lookup_table)
    {
        EXPECT_TRUE(lut);
        EXPECT_EQ(0, lut.table.get());
    }
    EXPECT_EQ("groundteflonair", interaction.lookup_tables.front().label);

    // Both surfaces have a grid reflectivity (no Fresnel reflectivity except
    // for the default surface): the one with properties has its own, the
    // other has reflectivity one and transmittance zero
    EXPECT_EQ(1, surfaces.reflectivity.fresnel.size());
    ASSERT_EQ(2, surfaces.reflectivity.grid.size());
    size_type num_total = 0;
    for (auto const& [surf, grid] : surfaces.reflectivity.grid)
    {
        EXPECT_EQ(1, interaction.lookup_table.count(surf));
        if (grid.efficiency.y.empty())
        {
            ++num_total;
            EXPECT_VEC_SOFT_EQ((std::vector<double>{1, 1}),
                               grid.reflectivity.y);
            EXPECT_VEC_SOFT_EQ((std::vector<double>{0, 0}),
                               grid.transmittance.y);
        }
        else
        {
            EXPECT_VEC_SOFT_EQ((std::vector<double>{0.9, 0.9}),
                               grid.reflectivity.y);
        }
    }
    EXPECT_EQ(1, num_total);
}

//---------------------------------------------------------------------------//
// A geometry with one Davis and one LBNL surface keeps one table for each
class DavisLbnlSurfaceImporterTest : public DavisSurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override
    {
        return "optical-davis-lbnl";
    }
};

TEST_F(DavisLbnlSurfaceImporterTest, import)
{
    auto const& surfaces = this->imported_data().optical_physics.surfaces;
    auto const& interaction = surfaces.interaction;
    ASSERT_EQ(2, interaction.lookup_table.size());
    ASSERT_EQ(2, interaction.lookup_tables.size());

    // Each surface has the table of its finish, and the reflectivity of its
    // model: Davis grid for Davis, property grid for LBNL
    EXPECT_EQ(1, surfaces.reflectivity.davis_grid.size());
    EXPECT_EQ(1, surfaces.reflectivity.grid.size());
    std::vector<std::string> labels;
    for (auto const& [surf, lut] : interaction.lookup_table)
    {
        ASSERT_TRUE(lut);
        ASSERT_LT(lut.table.get(), interaction.lookup_tables.size());
        labels.push_back(interaction.lookup_tables[lut.table.get()].label);
        bool const is_davis = surfaces.reflectivity.davis_grid.count(surf) > 0;
        bool const is_lbnl = surfaces.reflectivity.grid.count(surf) > 0;
        EXPECT_NE(is_davis, is_lbnl);
        EXPECT_EQ(is_davis ? "Polished_LUT" : "groundteflonair", labels.back());
        EXPECT_EQ(is_davis ? 90 : 91,
                  interaction.lookup_tables[lut.table.get()].reflection.size());
    }
    EXPECT_EQ(2, labels.size());

    // Both tables pass the validation of the interaction model
    EXPECT_NO_THROW(optical::LookupTableInteractionModel(
        SurfaceModelId{0}, interaction.lookup_table, interaction.lookup_tables));
}

//---------------------------------------------------------------------------//
// An LBNL surface needs the LUT type with the LUT model and a finish with a
// data file
class InvalidLbnlSurfaceImporterTest : public DavisSurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override
    {
        return "invalid-optical-lbnl";
    }
};

TEST_F(InvalidLbnlSurfaceImporterTest, errors)
{
    this->expect_import_errors(
        {{"lbnl_wrong_model", {"only for the LUT model"}},
         {"lbnl_wrong_type", {"invalid surface type"}},
         {"lbnl_wrong_finish", {"invalid surface finish"}},
         // A finish that Geant4 has no table file for
         {"lbnl_no_file", {"invalid surface finish"}}});
}

//---------------------------------------------------------------------------//
// A Davis surface with a REFLECTIVITY, TRANSMITTANCE or EFFICIENCY property
// (which the model would ignore) is a user error
class InvalidDavisSurfaceImporterTest : public DavisSurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override
    {
        return "invalid-optical-davis";
    }
};

TEST_F(InvalidDavisSurfaceImporterTest, errors)
{
    // Surface name and the errors it should give; surface order may depend on
    // the Geant4 version. All rejected properties are reported in one message
    this->expect_import_errors(
        {{"davis_with_properties",
          {"'REFLECTIVITY'", "'TRANSMITTANCE'", "'EFFICIENCY'"}},
         {"davis_wrong_model", {"only for the Davis model"}},
         {"davis_wrong_finish", {"invalid surface finish"}}});
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
