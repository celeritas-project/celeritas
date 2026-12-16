//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/SurfaceImporter.test.cc
//---------------------------------------------------------------------------//

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

#include "corecel/ScopedLogStorer.hh"
#include "corecel/cont/Range.hh"
#include "corecel/io/Logger.hh"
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
        {"davis_wrong_model", "only for the Davis model"},
        {"davis_wrong_type", "expected dielectric_LUTDAVIS"},
        {"davis_wrong_finish", "invalid surface finish"},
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
 * variable \c G4REALSURFACEDATA points to a directory with the data.
 */
class DavisSurfaceImporterTest : public SurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override { return "optical-davis"; }

    void SetUp() override
    {
        SurfaceImporterTest::SetUp();
        std::string const dir = celeritas::getenv("G4REALSURFACEDATA");
        if (!std::filesystem::is_directory(dir))
        {
            GTEST_SKIP() << "Geant4 RealSurface data is not available "
                            "(G4REALSURFACEDATA)";
        }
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
    EXPECT_TRUE(interaction.dielectric.size() == 1);

    // Both surfaces share the one table of their finish
    ASSERT_EQ(1, interaction.lookup_tables.size());
    for (auto const& [surf, lut] : interaction.lookup_table)
    {
        EXPECT_TRUE(lut);
        EXPECT_EQ(0, lut.table.get());
    }

    // Each surface has a copy of the reflectivity of the finish
    for (auto const& [surf, refl] : surfaces.reflectivity.davis_grid)
    {
        EXPECT_TRUE(refl);
        EXPECT_EQ(91, refl.incident_polar_grid.num);
        EXPECT_SOFT_EQ(0.25, refl.incident_polar_grid.max.value());
        ASSERT_EQ(90, refl.reflectivity.size());
        // Geant4 stores the file values (0.087875, ...) as single precision
        EXPECT_EQ(double{0.087875f}, refl.reflectivity[0]);
        EXPECT_EQ(double{0.082768f}, refl.reflectivity[1]);
        EXPECT_EQ(double{0.083924f}, refl.reflectivity[2]);
        // Total reflection past the critical angle
        EXPECT_EQ(1.0, refl.reflectivity[41]);
    }

    auto const& polished = interaction.lookup_tables.front();
    ASSERT_TRUE(polished);
    EXPECT_EQ("Polished_LUT", polished.label);
    EXPECT_EQ(91, polished.incident_polar_grid.num);
    EXPECT_SOFT_EQ(0.0, polished.incident_polar_grid.min.value());
    EXPECT_SOFT_EQ(0.25, polished.incident_polar_grid.max.value());
    ASSERT_EQ(90, polished.reflection.size());
    ASSERT_EQ(90, polished.transmission.size());

    // Bin zero has no directions; bin i reads block i - 1 (reflection) and
    // block i (transmission), with padding removed
    EXPECT_TRUE(polished.reflection[0].empty());
    EXPECT_TRUE(polished.transmission[0].empty());
    EXPECT_EQ(16872, polished.reflection[1].size());
    EXPECT_EQ(16872, polished.reflection[2].size());
    EXPECT_EQ(20000, polished.reflection[41].size());
    EXPECT_FALSE(polished.transmission[1].empty());
    EXPECT_FALSE(polished.transmission[20].empty());
    // Past the critical angle the file has no transmitted directions
    EXPECT_TRUE(polished.transmission[41].empty());
    for (auto const& dir : polished.reflection[41])
    {
        EXPECT_GT(dir.cos_polar, 0);
    }
    for (auto const& dir : polished.transmission[20])
    {
        EXPECT_LT(dir.cos_polar, 0);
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
    auto const& interaction
        = this->imported_data().optical_physics.surfaces.interaction;
    ASSERT_EQ(1, interaction.lookup_table.size());
    auto const& lut = interaction.lookup_table.begin()->second;
    EXPECT_TRUE(lut);
    EXPECT_EQ(0, lut.table.get());

    ASSERT_EQ(1, interaction.lookup_tables.size());
    auto const& detector = interaction.lookup_tables.front();
    ASSERT_TRUE(detector);
    EXPECT_EQ("Detector_LUT", detector.label);
    EXPECT_EQ(91, detector.incident_polar_grid.num);
    EXPECT_EQ(90, detector.reflection.size());
    EXPECT_TRUE(detector.transmission.empty());

    // The Geant4 tables pass the validation of the interaction model
    EXPECT_NO_THROW(optical::LookupTableInteractionModel(
        SurfaceModelId{0}, interaction.lookup_table, interaction.lookup_tables));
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
            EXPECT_GT(dir.cos_polar, 0);
            EXPECT_GT(dir.weight, 0);
            EXPECT_LE(dir.weight, 1);
            total += dir.weight;
        }
        EXPECT_SOFT_NEAR(sum, total, 1e-5) << bin;
    }

    // First cell of row 0: theta index 21, phi index 6, value 0.2062
    auto const& first = table.reflection[0].front();
    EXPECT_EQ(0.2062f, first.weight);
    EXPECT_SOFT_NEAR(0.497261, double{first.cos_polar}, 1e-5);
    EXPECT_SOFT_NEAR(-0.240407, double{first.azimuth.value()}, 1e-5);

    // The Geant4 tables pass the validation of the interaction model, and
    // weighted bins have a cumulative distribution
    optical::LookupTableInteractionModel model(SurfaceModelId{0},
                                               interaction.lookup_table,
                                               interaction.lookup_tables);
    EXPECT_FALSE(model.host_ref().block_cdfs.empty());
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

TEST_F(InvalidDavisSurfaceImporterTest, properties)
{
    ScopedLogStorer scoped_log{&celeritas::self_logger(), LogLevel::critical};
    EXPECT_THROW(this->imported_data(), RuntimeError);

    // All rejected properties are reported in one message
    auto const& messages = scoped_log.messages();
    ASSERT_EQ(1, messages.size()) << scoped_log;
    for (char const* text : {"'REFLECTIVITY'",
                             "'TRANSMITTANCE'",
                             "'EFFICIENCY'",
                             "davis_with_properties"})
    {
        EXPECT_NE(std::string::npos, messages.front().find(text))
            << messages.front();
    }
}

//---------------------------------------------------------------------------//
namespace
{
//! Wrap bytes in a zlib stream with one stored (uncompressed) block
std::string zlib_stored(std::string const& data)
{
    CELER_EXPECT(data.size() < 65536);
    std::uint32_t a = 1, b = 0;
    for (unsigned char c : data)
    {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    auto const len = static_cast<std::uint16_t>(data.size());
    std::string result{"\x78\x01\x01", 3};
    for (auto v : {len, static_cast<std::uint16_t>(~len)})
    {
        result.push_back(static_cast<char>(v & 0xff));
        result.push_back(static_cast<char>(v >> 8));
    }
    result += data;
    for (auto shift : {24, 16, 8, 0})
    {
        result.push_back(static_cast<char>(((b << 16 | a) >> shift) & 0xff));
    }
    return result;
}
}  // namespace

//---------------------------------------------------------------------------//
// Two surfaces share one Davis finish whose reflectivity file has a value
// above one: the table is built once, so the error is reported once.
class InvalidDavisTableImporterTest : public DavisSurfaceImporterTest
{
  public:
    std::string_view gdml_basename() const override
    {
        return "invalid-optical-davis-table";
    }

    void SetUp() override
    {
        DavisSurfaceImporterTest::SetUp();
        if (IsSkipped())
        {
            return;
        }

        // Use the real table but a reflectivity file with 90 values, one of
        // which is invalid
        orig_dir_ = celeritas::getenv("G4REALSURFACEDATA");
        tmp_dir_ = std::filesystem::temp_directory_path()
                   / ("celeritas_davis_" + std::to_string(::getpid()));
        std::filesystem::create_directories(tmp_dir_);
        std::filesystem::create_symlink(
            std::filesystem::path{orig_dir_} / "Polished_LUT.z",
            tmp_dir_ / "Polished_LUT.z");
        std::string text;
        for (int i = 0; i < 90; ++i)
        {
            text += (i == 5 ? "1.500000  \r\n" : "0.500000  \r\n");
        }
        std::ofstream{tmp_dir_ / "Polished_LUTR.z", std::ios::binary}
            << zlib_stored(text);
        ::setenv("G4REALSURFACEDATA", tmp_dir_.c_str(), 1);
    }

    void TearDown() override
    {
        if (!tmp_dir_.empty())
        {
            ::setenv("G4REALSURFACEDATA", orig_dir_.c_str(), 1);
            std::filesystem::remove_all(tmp_dir_);
        }
    }

  private:
    std::string orig_dir_;
    std::filesystem::path tmp_dir_;
};

TEST_F(InvalidDavisTableImporterTest, shared_table)
{
    ScopedLogStorer scoped_log{&celeritas::self_logger(), LogLevel::critical};
    EXPECT_THROW(this->imported_data(), RuntimeError);

    // One critical message holds the error once, although two surfaces use
    // the table
    auto const& messages = scoped_log.messages();
    ASSERT_EQ(1, messages.size()) << scoped_log;
    auto const& msg = messages.front();
    std::string const text = "Davis reflectivity 1.5 at index 5 is outside";
    auto const pos = msg.find(text);
    ASSERT_NE(std::string::npos, pos) << msg;
    EXPECT_EQ(std::string::npos, msg.find(text, pos + text.size())) << msg;
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
