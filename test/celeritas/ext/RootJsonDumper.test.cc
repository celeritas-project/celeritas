//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/RootJsonDumper.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/RootJsonDumper.hh"

#include <fstream>
#include <sstream>

#include "celeritas/ext/ScopedRootErrorHandler.hh"
#include "celeritas/io/ImportData.hh"
#include "celeritas/phys/PDGNumber.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
class RootJsonDumperTest : public ::celeritas::test::Test
{
};

namespace
{
//! Build a tiny but representative set of data
ImportData make_small_import_data()
{
    ImportData data;
    data.isotopes.push_back({"H1", 1, 1, 0.0, 0.0, 0.0, 938.272});
    data.elements.push_back({"H", 1, 1.008, {{0, 1.0}}});
    data.geo_materials.push_back(
        {"hydrogen", ImportMaterialState::gas, 293.0, 1e20, {{0, 1.0}}});
    ImportPhysMaterial phys_mat;
    phys_mat.geo_material_id = 0;
    phys_mat.pdg_cutoffs[22] = {0.1, 0.2};
    data.phys_materials.push_back(std::move(phys_mat));
    data.particles.push_back({"gamma",
                              PDGNumber{22},
                              inp::Particle::MevMass{0},
                              inp::Particle::Charge{0},
                              0});

    ImportProcess process;
    process.particle_pdg = 22;
    process.secondary_pdg = 11;
    process.process_type = ImportProcessType::electromagnetic;
    process.process_class = ImportProcessClass::compton;
    process.lambda.x_units = ImportUnits::mev;
    process.lambda.y_units = ImportUnits::len_inv;
    process.lambda.grids.emplace_back();
    process.lambda.grids.back().x[Bound::lo] = 0.01;
    process.lambda.grids.back().x[Bound::hi] = 100;
    process.lambda.grids.back().y = {0.5, 0.25, 0.125};
    data.processes.push_back(std::move(process));

    data.units = "cgs";
    return data;
}
}  // namespace

TEST_F(RootJsonDumperTest, all)
{
    ImportData imported = make_small_import_data();

    std::string actual = [&imported] {
        std::ostringstream os;
        ScopedRootErrorHandler scoped_root_error;
        RootJsonDumper{os}(imported);
        scoped_root_error.throw_if_errors();
        return std::move(os).str();
    }();

    std::string const ref_path = this->test_data_path("celeritas", "")
                                 + "import-data.root-dump.json";

    std::ifstream infile(ref_path);
    if (!infile)
    {
        ADD_FAILURE() << "failed to open reference file at '" << ref_path
                      << "': writing new reference file instead";
        infile.close();

        std::ofstream outfile(ref_path);
        CELER_VALIDATE(outfile,
                       << "failed to open reference file '" << ref_path
                       << "' for writing");
        outfile << actual << "\n";
        return;
    }

    std::stringstream expected;
    expected << infile.rdbuf();

    if (CELERITAS_UNITS == CELERITAS_UNITS_CGS)
    {
        EXPECT_JSON_EQ(expected.str(), actual)
            << "remove file at " << ref_path
            << " and rerun to generate new reference file";
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
