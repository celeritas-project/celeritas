//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/g4org/ProtoConstructor.test.cc
//---------------------------------------------------------------------------//
#include "orange/g4org/ProtoConstructor.hh"

#include "corecel/Config.hh"

#include "corecel/OpaqueIdUtils.hh"
#include "corecel/StringSimplifier.hh"
#include "corecel/io/Repr.hh"
#include "corecel/io/StreamableVariant.hh"
#include "geocel/GeantGeoParams.hh"
#include "geocel/VolumeToString.hh"
#include "orange/OrangeData.hh"
#include "orange/OrangeTypes.hh"
#include "orange/g4org/PhysicalVolumeConverter.hh"
#include "orange/orangeinp/CsgTestUtils.hh"
#include "orange/orangeinp/UnitProto.hh"
#include "orange/orangeinp/detail/CsgUnit.hh"
#include "orange/orangeinp/detail/ProtoMap.hh"
#include "orange/transform/TransformIO.hh"

#include "GeantLoadTestBase.hh"
#include "TestMacros.hh"
#include "celeritas_test.hh"

using namespace celeritas::orangeinp::test;
using celeritas::orangeinp::UnitProto;
using celeritas::orangeinp::detail::ProtoMap;
using celeritas::test::id_to_int;
using celeritas::test::StringSimplifier;

namespace celeritas
{
namespace g4org
{
namespace test
{
//---------------------------------------------------------------------------//
class ProtoConstructorTest : public GeantLoadTestBase
{
  protected:
    using Unit = orangeinp::detail::CsgUnit;
    using Options = inp::OrangeGeoFromGeant;

    void SetUp() override
    {
        opts_.unit_length = 0.1;
        opts_.logic = LogicNotation::infix;
        opts_.tol = Tolerance<>::from_relative(1e-5);
    }

    void setup_opts(std::string const& json_str)
    {
        CELER_EXPECT(!json_str.empty());
        try
        {
            std::istringstream{json_str} >> opts_;
        }
        catch (std::exception const&)
        {
            ADD_FAILURE() << "Failed to load JSON options '" << json_str << "'";
            throw;
        }

        // Check JSON
        auto&& result_str = [&opts = opts_] {
            std::ostringstream os;
            os << opts;
            return std::move(os).str();
        }();
        EXPECT_EQ(18, std::count(result_str.begin(), result_str.end(), ','))
            << "JSON items changed: actual is " << repr(result_str);
    }

    std::string transform_string(VariantTransform const& transform)
    {
        std::ostringstream os;
        os << StreamableVariant{transform};
        return std::move(os).str();
    }

    std::shared_ptr<UnitProto> load(std::string const& basename)
    {
        // Load GDML into Geant4
        this->load_test_gdml(basename);

        // Convert volumes into ORANGE representation
        auto const& geant_geo = this->geo();
        PhysicalVolumeConverter make_pv(geant_geo, opts_);
        PhysicalVolume world = make_pv(*geant_geo.world());

        EXPECT_TRUE(std::holds_alternative<NoTransformation>(world.transform));
        EXPECT_EQ(1, world.lv.use_count());

        // Construct proto
        ProtoConstructor make_proto(*this->volumes(), opts_);
        return make_proto(*world.lv);
    }

    auto get_proto_names(ProtoMap const& protos) const
    {
        StringSimplifier simplify_str;

        std::vector<std::string> result;
        for (auto uid : range(UnivId{protos.size()}))
        {
            result.push_back(
                simplify_str(std::string(protos.at(uid)->label())));
        }
        return result;
    }

    auto get_all_local_parents(ProtoMap const& protos) const
    {
        VolumeToString to_string{*this->volumes()};
        std::vector<std::vector<std::string>> result;
        for (auto id : range(UnivId{protos.size()}))
        {
            std::vector<std::string> local_parents;
            if (auto const* unit
                = dynamic_cast<UnitProto const*>(protos.at(id)))
            {
                auto const& local_mats = unit->input().materials;
                for (auto const& mat : unit->input().materials)
                {
                    if (mat.local_parent)
                    {
                        // Optional opaque ID is given
                        std::string s = std::visit(to_string, mat.label);
                        s += ',';
                        if (auto lp_id = *mat.local_parent)
                        {
                            CELER_ASSERT(lp_id < local_mats.size());
                            auto const& parent_mat = local_mats[lp_id.get()];
                            s += std::visit(to_string, parent_mat.label);
                        }
                        else
                        {
                            auto bg = unit->input().background.label;
                            s += "bg@";
                            s += unit->label();
                            s += '=';
                            s += std::visit(to_string, bg);
                        }

                        local_parents.emplace_back(std::move(s));
                    }
                }
            }
            result.push_back(std::move(local_parents));
        }
        return result;
    }

    Unit build_unit(ProtoMap const& protos, UnivId id) const
    {
        CELER_EXPECT(id < protos.size());
        auto const* proto = dynamic_cast<UnitProto const*>(protos.at(id));
        CELER_ASSERT(proto);
        UnitProto::BuildOptions opts;
        opts.assume_inside = opts_.implicit_parent_boundary
                             && (id != orange_global_univ);
        opts.tol = opts_.tol;
        opts.logic = opts_.logic;
        return proto->build(opts);
    }

  protected:
    Options opts_;
};

//---------------------------------------------------------------------------//
using AtlasLarEndcapTest = ProtoConstructorTest;

TEST_F(AtlasLarEndcapTest, default)
{
    auto global_proto = this->load("atlas-lar-endcap");
    ProtoMap protos{*global_proto};
    ASSERT_EQ(1, protos.size());
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        EXPECT_JSON_EQ(R"json({"czc": 2, "gq": 25, "p": 50, "pz": 2})json",
                       count_surface_types(u));
    }
}

//---------------------------------------------------------------------------//
using DuneCryostatTest = ProtoConstructorTest;

TEST_F(DuneCryostatTest, default)
{
    auto global_proto = this->load("dune-cryostat");
    ProtoMap protos{*global_proto};
    EXPECT_EQ(2, protos.size());
    {
        SCOPED_TRACE("enclosure");
        auto u = this->build_unit(protos, UnivId{0});

        static char const* const expected_surface_strings[] = {
            "Plane: x=-609.66",
            "Plane: x=609.66",
            "Plane: y=-908.85",
            "Plane: y=908.85",
            "Plane: z=-1153.2",
            "Plane: z=1153.2",
            "Plane: x=-379.66",
            "Plane: x=379.66",
            "Plane: y=-778.85",
            "Plane: y=578.85",
            "Plane: z=-873.24",
            "Plane: z=873.24",
        };
        static char const* const expected_volume_strings[] = {
            "any(-0, +1, -2, +3, -4, +5)",
            "all(+6, -7, +8, -9, +10, -11)",
            "all(+0, -1, +2, -3, +4, -5, any(-6, +7, -8, +9, -10, +11))",
        };
        static char const* const expected_md_strings[] = {
            "",
            "",
            "DetEnclosure@mx",
            "",
            "DetEnclosure@px",
            "",
            "DetEnclosure@my",
            "",
            "DetEnclosure@py",
            "",
            "DetEnclosure@mz",
            "",
            "DetEnclosure@pz",
            "",
            "[EXTERIOR]",
            "Cryostat@mx",
            "",
            "Cryostat@px",
            "",
            "Cryostat@my",
            "",
            "Cryostat@py",
            "",
            "Cryostat@mz",
            "",
            "Cryostat@pz",
            "",
            "",
            "Cryostat",
            "volDetEnclosure",
        };
        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
    }
    {
        SCOPED_TRACE("cryostat");
        // NOTE: volume 2 (CSG node 52 = ArapucaWalls) is a series of
        // subtractions that results in an inf/null bzone: this needs to be
        // fixed
        auto u = this->build_unit(protos, UnivId{1});

        static char const* const expected_surface_strings[] = {
            "Plane: x=-378.39", "Plane: x=378.39",  "Plane: y=627.58",
            "Plane: y=677.58",  "Plane: z=-871.97", "Plane: z=871.97",
            "Plane: x=-1.15",   "Plane: x=1.15",    "Plane: y=-618.22",
            "Plane: y=-606.42", "Plane: z=-559.58", "Plane: z=-350.38",
            "Plane: x=-1.2",    "Plane: x=1.2",     "Plane: y=-616.97",
            "Plane: y=-607.67", "Plane: z=-558.58", "Plane: z=-511.77",
            "Plane: z=-509.77", "Plane: z=-462.98", "Plane: z=-446.98",
            "Plane: z=-400.18", "Plane: z=-398.18", "Plane: z=-351.38",
            "Plane: x=1.05",
        };
        static char const* const expected_volume_strings[] = {
            "F",
            "all(+6, -7, +8, -9, +10, -11)",
            R"(all(+12, -13, +14, -15, +16, -17, any(-18, +19, -20, +21, -22, +23), any(-18, +19, -20, +21, -24, +25), any(-18, +19, -20, +21, -26, +27), any(-18, +19, -20, +21, -28, +29)))",
            "all(+12, +20, -21, +22, -23, -30)",
            "all(+12, +20, -21, +24, -25, -30)",
            "all(+12, +20, -21, +26, -27, -30)",
            "all(+12, +20, -21, +28, -29, -30)",
        };
        static char const* const expected_md_strings[] = {
            "",
            "",
            "GaseousArgon@mx",
            "GaseousArgon@px",
            "",
            "GaseousArgon@my",
            "GaseousArgon@py",
            "",
            "GaseousArgon@mz",
            "GaseousArgon@pz",
            "",
            "GaseousArgon",
            "ArapucaAcceptanceWindow@mx,ArapucaOut@mx",
            "ArapucaOut@px",
            "",
            "ArapucaOut@my",
            "ArapucaOut@py",
            "",
            "ArapucaOut@mz",
            "ArapucaOut@pz",
            "",
            "ArapucaOut",
            "ArapucaIn@mx",
            "",
            "ArapucaIn@px",
            "ArapucaAcceptanceWindow@my,ArapucaIn@my",
            "",
            "ArapucaAcceptanceWindow@py,ArapucaIn@py",
            "",
            "ArapucaAcceptanceWindow@mz,ArapucaIn@mz",
            "",
            "ArapucaAcceptanceWindow@pz,ArapucaIn@pz",
            "",
            "",
            "ArapucaWalls0",
            "ArapucaAcceptanceWindow@mz,ArapucaIn@mz",
            "",
            "ArapucaAcceptanceWindow@pz,ArapucaIn@pz",
            "",
            "",
            "ArapucaWalls1",
            "ArapucaAcceptanceWindow@mz,ArapucaIn@mz",
            "",
            "ArapucaAcceptanceWindow@pz,ArapucaIn@pz",
            "",
            "",
            "ArapucaWalls2",
            "ArapucaAcceptanceWindow@mz,ArapucaIn@mz",
            "",
            "ArapucaAcceptanceWindow@pz,ArapucaIn@pz",
            "",
            "",
            "ArapucaWalls",
            "ArapucaAcceptanceWindow@px",
            "",
            "ArapucaAcceptanceWindow",
            "ArapucaAcceptanceWindow",
            "ArapucaAcceptanceWindow",
            "ArapucaAcceptanceWindow",
        };
        static char const* const expected_bound_strings[] = {
            R"(0: {{{-380,-679,-873}, {380,679,873}}, {{-380,-679,-873}, {380,679,873}}})",
            R"(~1: {{{-380,-679,-873}, {380,679,873}}, {{-380,-679,-873}, {380,679,873}}})",
            R"(11: {{{-378,628,-872}, {378,678,872}}, {{-378,628,-872}, {378,678,872}}})",
            R"(21: {{{-1.15,-618,-560}, {1.15,-606,-350}}, {{-1.15,-618,-560}, {1.15,-606,-350}}})",
            R"(~33: {{{-1.2,-617,-559}, {1.2,-608,-512}}, {{-1.2,-617,-559}, {1.2,-608,-512}}})",
            "34: {null, {{-1.15,-618,-560}, {1.15,-606,-350}}}",
            R"(~39: {{{-1.2,-617,-510}, {1.2,-608,-463}}, {{-1.2,-617,-510}, {1.2,-608,-463}}})",
            "40: {null, {{-1.15,-618,-560}, {1.15,-606,-350}}}",
            R"(~45: {{{-1.2,-617,-447}, {1.2,-608,-400}}, {{-1.2,-617,-447}, {1.2,-608,-400}}})",
            "46: {null, {{-1.15,-618,-560}, {1.15,-606,-350}}}",
            R"(~51: {{{-1.2,-617,-398}, {1.2,-608,-351}}, {{-1.2,-617,-398}, {1.2,-608,-351}}})",
            "52: {null, {{-1.15,-618,-560}, {1.15,-606,-350}}}",
            R"(55: {{{-1.15,-617,-559}, {1.05,-608,-512}}, {{-1.15,-617,-559}, {1.05,-608,-512}}})",
            R"(56: {{{-1.15,-617,-510}, {1.05,-608,-463}}, {{-1.15,-617,-510}, {1.05,-608,-463}}})",
            R"(57: {{{-1.15,-617,-447}, {1.05,-608,-400}}, {{-1.15,-617,-447}, {1.05,-608,-400}}})",
            R"(58: {{{-1.15,-617,-398}, {1.05,-608,-351}}, {{-1.15,-617,-398}, {1.05,-608,-351}}})",
        };
        static int const expected_volume_nodes[] = {1, 11, 52, 55, 56, 57, 58};
        static char const expected_tree_string[]
            = R"json(["t",["~",0],["S",6],["S",7],["~",3],["S",8],["S",9],["~",6],["S",10],["S",11],["~",9],["&",[2,4,5,7,8,10]],["S",12],["S",13],["~",13],["S",14],["S",15],["~",16],["S",16],["S",17],["~",19],["&",[12,14,15,17,18,20]],["S",18],["~",22],["S",19],["S",20],["~",25],["S",21],["~",27],["S",22],["~",29],["S",23],["~",31],["|",[23,24,26,27,30,31]],["&",[12,14,15,17,18,20,33]],["S",24],["~",35],["S",25],["~",37],["|",[23,24,26,27,36,37]],["&",[12,14,15,17,18,20,33,39]],["S",26],["~",41],["S",27],["~",43],["|",[23,24,26,27,42,43]],["&",[12,14,15,17,18,20,33,39,45]],["S",28],["~",47],["S",29],["~",49],["|",[23,24,26,27,48,49]],["&",[12,14,15,17,18,20,33,39,45,51]],["S",30],["~",53],["&",[12,25,28,29,32,54]],["&",[12,25,28,35,38,54]],["&",[12,25,28,41,44,54]],["&",[12,25,28,47,50,54]]])json";

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
        EXPECT_VEC_EQ(expected_bound_strings, bound_strings(u));
        EXPECT_VEC_EQ(expected_volume_nodes, volume_nodes(u));
        EXPECT_JSON_EQ(expected_tree_string, tree_string(u));
    }
}

TEST_F(DuneCryostatTest, no_simplify)
{
    this->setup_opts(R"json({
"_format": "g4org-options",
"logic": "postfix",
"implicit_parent_boundary": false
})json");

    auto global_proto = this->load("dune-cryostat");
    ProtoMap protos{*global_proto};
    ASSERT_LT(1, protos.size());
    auto u = this->build_unit(protos, UnivId{1});

    static char const* const expected_volume_strings[] = {
        "!all(+0, -1, +2, -3, +4, -5)",
        "all(+6, -7, +8, -9, +10, -11)",
        R"(all(+12, -13, +14, -15, +16, -17, !all(+18, -19, +20, -21, +22, -23), !all(+18, -19, +20, -21, +24, -25), !all(+18, -19, +20, -21, +26, -27), !all(+18, -19, +20, -21, +28, -29)))",
        "all(+12, +20, -21, +22, -23, -30)",
        "all(+12, +20, -21, +24, -25, -30)",
        "all(+12, +20, -21, +26, -27, -30)",
        "all(+12, +20, -21, +28, -29, -30)"};
    static char const* const expected_bound_strings[] = {
        R"(11: {{{-380,-679,-873}, {380,679,873}}, {{-380,-679,-873}, {380,679,873}}})",
        R"(~12: {{{-380,-679,-873}, {380,679,873}}, {{-380,-679,-873}, {380,679,873}}})",
        R"(22: {{{-378,628,-872}, {378,678,872}}, {{-378,628,-872}, {378,678,872}}})",
        R"(32: {{{-1.15,-618,-560}, {1.15,-606,-350}}, {{-1.15,-618,-560}, {1.15,-606,-350}}})",
        R"(42: {{{-1.2,-617,-559}, {1.2,-608,-512}}, {{-1.2,-617,-559}, {1.2,-608,-512}}})",
        R"(~43: {{{-1.2,-617,-559}, {1.2,-608,-512}}, {{-1.2,-617,-559}, {1.2,-608,-512}}})",
        "44: {null, {{-1.15,-618,-560}, {1.15,-606,-350}}}",
        R"(48: {{{-1.2,-617,-510}, {1.2,-608,-463}}, {{-1.2,-617,-510}, {1.2,-608,-463}}})",
        R"(~49: {{{-1.2,-617,-510}, {1.2,-608,-463}}, {{-1.2,-617,-510}, {1.2,-608,-463}}})",
        "50: {null, {{-1.15,-618,-560}, {1.15,-606,-350}}}",
        R"(54: {{{-1.2,-617,-447}, {1.2,-608,-400}}, {{-1.2,-617,-447}, {1.2,-608,-400}}})",
        R"(~55: {{{-1.2,-617,-447}, {1.2,-608,-400}}, {{-1.2,-617,-447}, {1.2,-608,-400}}})",
        "56: {null, {{-1.15,-618,-560}, {1.15,-606,-350}}}",
        R"(60: {{{-1.2,-617,-398}, {1.2,-608,-351}}, {{-1.2,-617,-398}, {1.2,-608,-351}}})",
        R"(~61: {{{-1.2,-617,-398}, {1.2,-608,-351}}, {{-1.2,-617,-398}, {1.2,-608,-351}}})",
        "62: {null, {{-1.15,-618,-560}, {1.15,-606,-350}}}",
        R"(65: {{{-1.15,-617,-559}, {1.05,-608,-512}}, {{-1.15,-617,-559}, {1.05,-608,-512}}})",
        R"(66: {{{-1.15,-617,-510}, {1.05,-608,-463}}, {{-1.15,-617,-510}, {1.05,-608,-463}}})",
        R"(67: {{{-1.15,-617,-447}, {1.05,-608,-400}}, {{-1.15,-617,-447}, {1.05,-608,-400}}})",
        R"(68: {{{-1.15,-617,-398}, {1.05,-608,-351}}, {{-1.15,-617,-398}, {1.05,-608,-351}}})",
    };
    static int const expected_volume_nodes[] = {12, 22, 62, 65, 66, 67, 68};
    static char const expected_tree_string[]
        = R"json(["t",["~",0],["S",0],["S",1],["~",3],["S",2],["S",3],["~",6],["S",4],["S",5],["~",9],["&",[2,4,5,7,8,10]],["~",11],["S",6],["S",7],["~",14],["S",8],["S",9],["~",17],["S",10],["S",11],["~",20],["&",[13,15,16,18,19,21]],["S",12],["S",13],["~",24],["S",14],["S",15],["~",27],["S",16],["S",17],["~",30],["&",[23,25,26,28,29,31]],["S",18],["S",19],["~",34],["S",20],["S",21],["~",37],["S",22],["S",23],["~",40],["&",[33,35,36,38,39,41]],["~",42],["&",[23,25,26,28,29,31,43]],["S",24],["S",25],["~",46],["&",[33,35,36,38,45,47]],["~",48],["&",[23,25,26,28,29,31,43,49]],["S",26],["S",27],["~",52],["&",[33,35,36,38,51,53]],["~",54],["&",[23,25,26,28,29,31,43,49,55]],["S",28],["S",29],["~",58],["&",[33,35,36,38,57,59]],["~",60],["&",[23,25,26,28,29,31,43,49,55,61]],["S",30],["~",63],["&",[23,36,38,39,41,64]],["&",[23,36,38,45,47,64]],["&",[23,36,38,51,53,64]],["&",[23,36,38,57,59,64]]])json";

    EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
    EXPECT_VEC_EQ(expected_bound_strings, bound_strings(u));
    EXPECT_VEC_EQ(expected_volume_nodes, volume_nodes(u));
    EXPECT_JSON_EQ(expected_tree_string, tree_string(u));
}

//---------------------------------------------------------------------------//
using IntersectionBoxesTest = ProtoConstructorTest;

TEST_F(IntersectionBoxesTest, default)
{
    auto global_proto = this->load("intersection-boxes");
    ProtoMap protos{*global_proto};
    ASSERT_EQ(1, protos.size());
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        static char const* const expected_surface_strings[] = {
            "Plane: x=-50",
            "Plane: x=50",
            "Plane: y=-50",
            "Plane: y=50",
            "Plane: z=-50",
            "Plane: z=50",
            "Plane: x=-1",
            "Plane: x=1",
            "Plane: y=-1.5",
            "Plane: y=1.5",
            "Plane: z=-2",
            "Plane: z=2",
            "Plane: n={0.86603,0,-0.5}, d=-2.6340",
            "Plane: n={0.86603,0,-0.5}, d=0.36602",
            "Plane: y=0",
            "Plane: y=4",
            "Plane: n={0.5,0,0.86603}, d=1.4641",
            "Plane: n={0.5,0,0.86603}, d=6.4641",
        };
        static char const* const expected_volume_strings[] = {
            "any(-0, +1, -2, +3, -4, +5)",
            "all(+6, -7, +8, -9, +10, -11, +12, -13, +14, -15, +16, -17)",
            R"(all(+0, -1, +2, -3, +4, -5, any(-6, +7, -8, +9, -10, +11, -12, +13, -14, +15, -16, +17)))"};
        static char const* const expected_md_strings[] = {
            "",
            "",
            "world_box@mx",
            "",
            "world_box@px",
            "",
            "world_box@my",
            "",
            "world_box@py",
            "",
            "world_box@mz",
            "",
            "world_box@pz",
            "",
            "[EXTERIOR]",
            "first@mx",
            "",
            "first@px",
            "",
            "first@my",
            "",
            "first@py",
            "",
            "first@mz",
            "",
            "first@pz",
            "",
            "first",
            "second@mx",
            "",
            "second@px",
            "",
            "second@my",
            "",
            "second@py",
            "",
            "second@mz",
            "",
            "second@pz",
            "",
            "second",
            "",
            "isect",
            "world",
        };
        static char const* const expected_bound_strings[] = {
            "~14: {{{-50,-50,-50}, {50,50,50}}, {{-50,-50,-50}, {50,50,50}}}",
            "27: {{{-1,-1.5,-2}, {1,1.5,2}}, {{-1,-1.5,-2}, {1,1.5,2}}}",
            "40: {null, {{-1.55,0,1.08}, {3.55,4,6.92}}}",
            "~41: {null, {{-1,0,1.08}, {1,1.5,2}}}",
            "42: {null, {{-1,0,1.08}, {1,1.5,2}}}",
            "43: {null, {{-50,-50,-50}, {50,50,50}}}",
        };

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
        EXPECT_VEC_EQ(expected_bound_strings, bound_strings(u));
    }
}

//---------------------------------------------------------------------------//
using LarSphereTest = ProtoConstructorTest;

TEST_F(LarSphereTest, default)
{
    auto global_proto = this->load("lar-sphere");
    ProtoMap protos{*global_proto};

    ASSERT_EQ(1, protos.size());
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        static char const* const expected_surface_strings[] = {
            "Sphere: r=1000",
            "Sphere: r=110",
            "Sphere: r=100",
            "Plane: y=0",
        };
        static char const* const expected_volume_strings[] = {
            "+0",
            "all(-1, +2, any(+1, -2, -3), any(+1, -2, +3))",
            "all(-1, +2, +3)",
            "all(-1, +2, -3)",
            "-2",
            "all(-0, +2, any(+1, -2))",
        };
        static char const* const expected_md_strings[] = {
            "",
            "",
            "[EXTERIOR],world_sphere@s",
            "world_sphere",
            "det_shell@int.s,det_shell_bot@int.s,det_shell_top@int.s",
            "det_shell@int,det_shell_bot@int,det_shell_top@int",
            R"(det_shell@exc.s,det_shell_bot@exc.s,det_shell_top@exc.s,lar_sphere@s)",
            "det_shell@exc,det_shell_bot@exc,det_shell_top@exc,lar_sphere",
            "",
            R"(det_shell_bot@awm,det_shell_bot@awp,det_shell_top@awm,det_shell_top@awp,det_shell_top@azi)",
            "det_shell_bot@azi",
            "",
            "det_shell_top",
            "",
            "det_shell_bot",
            "",
            "detshell",
            "",
            "world",
        };
        static int const expected_volume_nodes[] = {2, 16, 12, 14, 7, 18};
        static char const expected_tree_string[]
            = R"json(["t",["~",0],["S",0],["~",2],["S",1],["~",4],["S",2],["~",6],["|",[4,7]],["S",3],["~",9],["|",[4,7,10]],["&",[5,6,9]],["|",[4,7,9]],["&",[5,6,10]],["&",[11,13]],["&",[5,6,11,13]],["&",[6,8]],["&",[3,6,8]]])json";

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
        EXPECT_VEC_EQ(expected_volume_nodes, volume_nodes(u));
        EXPECT_JSON_EQ(expected_tree_string, tree_string(u));
    }
}

//----------------------------------------------------------------------------//
using MultilevelTest = ProtoConstructorTest;

TEST_F(MultilevelTest, full_inline)
{
    this->setup_opts(R"json({
"_format": "g4org-options",
"explicit_interior_threshold": 1000,
"inline_childless": true,
"inline_singletons": "all",
"inline_unions": true,
"verbose_structure": false
})json");

    auto global_proto = this->load("multi-level");
    ProtoMap protos{*global_proto};
    auto parents = this->get_all_local_parents(protos);

    std::vector<std::string> const expected_parents[] = {
        {"topsph1,bg@world=",
         "topbox4,bg@world=",
         "boxsph1@1,topbox4",
         "boxsph2@1,topbox4",
         "boxtri@1,topbox4"},
        {"boxsph1@0,bg@box=", "boxsph2@0,bg@box=", "boxtri@0,bg@box="},
    };
    EXPECT_VEC_EQ(expected_parents, parents);
}

TEST_F(MultilevelTest, default)
{
    auto global_proto = this->load("multi-level");
    ProtoMap protos{*global_proto};
    auto parents = this->get_all_local_parents(protos);
    std::vector<std::string> const expected_parents[] = {
        {"topsph1,bg@world=<null>"},
        {"boxsph1@0,bg@box=", "boxsph2@0,bg@box=", "boxtri@0,bg@box="},
        {"boxsph1@1,bg@box_refl=",
         "boxsph2@1,bg@box_refl=",
         "boxtri@1,bg@box_refl="},
    };
    EXPECT_VEC_EQ(expected_parents, parents);
}

TEST_F(MultilevelTest, each_volume)
{
    this->setup_opts(R"json({
"_format": "g4org-options",
"explicit_interior_threshold": 0,
"inline_childless": false,
"inline_singletons": "none",
"inline_unions": false,
"implicit_parent_boundary": false,
"logic": "infix",
"verbose_structure": false
})json");

    auto global_proto = this->load("multi-level");
    ProtoMap protos{*global_proto};
    auto parents = this->get_all_local_parents(protos);
    std::vector<std::string> const expected_parents[]
        = {{}, {}, {}, {}, {}, {}, {}};
    EXPECT_VEC_EQ(expected_parents, parents);
}

//---------------------------------------------------------------------------//
using OneBoxTest = ProtoConstructorTest;

TEST_F(OneBoxTest, default)
{
    auto global_proto = this->load("one-box");
    ProtoMap protos{*global_proto};
    ASSERT_EQ(1, protos.size());
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        static char const* const expected_surface_strings[] = {
            "Plane: x=-500",
            "Plane: x=500",
            "Plane: y=-500",
            "Plane: y=500",
            "Plane: z=-500",
            "Plane: z=500",
        };
        static char const* const expected_volume_strings[] = {
            "any(-0, +1, -2, +3, -4, +5)",
            "all(+0, -1, +2, -3, +4, -5)",
        };
        static char const* const expected_md_strings[] = {
            "",
            "",
            "world_box@mx",
            "",
            "world_box@px",
            "",
            "world_box@my",
            "",
            "world_box@py",
            "",
            "world_box@mz",
            "",
            "world_box@pz",
            "",
            "[EXTERIOR]",
            "world_box",
        };

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
        EXPECT_EQ(GeoMatId{}, u.background);
    }
}

//---------------------------------------------------------------------------//
using SimpleCmsTest = ProtoConstructorTest;

TEST_F(SimpleCmsTest, default)
{
    // NOTE: GDML stores widths for box and cylinder Z; Geant4 uses halfwidths
    auto global_proto = this->load("simple-cms");
    ProtoMap protos{*global_proto};

    static std::string const expected_proto_names[] = {"world"};
    EXPECT_VEC_EQ(expected_proto_names, get_proto_names(protos));

    ASSERT_EQ(1, protos.size());
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        static char const* const expected_surface_strings[] = {
            "Plane: x=-1000",
            "Plane: x=1000",
            "Plane: y=-1000",
            "Plane: y=1000",
            "Plane: z=-2000",
            "Plane: z=2000",
            "Plane: z=-700",
            "Plane: z=700",
            "Cyl z: r=30",
            "Cyl z: r=125",
            "Cyl z: r=175",
            "Cyl z: r=275",
            "Cyl z: r=375",
            "Cyl z: r=700",
        };
        static char const* const expected_volume_strings[] = {
            "any(-0, +1, -2, +3, -4, +5)",
            "all(+6, -7, -8)",
            "all(+6, -7, any(-6, +7, +8), -9)",
            "all(+6, -7, any(-6, +7, +9), -10)",
            "all(+6, -7, any(-6, +7, +10), -11)",
            "all(+6, -7, any(-6, +7, +11), -12)",
            "all(+6, -7, any(-6, +7, +12), -13)",
        };
        static char const* const expected_fill_strings[]
            = {"<UNASSIGNED>", "m0", "m1", "m2", "m3", "m4", "m5"};
        static int const expected_volume_nodes[] = {11, 19, 23, 27, 31, 35, 39};

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_fill_strings, fill_strings(u));
        EXPECT_VEC_EQ(expected_volume_nodes, volume_nodes(u));
        EXPECT_EQ(GeoMatId{0}, u.background);
    }
}

//---------------------------------------------------------------------------//
using Testem3Test = ProtoConstructorTest;

TEST_F(Testem3Test, default)
{
    auto global_proto = this->load("testem3");
    ProtoMap protos{*global_proto};

    static std::string const expected_proto_names[]
        = {"world", "calorimeter", "layer"};
    EXPECT_VEC_EQ(expected_proto_names, get_proto_names(protos));

    ASSERT_EQ(3, protos.size());
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        auto surfaces = surface_strings(u);
        EXPECT_EQ(12, surfaces.size()) << repr(surfaces);

        auto transforms = transform_strings(u);
        EXPECT_EQ(4, transforms.size()) << repr(transforms);
        EXPECT_EQ("28: t=0", transforms[2]);

        auto bounds = bound_strings(u);
        ASSERT_EQ(transforms.size(), bounds.size());
        EXPECT_EQ(
            R"(28: {{{-20,-20,-20}, {20,20,20}}, {{-20,-20,-20}, {20,20,20}}})",
            bounds[2]);

        auto vols = volume_strings(u);
        ASSERT_EQ(3, vols.size());
        EXPECT_EQ("all(+6, -7, +8, -9, +10, -11)", vols[1]);
        EXPECT_EQ(GeoMatId{}, u.background);
    }
    {
        SCOPED_TRACE("calorimeter");
        auto u = this->build_unit(protos, UnivId{1});

        auto surfaces = surface_strings(u);
        EXPECT_EQ(49, surfaces.size()) << repr(surfaces);

        auto transforms = transform_strings(u);
        EXPECT_EQ(52, transforms.size()) << repr(transforms);

        auto bounds = bound_strings(u);
        ASSERT_EQ(transforms.size(), bounds.size());

        auto vols = volume_strings(u);
        ASSERT_EQ(51, vols.size());
        EXPECT_EQ("+54", vols.back());
        EXPECT_EQ(GeoMatId{0}, u.background);
    }
    {
        SCOPED_TRACE("layer");
        auto u = this->build_unit(protos, UnivId{2});

        static char const* const expected_surface_strings[] = {
            "Plane: x=-0.17",
        };
        static char const* const expected_volume_strings[]
            = {"F", "-6", "+6", "F"};
        static char const* const expected_md_strings[] = {
            "",
            "",
            "Absorber1@px,Absorber2,Absorber2@mx",
            "Absorber1",
        };
        static char const* const expected_bound_strings[] = {
            R"(0: {{{-0.17,-20,-20}, {0.4,20,20}}, {{-0.4,-20,-20}, {0.4,20,20}}})",
            R"(1: {{{-0.4,-20,-20}, {0.4,20,20}}, {{-0.4,-20,-20}, {0.4,20,20}}})",
            R"(2: {{{-0.17,-20,-20}, {0.4,20,20}}, {{-0.17,-20,-20}, {0.4,20,20}}})",
            R"(3: {{{-0.4,-20,-20}, {-0.17,20,20}}, {{-0.4,-20,-20}, {-0.17,20,20}}})",
        };
        static char const expected_tree_string[]
            = R"json(["t",["~",0],["S",6],["~",2]])json";

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
        EXPECT_VEC_EQ(expected_bound_strings, bound_strings(u));
        EXPECT_JSON_EQ(expected_tree_string, tree_string(u));
    }
}

// "Align" the calorimeter, which is placed once and would otherwise be
// inlined. Note that here everything is already axis-aligned, so we rotate 90
// degrees around z to simply switch x and y.
TEST_F(Testem3Test, aligned_calorimeter)
{
    // 90 degree rotation around z
    SquareMatrixReal3 const rot{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};
    opts_.universe_alignment["calorimeter"] = rot;

    auto global_proto = this->load("testem3");
    ProtoMap protos{*global_proto};

    // Check proto names
    static std::string const expected_proto_names[]
        = {"world", "calorimeter", "layer"};
    EXPECT_VEC_EQ(expected_proto_names, get_proto_names(protos));

    // Check that the calorimeter is placed with the inverse rotation
    auto const& daughters = global_proto->input().daughters;
    ASSERT_EQ(1, daughters.size());
    EXPECT_EQ("{{{0,1,0},{-1,0,0},{0,0,1}}, {0,0,0}}",
              transform_string(daughters[0].transform));

    // Check that we have one additional proto because the calorimeter is no
    // longer inlined
    ASSERT_EQ(3, protos.size());

    // Build the global unit
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        // NOTE: 6 calorimeter and 6 world surfaces
        auto surfaces = surface_strings(u);
        EXPECT_EQ(6 + 6, surfaces.size()) << repr(surfaces);

        auto transforms = transform_strings(u);
        EXPECT_EQ(4, transforms.size()) << repr(transforms);
        EXPECT_EQ("28: t=0", transforms[2]);  // calorimeter

        auto bounds = bound_strings(u);
        ASSERT_EQ(transforms.size(), bounds.size());
        EXPECT_EQ(
            R"(28: {{{-20,-20,-20}, {20,20,20}}, {{-20,-20,-20}, {20,20,20}}})",
            bounds[2]);  // calorimeter

        auto vols = volume_strings(u);
        ASSERT_EQ(3, vols.size());  // exterior, calorimeter, world
        EXPECT_EQ("all(+6, -7, +8, -9, +10, -11)", vols[1]);  // calorimeter
        EXPECT_EQ(GeoMatId{}, u.background);
    }

    // Build the calorimeter unit
    {
        SCOPED_TRACE("calorimeter");
        auto u = this->build_unit(protos, UnivId{1});

        // NOTE: 49 y surfaces (not 51, due to deduplication)
        auto surfaces = surface_strings(u);
        EXPECT_EQ(49, surfaces.size()) << repr(surfaces);

        auto transforms = transform_strings(u);
        EXPECT_EQ(52, transforms.size()) << repr(transforms);
        EXPECT_EQ("12: t=5 -> {{{0,-1,0},{1,0,0},{0,0,1}}, {0,-17.2,0}}",
                  transforms[5]);  // same slab as default case

        auto bounds = bound_strings(u);
        ASSERT_EQ(transforms.size(), bounds.size());
        EXPECT_EQ(
            R"(12: {{{-20,-17.6,-20}, {20,-16.8,20}}, {{-20,-17.6,-20}, {20,-16.8,20}}})",
            bounds[5]);  // same slab as default case

        auto vols = volume_strings(u);
        ASSERT_EQ(51, vols.size());  // slabs, then ext
        EXPECT_EQ("+54", vols.back());  // ext
        EXPECT_EQ(GeoMatId{0}, u.background);
    }

    // Build layer unit
    {
        SCOPED_TRACE("layer");
        auto u = this->build_unit(protos, UnivId{2});

        // Unchanged from the default case
        static char const* const expected_surface_strings[] = {
            "Plane: x=-0.17",
        };
        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
    }
}

// Align the "layer" logical volume, whose placements have translations
TEST_F(Testem3Test, aligned_layer)
{
    SquareMatrixReal3 const rot{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};
    opts_.universe_alignment["layer"] = rot;

    auto global_proto = this->load("testem3");
    ProtoMap protos{*global_proto};

    ASSERT_EQ(3, protos.size());

    // Check that a placement is done with inverse transformation applied
    auto const& daughters = global_proto->input().daughters;
    ASSERT_EQ(1, daughters.size());

    {
        SCOPED_TRACE("calorimeter");
        auto u = this->build_unit(protos, UnivId{1});
        EXPECT_EQ(49, surface_strings(u).size());
    }
    {
        SCOPED_TRACE("layer");
        auto u = this->build_unit(protos, UnivId{2});
        static char const* const expected_surface_strings[] = {
            "Plane: y=-0.17",
        };
        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
    }
}

TEST_F(Testem3Test, alignment_errors)
{
    SquareMatrixReal3 const rot{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};

    // Non-existent volume
    opts_.universe_alignment = {{"non-existent", rot}};
    EXPECT_THROW(this->load("testem3"), RuntimeError);

    // World volume
    opts_.universe_alignment = {{"world", rot}};
    EXPECT_THROW(this->load("testem3"), RuntimeError);

    // Volume without daughters
    opts_.universe_alignment = {{"pb", rot}};
    EXPECT_THROW(this->load("testem3"), RuntimeError);
}

//---------------------------------------------------------------------------//
using TilecalPlugTest = ProtoConstructorTest;

TEST_F(TilecalPlugTest, default)
{
    auto global_proto = this->load("tilecal-plug");
    ProtoMap protos{*global_proto};

    static std::string const expected_proto_names[] = {
        "Tile_ITCModule",
    };
    EXPECT_VEC_EQ(expected_proto_names, get_proto_names(protos));

    ASSERT_EQ(1, protos.size());

    {
        auto u = this->build_unit(protos, UnivId{0});

        static char const* const expected_surface_strings[] = {
            "Plane: z=-62.057",
            "Plane: z=62.057",
            "Plane: x=15.45",
            "Plane: n={0,0.99879,-0.049068}, d=17.711",
            "Plane: x=-15.45",
            "Plane: n={0,0.99879,0.049068}, d=-17.711",
            "Plane: z=-16.942",
            "Plane: z=-17.058",
            "Plane: x=5.965",
            "Plane: z=25.058",
            "Plane: n={0,0.99879,-0.049068}, d=17.636",
            "Plane: n={0,0.99879,0.049068}, d=-17.636",
        };
        static char const* const expected_fill_strings[]
            = {"<UNASSIGNED>", "m1", "m0", "m1"};
        static int const expected_volume_nodes[] = {14, 35, 34, 36};
        static char const expected_tree_string[]
            = R"json(["t",["~",0],["S",0],["~",2],["S",1],["~",4],["S",2],["~",6],["S",3],["~",8],["S",4],["~",10],["S",5],["~",12],["|",[3,4,6,8,11,13]],["S",6],["~",15],["|",[4,6,8,11,13,16]],["&",[5,7,9,10,12,15]],["S",7],["~",19],["S",8],["~",21],["|",[8,11,13,15,20,21]],["&",[9,10,12,16,19,22]],["&",[17,23]],["|",[18,24]],["S",9],["~",27],["S",10],["~",29],["S",11],["~",31],["|",[6,11,16,27,29,32]],["&",[7,10,15,28,30,31]],["&",[26,33]],["&",[2,5,7,9,10,12,17,23]]])json";

        if (CELERITAS_REAL_TYPE == CELERITAS_REAL_TYPE_DOUBLE)
        {
            // Slight change in plane when single precision
            EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        }
        EXPECT_VEC_EQ(expected_fill_strings, fill_strings(u));
        EXPECT_VEC_EQ(expected_volume_nodes, volume_nodes(u));
        EXPECT_JSON_EQ(expected_tree_string, tree_string(u));
        EXPECT_EQ(GeoMatId{}, u.background);
    }
}

//---------------------------------------------------------------------------//
using TiltedWiresTest = ProtoConstructorTest;

// Disable automatic alignment
TEST_F(TiltedWiresTest, unaligned)
{
    opts_.align_daughter_threshold = 0;

    auto global_proto = this->load("tilted-wires");
    ProtoMap protos{*global_proto};

    static std::string const expected_proto_names[]
        = {"world", "plane_u", "plane_v", "plane_z"};
    EXPECT_VEC_EQ(expected_proto_names, get_proto_names(protos));

    // All daughters are only translated because we have no alignment
    auto const& daughters = global_proto->input().daughters;
    ASSERT_EQ(3, daughters.size());
    EXPECT_EQ("{{-6,0,0}}", transform_string(daughters[0].transform));
    EXPECT_EQ("{{-2,0,0}}", transform_string(daughters[1].transform));
    EXPECT_EQ("{{2,0,0}}", transform_string(daughters[2].transform));

    // The wires in plane_u (uniformly tilted) contain general quadrics because
    // they aren't aligned
    auto u = this->build_unit(protos, UnivId{1});
    auto surfaces = surface_strings(u);
    ASSERT_EQ(12, surfaces.size());
    EXPECT_EQ("GQuadric: {1,0.75,0.25} {0,-0.86603,0} {0,9,-5.1962} 26.997",
              surfaces[2]);
}

// Same as "unaligned", but achieved by increasing align_daughter_threshold
TEST_F(TiltedWiresTest, unaligned_threshold)
{
    opts_.align_daughter_threshold = 5;
    opts_.align_daughter_fraction = 0.9;

    auto global_proto = this->load("tilted-wires");

    auto const& daughters = global_proto->input().daughters;
    ASSERT_EQ(3, daughters.size());
    EXPECT_EQ("{{-6,0,0}}", transform_string(daughters[0].transform));
}

// Allow automatic alignment
TEST_F(TiltedWiresTest, aligned)
{
    opts_.align_daughter_threshold = 2;
    opts_.align_daughter_fraction = 0.9;

    auto global_proto = this->load("tilted-wires");
    ProtoMap protos{*global_proto};

    // The plane_u is now rotated due to automatic alignment. The plane_v is
    // not because it doesn't meet align_daughter_fraction. The plane_z is
    // already axis-aligned
    auto const& daughters = global_proto->input().daughters;
    ASSERT_EQ(3, daughters.size());
    EXPECT_EQ("{{{1,0,0},{0,0.866025,0.5},{0,-0.5,0.866025}}, {-6,0,0}}",
              transform_string(daughters[0].transform));
    EXPECT_EQ("{{-2,0,0}}", transform_string(daughters[1].transform));
    EXPECT_EQ("{{2,0,0}}", transform_string(daughters[2].transform));

    // Wires in plane_u are axis-aligned cylinders (no general quadrics)
    auto u = this->build_unit(protos, UnivId{1});
    static char const* const expected_surface_strings[] = {
        "Plane: z=-13",
        "Plane: z=7",
        "Cyl z: r=0.05 at x=0, y=-5.1962",
        "Plane: z=-11",
        "Plane: z=9",
        "Cyl z: r=0.05 at x=0, y=-1.7321",
        "Plane: z=-9",
        "Plane: z=11",
        "Cyl z: r=0.05 at x=0, y=1.7321",
        "Plane: z=-7",
        "Plane: z=13",
        "Cyl z: r=0.05 at x=0, y=5.1962",
    };
    EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
}

// Lower the align_daughter_threshold so that plane_v is aligned
TEST_F(TiltedWiresTest, lowered_fraction)
{
    opts_.align_daughter_threshold = 2;
    opts_.align_daughter_fraction = 0.75;

    auto global_proto = this->load("tilted-wires");
    ProtoMap protos{*global_proto};

    // The plane_v is now rotated
    auto const& daughters = global_proto->input().daughters;
    ASSERT_EQ(3, daughters.size());
    EXPECT_EQ("{{{1,0,0},{0,0.866025,-0.5},{0,0.5,0.866025}}, {-2,0,0}}",
              transform_string(daughters[1].transform));

    // Three wires are axis-aligned; the fourth is still a general quadric
    auto u = this->build_unit(protos, UnivId{2});
    auto surfaces = surface_strings(u);
    ASSERT_EQ(12, surfaces.size());
    EXPECT_EQ("Cyl z: r=0.05 at x=0, y=-5.1962", surfaces[2]);
    EXPECT_EQ("GQuadric: {1,0.25,0.75} {0,-0.86603,0} {0,-5.1962,9} 26.997",
              surfaces[11]);
}

// An explicit alignment takes precedence over automatic alignment
TEST_F(TiltedWiresTest, manual_override)
{
    opts_.align_daughter_threshold = 2;
    opts_.align_daughter_fraction = 0.9;
    SquareMatrixReal3 const rot{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    opts_.universe_alignment["plane_u"] = rot;

    auto global_proto = this->load("tilted-wires");

    auto const& daughters = global_proto->input().daughters;
    ASSERT_EQ(3, daughters.size());
    EXPECT_EQ("{{{1,0,0},{0,1,0},{0,0,1}}, {-6,0,0}}",
              transform_string(daughters[0].transform));
}

// Bad values of align_daughter_fraction throw errors
TEST_F(TiltedWiresTest, fraction_errors)
{
    opts_.align_daughter_fraction = 0;
    EXPECT_THROW(this->load("tilted-wires"), RuntimeError);

    opts_.align_daughter_fraction = 0.25;
    EXPECT_THROW(this->load("tilted-wires"), RuntimeError);

    opts_.align_daughter_fraction = 0.5;
    EXPECT_THROW(this->load("tilted-wires"), RuntimeError);

    opts_.align_daughter_fraction = 1.5;
    EXPECT_THROW(this->load("tilted-wires"), RuntimeError);
}

//---------------------------------------------------------------------------//
using TwoBoxesTest = ProtoConstructorTest;

TEST_F(TwoBoxesTest, default)
{
    auto global_proto = this->load("two-boxes");
    ProtoMap protos{*global_proto};
    ASSERT_EQ(1, protos.size());
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        static char const* const expected_surface_strings[] = {
            "Plane: x=-500",
            "Plane: x=500",
            "Plane: y=-500",
            "Plane: y=500",
            "Plane: z=-500",
            "Plane: z=500",
            "Plane: x=-5",
            "Plane: x=5",
            "Plane: y=-5",
            "Plane: y=5",
            "Plane: z=-5",
            "Plane: z=5",
        };
        static char const* const expected_volume_strings[] = {
            "any(-0, +1, -2, +3, -4, +5)",
            "all(+6, -7, +8, -9, +10, -11)",
            "all(+0, -1, +2, -3, +4, -5, any(-6, +7, -8, +9, -10, +11))",
        };
        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
    }
}

//---------------------------------------------------------------------------//
using ZnenvTest = ProtoConstructorTest;

TEST_F(ZnenvTest, default)
{
    auto global_proto = this->load("znenv");
    ProtoMap protos{*global_proto};

    static char const* const expected_proto_names[] = {
        "World",
        "ZNTX",
        "ZN1",
        "ZNSL",
        "ZNST",
        "ZNG1",
        "ZNG2",
        "ZNG3",
        "ZNG4",
    };
    EXPECT_VEC_EQ(expected_proto_names, get_proto_names(protos));

    ASSERT_EQ(9, protos.size());
    {
        SCOPED_TRACE("World");
        auto u = this->build_unit(protos, UnivId{0});

        // clang-format off
        static char const* const expected_surface_strings[] = {
            "Plane: x=-50",   "Plane: x=50",    "Plane: y=-50",
            "Plane: y=50",    "Plane: z=-100",  "Plane: z=100",
            "Plane: x=-3.52", "Plane: x=0",     "Plane: y=-3.52",
            "Plane: y=3.52",  "Plane: z=-50",   "Plane: z=50",
            "Plane: x=3.52",  "Plane: x=-3.62", "Plane: x=3.62",
            "Plane: y=-3.62", "Plane: y=3.62",  "Plane: z=-50.1",
            "Plane: z=50.1",
        };
        static char const* const expected_fill_strings[] = {
            "<UNASSIGNED>",
            "{u=0, t=1}",
            "{u=1, t=2}",
            "m3",
            "m2",
            "m3",
        };
        static int const expected_volume_nodes[] = {14, 28, 32, 47, 49, 50};
        static char const expected_tree_string[]
            = R"json(["t",["~",0],["S",0],["~",2],["S",1],["~",4],["S",2],["~",6],["S",3],["~",8],["S",4],["~",10],["S",5],["~",12],["|",[3,4,7,8,11,12]],["S",6],["~",15],["S",7],["~",17],["S",8],["~",19],["S",9],["~",21],["S",10],["~",23],["S",11],["~",25],["|",[16,17,20,21,24,25]],["&",[15,18,19,22,23,26]],["S",12],["~",29],["|",[18,20,21,24,25,29]],["&",[17,19,22,23,26,30]],["S",13],["~",33],["S",14],["~",35],["S",15],["~",37],["S",16],["~",39],["S",17],["~",41],["S",18],["~",43],["|",[34,35,38,39,42,43]],["|",[16,20,21,24,25,29]],["&",[33,36,37,40,41,44,46]],["&",[27,31]],["&",[15,19,22,23,26,27,30,31]],["&",[2,5,6,9,10,13,45]]])json";
        // clang-format on

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_fill_strings, fill_strings(u));
        EXPECT_VEC_EQ(expected_volume_nodes, volume_nodes(u));
        EXPECT_JSON_EQ(expected_tree_string, tree_string(u));
        EXPECT_EQ(GeoMatId{}, u.background);
    }
    {
        // Lots of eliminations happen in ZNTX
        SCOPED_TRACE("ZNTX");

        static char const* const expected_surface_strings[] = {"Plane: y=0"};
        static char const* const expected_volume_strings[]
            = {"F", "-6", "+6", "F"};
        static char const* const expected_md_strings[] = {
            "",
            "",
            "TGeoBBox0x0,TGeoBBox0x0@my,TGeoBBox0x0@py",
            "TGeoBBox0x0",
        };
        static char const* const expected_bound_strings[] = {
            R"(0: {{{-1.76,0,-50}, {1.76,3.52,50}}, {{-1.76,-3.52,-50}, {1.76,3.52,50}}})",
            R"(1: {{{-1.76,-3.52,-50}, {1.76,3.52,50}}, {{-1.76,-3.52,-50}, {1.76,3.52,50}}})",
            R"(2: {{{-1.76,0,-50}, {1.76,3.52,50}}, {{-1.76,0,-50}, {1.76,3.52,50}}})",
            R"(3: {{{-1.76,-3.52,-50}, {1.76,0,50}}, {{-1.76,-3.52,-50}, {1.76,0,50}}})"};
        static char const* const expected_trans_strings[] = {
            "0: t=0 -> {}",
            "1: t=0",
            "2: t=2 -> {{0,1.76,0}}",
            "3: t=1 -> {{0,-1.76,0}}",
        };
        static char const* const expected_fill_strings[]
            = {"<UNASSIGNED>", "{u=0, t=1}", "{u=1, t=2}", "m2"};
        static int const expected_volume_nodes[] = {1, 3, 2, 1};
        static char const expected_tree_string[]
            = R"json(["t",["~",0],["S",6],["~",2]])json";

        auto u = this->build_unit(protos, UnivId{1});

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
        EXPECT_VEC_EQ(expected_bound_strings, bound_strings(u));
        EXPECT_VEC_EQ(expected_trans_strings, transform_strings(u));
        EXPECT_VEC_EQ(expected_fill_strings, fill_strings(u));
        EXPECT_VEC_EQ(expected_volume_nodes, volume_nodes(u));
        EXPECT_JSON_EQ(expected_tree_string, tree_string(u));
    }
    {
        SCOPED_TRACE("ZN1");
        auto u = this->build_unit(protos, UnivId{2});

        EXPECT_JSON_EQ(R"json({"py":10})json", count_surface_types(u));
    }
    {
        SCOPED_TRACE("ZNST");
        auto u = this->build_unit(protos, UnivId{4});

        static char const* const expected_surface_strings[] = {
            "Plane: x=-0.11",
            "Plane: x=-0.05",
            "Plane: y=0.05",
            "Plane: y=0.11",
            "Plane: x=0.05",
            "Plane: x=0.11",
            "Plane: y=-0.11",
            "Plane: y=-0.05",
        };
        static char const* const expected_volume_strings[] = {
            "F",
            "all(+6, -7, +8, -9)",
            "all(+8, -9, +10, -11)",
            "all(+6, -7, +12, -13)",
            "all(+10, -11, +12, -13)",
            R"(all(any(-6, +7, -8, +9), any(-8, +9, -10, +11), any(-6, +7, -12, +13), any(-10, +11, -12, +13)))",
        };

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_EQ(GeoMatId{}, u.background);
    }
    {
        SCOPED_TRACE("ZNG1");
        auto u = this->build_unit(protos, UnivId{5});
        static char const* const expected_surface_strings[]
            = {"Cyl z: r=0.01825"};
        static char const* const expected_volume_strings[] = {"F", "-6", "+6"};

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_EQ(GeoMatId{}, u.background);
    }
}

TEST_F(ZnenvTest, explicit_interior)
{
    this->setup_opts(R"json({
"_format": "g4org-options",
"csg_output_file": null,
"explicit_interior_threshold": 0,
"implicit_parent_boundary": false,
"inline_childless": false,
"inline_singletons": "none",
"inline_unions": false,
"logic": "infix",
"objects_output_file": null,
"org_output_file": null,
"tol": {"abs": 0.0001, "rel": 0.001},
"unit_length": 1.0,
"verbose_structure": false,
"verbose_volumes": false
})json");

    auto global_proto = this->load("znenv");
    ProtoMap protos{*global_proto};

    static std::string const expected_proto_names[] = {
        "World",
        "ZNENV",
        "ZNEU",
        "ZNTX",
        "ZN1",
        "ZNSL",
        "ZNST",
        "ZNG1",
        "ZNG2",
        "ZNG3",
        "ZNG4",
        "ZNF1",
        "ZNF2",
        "ZNF3",
        "ZNF4",
    };
    EXPECT_VEC_EQ(expected_proto_names, get_proto_names(protos));

    ASSERT_EQ(15, protos.size());
    {
        SCOPED_TRACE("global");
        auto u = this->build_unit(protos, UnivId{0});

        static char const* const expected_volume_strings[]
            = {"any(-0, +1, -2, +3, -4, +5)", "all(+6, -7, +8, -9, +10, -11)"};
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_EQ(GeoMatId{3}, u.background);
    }
    {
        SCOPED_TRACE("ZN1");
        auto u = this->build_unit(protos, UnivId{4});

        EXPECT_JSON_EQ(R"json({"px":2,"py":12,"pz":2})json",
                       count_surface_types(u));
    }
    {
        SCOPED_TRACE("ZNG1");
        auto u = this->build_unit(protos, UnivId{7});
        static char const* const expected_surface_strings[] = {
            "Plane: x=-0.3",
            "Plane: x=0.3",
            "Plane: y=-0.3",
            "Plane: y=0.3",
            "Plane: z=-500",
            "Plane: z=500",
            "Cyl z: r=0.1825",
        };
        static char const* const expected_volume_strings[]
            = {"any(-0, +1, -2, +3, -4, +5)", "all(+4, -5, -6)"};
        static char const* const expected_md_strings[] = {
            "",
            "",
            "ZNG10x0@mx",
            "",
            "ZNG10x0@px",
            "ZNG10x0@my",
            "",
            "ZNG10x0@py",
            "ZNF10x0@mz,ZNG10x0@mz",
            "",
            "ZNF10x0@pz,ZNG10x0@pz",
            "",
            "[EXTERIOR]",
            "ZNF10x0@cz",
            "",
            "ZNF10x0",
        };

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
        EXPECT_EQ(GeoMatId{1}, u.background);
    }
    {
        SCOPED_TRACE("ZNF1");
        auto u = this->build_unit(protos, UnivId{11});

        static char const* const expected_surface_strings[]
            = {"Plane: z=-500", "Plane: z=500", "Cyl z: r=0.1825"};
        static char const* const expected_volume_strings[]
            = {"any(-0, +1, +2)", "all(+0, -1, -2)"};
        static char const* const expected_md_strings[] = {
            "",
            "",
            "ZNF10x0@mz",
            "",
            "ZNF10x0@pz",
            "",
            "ZNF10x0@cz",
            "",
            "[EXTERIOR]",
            "ZNF10x0",
        };
        static char const* const expected_fill_strings[]
            = {"<UNASSIGNED>", "m0"};

        EXPECT_VEC_EQ(expected_surface_strings, surface_strings(u));
        EXPECT_VEC_EQ(expected_volume_strings, volume_strings(u));
        EXPECT_VEC_EQ(expected_md_strings, md_strings(u));
        EXPECT_VEC_EQ(expected_fill_strings, fill_strings(u));
        EXPECT_EQ(GeoMatId{}, u.background);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace g4org
}  // namespace celeritas
