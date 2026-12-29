//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/univ/LocalVolumeView.test.cc
//---------------------------------------------------------------------------//
#include "orange/univ/detail/LocalVolumeView.hh"

#include "corecel/Config.hh"

#include "corecel/cont/Range.hh"
#include "orange/OrangeGeoTestBase.hh"
#include "orange/OrangeInput.hh"
#include "orange/surf/PlaneAligned.hh"
#include "orange/surf/SphereCentered.hh"
#include "orange/univ/detail/InfixEvaluator.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace detail
{
namespace test
{
//---------------------------------------------------------------------------//
// TEST HARNESS
//---------------------------------------------------------------------------//

class VolumeViewTest : public ::celeritas::test::OrangeGeoTestBase
{
  protected:
    LocalVolumeView make_view(LocalVolumeId v) const
    {
        CELER_EXPECT(v);
        auto const& host_ref = this->host_params();
        return LocalVolumeView{
            host_ref, host_ref.simple_units[SimpleUnitId{0}], v};
    }

    void test_face_accessors(LocalVolumeView const& volumes)
    {
        auto faces = volumes.faces();
        ASSERT_EQ(faces.size(), volumes.num_faces());

        for (auto face_id : range(FaceId{volumes.num_faces()}))
        {
            LocalSurfaceId surf_id = faces[face_id.get()];
            EXPECT_EQ(surf_id, volumes.get_surface(face_id));
            EXPECT_EQ(face_id, volumes.find_face(surf_id));
        }
    }
};

//---------------------------------------------------------------------------//
/*!
 * Volumes whose logic is a plain AND of faces, an AND of OR-clauses, or
 * neither.
 *
 * The packed forms of the logic are checked against the infix evaluator for
 * every combination of face senses.
 */
class PackedLogicTest : public VolumeViewTest
{
  protected:
    void SetUp() override
    {
        using namespace logic;
        UnitInput input;
        input.label = "packed logic";
        input.bbox = {{-5, -5, -5}, {5, 5, 5}};
        input.surfaces = {PlaneX(0),
                          PlaneX(1),
                          PlaneY(0),
                          PlaneY(1),
                          PlaneZ(0),
                          PlaneZ(1),
                          SphereCentered(5)};
        input.surface_labels = {Label("x0"),
                                Label("x1"),
                                Label("y0"),
                                Label("y1"),
                                Label("z0"),
                                Label("z1"),
                                Label("world")};

        // Logic refers to the index in the sorted face list
        auto make_volume = [](char const* label,
                              std::vector<logic_int> faces,
                              std::vector<logic_int> logic) {
            VolumeInput vol;
            vol.label = label;
            for (auto f : faces)
            {
                vol.faces.push_back(LocalSurfaceId{f});
            }
            vol.logic = std::move(logic);
            vol.bbox = BBox::from_infinite();
            vol.zorder = ZOrder::media;
            return vol;
        };

        VolumeInput exterior = make_volume("exterior", {6}, {0});
        exterior.zorder = ZOrder::exterior;

        input.volumes = {
            exterior,
            // x0 < x < x1 and y0 < y < y1 and z0 < z < z1
            make_volume(
                "box",
                {0, 1, 2, 3, 4, 5},
                {0, 1, lnot, land, 2, land, 3, lnot, land, 4, land, 5, lnot, land}),
            // (x > x0 or y < y0) and z > z0
            make_volume("clauses", {0, 2, 4}, {0, 1, lnot, lor, 2, land}),
            // not (x > x0 and y > y0)
            make_volume("negated", {0, 2}, {0, 1, land, lnot}),
            // (x > x0 and y > y0) or z > z0
            make_volume("or_of_and", {0, 2, 4}, {0, 1, land, 2, lor}),
        };
        this->build_geometry(std::move(input));
    }

    LocalVolumeView find_view(char const* label) const
    {
        for (auto vol_id : range(LocalVolumeId{this->num_volumes()}))
        {
            if (this->id_to_label(vol_id) == label)
            {
                return this->make_view(vol_id);
            }
        }
        CELER_ASSERT_UNREACHABLE();
    }

    //! Compare a packed evaluation with the infix logic for all senses
    template<class F>
    void check_all_senses(LocalVolumeView const& vol, F&& eval_packed)
    {
        auto num_faces = vol.num_faces();
        ASSERT_LT(num_faces, 16);
        for (unsigned int bits = 0; bits < (1u << num_faces); ++bits)
        {
            auto calc_sense = [bits](FaceId face) {
                return (bits >> face.get()) & 1u ? Sense::outside
                                                 : Sense::inside;
            };
            bool expected = InfixEvaluator(vol.logic())(calc_sense);
            EXPECT_EQ(expected, eval_packed(calc_sense)) << "senses " << bits;
        }
    }
};

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//

TEST_F(VolumeViewTest, one_volume)
{
    // Build a volume that's infinite
    this->build_geometry(OneVolInput{});
    ASSERT_EQ(1, this->num_volumes());

    LocalVolumeView vol = this->make_view(LocalVolumeId{0});
    EXPECT_EQ(0, vol.num_faces());
    this->test_face_accessors(vol);

    // Test that nonexistent face returns "false" id
    EXPECT_EQ(FaceId{}, vol.find_face(LocalSurfaceId{123}));
    if (CELERITAS_DEBUG)
    {
        // Disallow empty surfaces (burden is on the caller to check for null)
        EXPECT_THROW(vol.get_surface(FaceId{}), DebugError);
        EXPECT_THROW(vol.find_face(LocalSurfaceId{}), DebugError);
    }
}

TEST_F(VolumeViewTest, five_volumes)
{
    this->build_geometry("five-volumes.org.json");

    std::vector<size_type> num_faces;
    std::vector<logic_int> flags;

    for (auto vol_id : range(LocalVolumeId{this->num_volumes()}))
    {
        LocalVolumeView vol = this->make_view(vol_id);
        num_faces.push_back(vol.num_faces());
        this->test_face_accessors(vol);
    }

    size_type const expected_num_faces[] = {1u, 7u, 7u, 2u, 11u, 1u};
    EXPECT_VEC_EQ(expected_num_faces, num_faces);

    {
        LocalVolumeView vol = this->make_view(LocalVolumeId{0});
        EXPECT_FALSE(vol.internal_surfaces());
        EXPECT_FALSE(vol.implicit_vol());
        EXPECT_TRUE(vol.simple_safety());
        EXPECT_TRUE(vol.simple_intersection());
    }
    {
        LocalVolumeView vol = this->make_view(LocalVolumeId{4});
        EXPECT_TRUE(vol.internal_surfaces());
        EXPECT_FALSE(vol.implicit_vol());
        EXPECT_TRUE(vol.simple_safety());
        EXPECT_FALSE(vol.simple_intersection());
    }
}

TEST_F(PackedLogicTest, conjunction)
{
    LocalVolumeView box = this->find_view("box");
    EXPECT_TRUE(box.pure_conjunction());
    EXPECT_FALSE(this->find_view("clauses").pure_conjunction());
    EXPECT_FALSE(this->find_view("negated").pure_conjunction());
    EXPECT_FALSE(this->find_view("or_of_and").pure_conjunction());

    // Term k: face ID in bits [5k, 5k+4), required "outside" sense in bit 4
    this->check_all_senses(box, [&box](auto&& calc_sense) {
        std::uint64_t terms = box.conjunction_terms();
        for (auto n = box.num_faces(); n != 0; --n, terms >>= 5)
        {
            FaceId face{static_cast<FaceId::size_type>(terms & 0xfu)};
            if (static_cast<bool>(calc_sense(face))
                != static_cast<bool>(terms & 0x10u))
            {
                return false;
            }
        }
        return true;
    });
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
