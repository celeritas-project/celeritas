//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/vg/VgBasicTrackView.test.cc
//---------------------------------------------------------------------------//
#include "geocel/vg/VgBasicTrackView.hh"

#include <exception>
#include <type_traits>

#include "corecel/data/StateDataStore.hh"
#include "geocel/UnitUtils.hh"
#include "geocel/vg/VecgeomData.hh"
#include "geocel/vg/VecgeomParams.hh"
#include "geocel/vg/VecgeomTrackView.hh"

#include "VecgeomTestBase.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
/*!
 * Test when VecGeom can provide a surface normal.
 *
 * The \c two-boxes geometry has a 10 cm cube ("inner") centered at the origin
 * of a 1000 cm cube ("world"), so we can check the normal when entering a
 * daughter, exiting a daughter into its mother, and exiting the mother out of
 * the world. VecGeom defines the normal as pointing from the \em current
 * volume toward the \em next volume, which is calculated by \c
 * FindNextBoundary and is only valid until \c CrossBoundary .
 */
class VgBasicTrackViewTest : public VecgeomTestBase
{
  protected:
    using NavView = vecgeom::NavView;
    using StateStore = StateDataStore<VecgeomStateData, MemSpace::host>;

    //! Result of stepping to a boundary and querying the normal
    struct BoundaryResult
    {
        real_type distance{-1};  // [cm]
        bool normal_at_init{true};
        bool normal_after_find{true};
        bool normal_on_boundary{false};
        Real3 normal{0, 0, 0};
        bool normal_after_set_dir{false};
        Real3 normal_set_dir{0, 0, 0};
        bool normal_after_cross{true};
        std::string volume_before;
        std::string volume_after;
    };

    //! Persistent state and local navigator
    class Nav
    {
      public:
        Nav(VgBasicTrackViewTest& test, Real3 const& pos_cm, Real3 const& dir)
            : store_{test.geometry()->host_ref(), 1}
            , setup_{test.geometry()->host_ref().scalars.world<MemSpace::host>()}
            , pos_{to_vgvector(from_cm(pos_cm))}
            , dir_{to_vgvector(dir)}
            , view_{setup_,
                    store_.ref().state[TrackSlotId{0}],
                    store_.ref().next_state[TrackSlotId{0}],
                    pos_,
                    dir_}
        {
            view_.Initialize(vecgeom::UnknownPath{}, pos_, dir_);
        }

        NavView& view() { return view_; }

        //! Whether the next-boundary normal is currently available
        bool has_normal(Real3* result = nullptr) const
        {
            try
            {
                auto n = view_.CalcNextNormal();
                if (result)
                {
                    *result = to_array(n);
                }
                return true;
            }
            catch (std::exception const&)
            {
                return false;
            }
        }

      private:
        StateStore store_;
        NavView::NavSetupT setup_;
        VgReal3 pos_;
        VgReal3 dir_;
        NavView view_;
    };

    std::string_view gdml_basename() const override { return "two-boxes"; }

    struct ReentrantResult
    {
        bool normal_after_cross{true};
        bool cross_without_find{true};
        vecgeom::NavFindResultKind find_kind{};
        real_type find_distance{-1};
        bool normal_after_find{false};
        Real3 normal{0, 0, 0};
        std::string volume_after_cross;
        std::string volume_after_recross;
    };

    //! Cross the first boundary, reverse direction, and try to return
    ReentrantResult reflect_after_cross(Real3 const& pos_cm, Real3 const& dir)
    {
        ReentrantResult r;
        Nav nav(*this, pos_cm, dir);
        auto& view = nav.view();
        auto found = view.FindNextBoundary(from_cm(1000));
        view.MoveToBoundary(found.GetDistance());
        view.CrossBoundary();
        r.volume_after_cross = this->volume_name(view);
        r.normal_after_cross = nav.has_normal();

        // Reverse direction as in a surface reflection
        Real3 rev{-dir[0], -dir[1], -dir[2]};
        view.ChangeDirection(to_vgvector(rev));
        try
        {
            // Cross again without finding the next step
            view.CrossBoundary();
            r.cross_without_find = true;
        }
        catch (std::exception const&)
        {
            r.cross_without_find = false;
        }
        EXPECT_EQ(r.volume_after_cross, this->volume_name(view));

        // Finding the next boundary reports a zero-distance reentrant
        auto refound = view.FindNextBoundary(from_cm(1000));
        r.find_kind = refound.GetKind();
        r.find_distance = to_cm(refound.GetDistance());
        r.normal_after_find = nav.has_normal(&r.normal);
        view.CrossBoundary();
        r.volume_after_recross = view.IsOutside() ? "[OUTSIDE]"
                                                  : this->volume_name(view);
        return r;
    }

    //! Name of the current volume in the nav view
    std::string volume_name(NavView const& view) const
    {
        auto const& vols = this->geometry()->impl_volumes();
        return to_string(
            vols.at(id_cast<ImplVolumeId>(view.GetLogicalVolumeId())));
    }

    //! Optical-style sequence using a full track view: cross, reflect, and
    //! return *without* another find_next_step
    template<class TrackView>
    void check_optical_sequence(Real3 const& pos_cm,
                                Real3 const& dir,
                                std::string_view before,
                                std::string_view after,
                                Real3 const& normal);

    // Check normal availability and reentrant crossing for one traversal
    void check_traversal(Real3 const& pos,
                         Real3 const& dir,
                         std::string_view before,
                         std::string_view after,
                         real_type distance,
                         Real3 const& normal);

    // Move to the first boundary and track when a normal is available
    BoundaryResult to_boundary(
        Real3 const& pos_cm, Real3 const& dir, Real3 const& flipped);
};

//---------------------------------------------------------------------------//
auto VgBasicTrackViewTest::to_boundary(Real3 const& pos_cm,
                                       Real3 const& dir,
                                       Real3 const& flipped) -> BoundaryResult
{
    BoundaryResult r;
    Nav nav(*this, pos_cm, dir);
    auto& view = nav.view();
    r.volume_before = this->volume_name(view);
    r.normal_at_init = nav.has_normal();

    auto found = view.FindNextBoundary(from_cm(1000));
    EXPECT_EQ(vecgeom::NavFindResultKind::hit, found.GetKind());
    r.distance = to_cm(found.GetDistance());
    // Not on the boundary yet
    r.normal_after_find = nav.has_normal();

    view.MoveToBoundary(found.GetDistance());
    r.normal_on_boundary = nav.has_normal(&r.normal);

    // Reflect: normal should not change since it's tied to the transition
    view.ChangeDirection(to_vgvector(flipped));
    r.normal_after_set_dir = nav.has_normal(&r.normal_set_dir);
    view.ChangeDirection(to_vgvector(dir));

    view.CrossBoundary();
    r.normal_after_cross = nav.has_normal();
    r.volume_after = view.IsOutside() ? "[OUTSIDE]" : this->volume_name(view);
    return r;
}

//---------------------------------------------------------------------------//
// Entering the daughter from the mother: current is the mother, next is the
// daughter, so the normal is the negated daughter normal.
TEST_F(VgBasicTrackViewTest, enter_daughter)
{
    auto r = this->to_boundary({-20, 0, 0}, {1, 0, 0}, {-1, 0, 0});
    EXPECT_EQ("world", r.volume_before);
    EXPECT_EQ("inner", r.volume_after);
    EXPECT_SOFT_EQ(15, r.distance);
    EXPECT_FALSE(r.normal_at_init);
    EXPECT_FALSE(r.normal_after_find);
    ASSERT_TRUE(r.normal_on_boundary);
    EXPECT_VEC_SOFT_EQ((Real3{1, 0, 0}), r.normal);
    ASSERT_TRUE(r.normal_after_set_dir);
    EXPECT_VEC_SOFT_EQ((Real3{1, 0, 0}), r.normal_set_dir);
    EXPECT_FALSE(r.normal_after_cross);
}

//---------------------------------------------------------------------------//
// Exiting the daughter into the mother: current is the daughter, so the normal
// is the daughter's outward normal.
TEST_F(VgBasicTrackViewTest, exit_daughter)
{
    auto r = this->to_boundary({0, 0, 0}, {1, 0, 0}, {-1, 0, 0});
    EXPECT_EQ("inner", r.volume_before);
    EXPECT_EQ("world", r.volume_after);
    EXPECT_SOFT_EQ(5, r.distance);
    EXPECT_FALSE(r.normal_at_init);
    EXPECT_FALSE(r.normal_after_find);
    ASSERT_TRUE(r.normal_on_boundary);
    EXPECT_VEC_SOFT_EQ((Real3{1, 0, 0}), r.normal);
    ASSERT_TRUE(r.normal_after_set_dir);
    EXPECT_VEC_SOFT_EQ((Real3{1, 0, 0}), r.normal_set_dir);
    EXPECT_FALSE(r.normal_after_cross);
}

//---------------------------------------------------------------------------//
// Exiting the mother out of the world: outward normal of the world solid.
TEST_F(VgBasicTrackViewTest, exit_world)
{
    auto r = this->to_boundary({-20, 0, 0}, {-1, 0, 0}, {1, 0, 0});
    EXPECT_EQ("world", r.volume_before);
    EXPECT_EQ("[OUTSIDE]", r.volume_after);
    EXPECT_SOFT_EQ(480, r.distance);
    EXPECT_FALSE(r.normal_at_init);
    EXPECT_FALSE(r.normal_after_find);
    ASSERT_TRUE(r.normal_on_boundary);
    EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), r.normal);
    ASSERT_TRUE(r.normal_after_set_dir);
    EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), r.normal_set_dir);
    EXPECT_FALSE(r.normal_after_cross);
}

//---------------------------------------------------------------------------//
/*!
 * Optical surface physics reflects a photon *after* crossing the boundary
 * (see \c InitBoundaryExecutor and \c PostBoundaryExecutor ): the track is
 * relocated into the post-volume, its direction is reversed, and it must
 * return to the pre-volume.
 */
using VgReentrantTest = VgBasicTrackViewTest;

// Enter the daughter, then reflect back into the mother
TEST_F(VgReentrantTest, reflect_in_daughter)
{
    auto r = this->reflect_after_cross({-20, 0, 0}, {1, 0, 0});
    EXPECT_EQ("inner", r.volume_after_cross);
    // Normal from the first crossing is gone after relocation
    EXPECT_FALSE(r.normal_after_cross);
    // Relocating back requires a new FindNextBoundary
    EXPECT_FALSE(r.cross_without_find);
    EXPECT_EQ(vecgeom::NavFindResultKind::reentrant, r.find_kind);
    EXPECT_SOFT_EQ(0, r.find_distance);
    // Normal is available, pointing from daughter (current) to mother (next)
    ASSERT_TRUE(r.normal_after_find);
    EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), r.normal);
    EXPECT_EQ("world", r.volume_after_recross);
}

// Exit the daughter, then reflect back into the daughter
TEST_F(VgReentrantTest, reflect_in_mother)
{
    auto r = this->reflect_after_cross({0, 0, 0}, {1, 0, 0});
    EXPECT_EQ("world", r.volume_after_cross);
    EXPECT_FALSE(r.normal_after_cross);
    EXPECT_FALSE(r.cross_without_find);
    EXPECT_EQ(vecgeom::NavFindResultKind::reentrant, r.find_kind);
    EXPECT_SOFT_EQ(0, r.find_distance);
    // Normal points from mother (current) to daughter (next)
    ASSERT_TRUE(r.normal_after_find);
    EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), r.normal);
    EXPECT_EQ("inner", r.volume_after_recross);
}

//---------------------------------------------------------------------------//
// SIBLINGS
//---------------------------------------------------------------------------//
//! The LAr sphere has touching sibling volumes
class VgLarSphereTest : public VgBasicTrackViewTest
{
  protected:
    std::string_view gdml_basename() const override { return "lar-sphere"; }
};

//---------------------------------------------------------------------------//
template<class TrackView>
void VgBasicTrackViewTest::check_optical_sequence(Real3 const& pos_cm,
                                                  Real3 const& dir,
                                                  std::string_view before,
                                                  std::string_view after,
                                                  Real3 const& normal)
{
    SCOPED_TRACE(::testing::Message() << "from " << pos_cm << " along " << dir);
    StateStore store{this->geometry()->host_ref(), 1};
    TrackView geo(this->geometry()->host_ref(), store.ref(), TrackSlotId{0});
    auto const& vols = this->geometry()->impl_volumes();
    auto name = [&] {
        return geo.is_outside() ? std::string{"[OUTSIDE]"}
                                : to_string(vols.at(geo.impl_volume_id()));
    };
    Real3 const rev{-dir[0], -dir[1], -dir[2]};
    Real3 const neg_normal{-normal[0], -normal[1], -normal[2]};

    geo = GeoTrackInitializer{from_cm(pos_cm), dir};
    ASSERT_EQ(before, name());
    auto next = geo.find_next_step(from_cm(1000));
    ASSERT_TRUE(next.boundary);
    if constexpr (std::is_same_v<TrackView, VgBasicTrackView>)
    {
        geo.move_to_boundary(next.distance);
    }
    else
    {
        geo.move_to_boundary();
    }
    // Normal points out of the current (pre-crossing) volume
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    EXPECT_VEC_SOFT_EQ(normal, geo.normal());
    geo.cross_boundary();
    EXPECT_FALSE(geo.failed());
    EXPECT_EQ(after, name());
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    EXPECT_VEC_SOFT_EQ(neg_normal, geo.normal());

    // Reflect and return, then reflect and cross again
    for ([[maybe_unused]] auto i : range(2))
    {
        geo.set_dir(rev);
        EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
        geo.cross_boundary();
        EXPECT_FALSE(geo.failed());
        EXPECT_TRUE(geo.is_on_boundary());
        EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
        EXPECT_EQ(before, name());
        EXPECT_VEC_SOFT_EQ(normal, geo.normal());

        geo.set_dir(dir);
        EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
        geo.cross_boundary();
        EXPECT_FALSE(geo.failed());
        EXPECT_TRUE(geo.is_on_boundary());
        EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
        EXPECT_EQ(after, name());
        EXPECT_VEC_SOFT_EQ(neg_normal, geo.normal());
    }

    // Crossing without changing direction does nothing
    geo.cross_boundary();
    EXPECT_EQ(after, name());
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());

    // Reflecting before crossing means the track never crosses
    geo = GeoTrackInitializer{from_cm(pos_cm), dir};
    next = geo.find_next_step(from_cm(1000));
    if constexpr (std::is_same_v<TrackView, VgBasicTrackView>)
    {
        geo.move_to_boundary(next.distance);
    }
    else
    {
        geo.move_to_boundary();
    }
    geo.set_dir(rev);
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    geo.cross_boundary();
    EXPECT_EQ(before, name());
    geo.set_dir(dir);
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
}

// Check one traversal: the normal's availability, then reflect after crossing
// and return to the pre-volume
void VgBasicTrackViewTest::check_traversal(Real3 const& pos,
                                           Real3 const& dir,
                                           std::string_view before,
                                           std::string_view after,
                                           real_type distance,
                                           Real3 const& normal)
{
    SCOPED_TRACE(::testing::Message() << "from " << pos << " along " << dir);
    auto r = this->to_boundary(pos, dir, {-dir[0], -dir[1], -dir[2]});
    EXPECT_EQ(before, r.volume_before);
    EXPECT_EQ(after, r.volume_after);
    EXPECT_SOFT_EQ(distance, r.distance);
    EXPECT_FALSE(r.normal_at_init);
    EXPECT_FALSE(r.normal_after_find);
    ASSERT_TRUE(r.normal_on_boundary);
    EXPECT_VEC_SOFT_EQ(normal, r.normal);
    ASSERT_TRUE(r.normal_after_set_dir);
    EXPECT_VEC_SOFT_EQ(normal, r.normal_set_dir);
    EXPECT_FALSE(r.normal_after_cross);

    auto q = this->reflect_after_cross(pos, dir);
    EXPECT_EQ(after, q.volume_after_cross);
    EXPECT_FALSE(q.normal_after_cross);
    EXPECT_FALSE(q.cross_without_find);
    EXPECT_EQ(vecgeom::NavFindResultKind::reentrant, q.find_kind);
    EXPECT_SOFT_EQ(0, q.find_distance);
    ASSERT_TRUE(q.normal_after_find);
    EXPECT_VEC_SOFT_EQ((Real3{-normal[0], -normal[1], -normal[2]}), q.normal);
    EXPECT_EQ(before, q.volume_after_recross);
}

// Exit the sphere into a sibling (the shell's top half): the exit pops to the
// world before relocating, but the normal comes from the sphere
TEST_F(VgLarSphereTest, sibling_enter)
{
    this->check_traversal({50, 10, 0},
                          {1, 0, 0},
                          "sphere",
                          "detshell_top",
                          49.498743710662,
                          {0.99498743710662, 0.1, 0});
}

// Enter the sphere from a daughter of the sibling shell
TEST_F(VgLarSphereTest, sibling_exit)
{
    this->check_traversal({105, 5, 0},
                          {-1, 0, 0},
                          "detshell_top",
                          "sphere",
                          5.12507822280911,
                          {-0.998749217771909, -0.05, 0});
}

// Siblings at the same level of the same parent
TEST_F(VgLarSphereTest, sibling_halves)
{
    this->check_traversal(
        {105, 5, 0}, {0, -1, 0}, "detshell_top", "detshell_bot", 5, {0, -1, 0});
    this->check_traversal(
        {105, -5, 0}, {0, 1, 0}, "detshell_bot", "detshell_top", 5, {0, 1, 0});
}

// Exit a child and its parent into the world
TEST_F(VgLarSphereTest, exit_to_grandparent)
{
    this->check_traversal({105, 5, 0},
                          {1, 0, 0},
                          "detshell_top",
                          "world",
                          4.886304879179548,
                          {0.9989664079925413, 0.045454545454545456, 0});
}

// Optical sequence through the track views
TEST_F(VgBasicTrackViewTest, optical_sequence_enter)
{
    this->check_optical_sequence<VgBasicTrackView>(
        {-20, 0, 0}, {1, 0, 0}, "world", "inner", {1, 0, 0});
    this->check_optical_sequence<VecgeomTrackView>(
        {-20, 0, 0}, {1, 0, 0}, "world", "inner", {1, 0, 0});
}

TEST_F(VgBasicTrackViewTest, optical_sequence_exit)
{
    this->check_optical_sequence<VgBasicTrackView>(
        {0, 0, 0}, {1, 0, 0}, "inner", "world", {1, 0, 0});
    this->check_optical_sequence<VecgeomTrackView>(
        {0, 0, 0}, {1, 0, 0}, "inner", "world", {1, 0, 0});
}

TEST_F(VgLarSphereTest, optical_sequence_siblings)
{
    for (int i = 0; i < 2; ++i)
    {
        // sphere -> detshell_top and back, then detshell_top -> detshell_bot
        auto check = [&](auto&&... args) {
            if (i == 0)
            {
                this->check_optical_sequence<VgBasicTrackView>(args...);
            }
            else
            {
                this->check_optical_sequence<VecgeomTrackView>(args...);
            }
        };
        check(Real3{50, 10, 0},
              Real3{1, 0, 0},
              "sphere",
              "detshell_top",
              Real3{0.99498743710662, 0.1, 0});
        check(Real3{105, 5, 0},
              Real3{0, -1, 0},
              "detshell_top",
              "detshell_bot",
              Real3{0, -1, 0});
        check(Real3{105, 5, 0},
              Real3{-1, 0, 0},
              "detshell_top",
              "sphere",
              Real3{-0.998749217771909, -0.05, 0});
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
