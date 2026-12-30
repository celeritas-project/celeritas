//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/vg/VgBasicTrackView.test.cc
//---------------------------------------------------------------------------//
#include "geocel/vg/VgBasicTrackView.hh"

#include <exception>
#include <string>

#include "corecel/data/StateDataStore.hh"
#include "geocel/UnitUtils.hh"
#include "geocel/vg/VecgeomData.hh"
#include "geocel/vg/VecgeomParams.hh"

#include "VecgeomTestBase.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
namespace
{
//---------------------------------------------------------------------------//
//! Persistent state and local navigator
class Nav
{
  public:
    using NavView = vecgeom::NavView;
    using StateStore = StateDataStore<VecgeomStateData, MemSpace::host>;
    using ParamsRef = NativeCRef<VecgeomParamsData>;

    // Construct and initialize at a position in centimeters
    Nav(ParamsRef const& params, Real3 const& pos_cm, Real3 const& dir);

    //! Access the nav view
    NavView& view() { return view_; }

    //! Calculate the normal from the current to next volume
    Real3 normal() const { return to_array(view_.CalcNextNormal()); }

  private:
    StateStore store_;
    NavView::NavSetupT setup_;
    VgReal3 pos_;
    VgReal3 dir_;
    NavView view_;
};

//---------------------------------------------------------------------------//
//! Result of stepping to the first boundary and querying the normal
struct BoundaryResult
{
    std::string volume_before;
    std::string volume_after;
    real_type distance{-1};  // [cm]
    Real3 normal{0, 0, 0};  //!< On the boundary
    Real3 normal_set_dir{0, 0, 0};  //!< After reversing direction
};

//---------------------------------------------------------------------------//
//! Result of crossing, reversing direction, and returning
struct ReentrantResult
{
    std::string volume_after_cross;
    std::string volume_after_recross;
    vecgeom::NavFindResultKind find_kind{};
    real_type find_distance{-1};  // [cm]
    Real3 normal{0, 0, 0};  //!< After re-finding the boundary
};

//---------------------------------------------------------------------------//
Nav::Nav(ParamsRef const& params, Real3 const& pos_cm, Real3 const& dir)
    : store_{params, 1}
    , setup_{params.scalars.world<MemSpace::host>()}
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

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Test when VecGeom can provide a surface normal.
 *
 * The \c two-boxes geometry has a 10 cm cube ("inner") centered at the origin
 * of a 1000 cm cube ("world"), so we can check the normal when entering a
 * daughter, exiting a daughter into its mother, and exiting the mother out of
 * the world. VecGeom defines the normal as pointing from the \em current
 * volume toward the \em next volume, which is calculated by \c
 * FindNextBoundary.
 */
class VgBasicTrackViewTest : public VecgeomTestBase
{
  protected:
    std::string_view gdml_basename() const override { return "two-boxes"; }

    //! Make a navigator
    Nav make_nav(Real3 const& pos_cm, Real3 const& dir)
    {
        return Nav{this->geometry()->host_ref(), pos_cm, dir};
    }

    // Name of the current volume in the nav view
    std::string volume_name(vecgeom::NavView const& view) const;

    // Move to the first boundary and get the normal
    BoundaryResult to_boundary(Real3 const& pos_cm, Real3 const& dir);

    // Cross the first boundary, reverse direction, and try to return
    ReentrantResult reflect_after_cross(Real3 const& pos_cm, Real3 const& dir);

    // Optical-style sequence using a full track view: cross, reflect, and
    // return *without* another find_next_step
    void check_optical_sequence(Real3 const& pos_cm,
                                Real3 const& dir,
                                std::string_view before,
                                std::string_view after,
                                Real3 const& normal);

    // Check normal and reentrant crossing for one traversal
    void check_traversal(Real3 const& pos,
                         Real3 const& dir,
                         std::string_view before,
                         std::string_view after,
                         real_type distance,
                         Real3 const& normal);
};

//---------------------------------------------------------------------------//
std::string VgBasicTrackViewTest::volume_name(
    vecgeom::NavView const& view) const
{
    if (view.IsOutside())
    {
        return "[OUTSIDE]";
    }
    auto const& vols = this->geometry()->impl_volumes();
    return to_string(vols.at(id_cast<ImplVolumeId>(view.GetLogicalVolumeId())));
}

//---------------------------------------------------------------------------//
BoundaryResult VgBasicTrackViewTest::to_boundary(Real3 const& pos_cm,
                                                 Real3 const& dir)
{
    BoundaryResult r;
    auto nav = this->make_nav(pos_cm, dir);
    auto& view = nav.view();
    r.volume_before = this->volume_name(view);

    auto found = view.FindNextBoundary(from_cm(1000));
    EXPECT_EQ(vecgeom::NavFindResultKind::hit, found.GetKind());
    r.distance = to_cm(found.GetDistance());

    view.MoveToBoundary(found.GetDistance());
    r.normal = nav.normal();

    // Reflect: normal should not change since it's tied to the transition
    view.ChangeDirection(to_vgvector(Real3{-dir[0], -dir[1], -dir[2]}));
    r.normal_set_dir = nav.normal();
    view.ChangeDirection(to_vgvector(dir));

    view.CrossBoundary();
    r.volume_after = this->volume_name(view);
    return r;
}

//---------------------------------------------------------------------------//
ReentrantResult VgBasicTrackViewTest::reflect_after_cross(Real3 const& pos_cm,
                                                          Real3 const& dir)
{
    ReentrantResult r;
    auto nav = this->make_nav(pos_cm, dir);
    auto& view = nav.view();
    auto found = view.FindNextBoundary(from_cm(1000));
    view.MoveToBoundary(found.GetDistance());
    view.CrossBoundary();
    r.volume_after_cross = this->volume_name(view);

    // Reverse direction as in a surface reflection
    view.ChangeDirection(to_vgvector(Real3{-dir[0], -dir[1], -dir[2]}));

    // Finding the next boundary reports a zero-distance reentrant
    auto refound = view.FindNextBoundary(from_cm(1000));
    r.find_kind = refound.GetKind();
    r.find_distance = to_cm(refound.GetDistance());
    r.normal = nav.normal();
    view.CrossBoundary();
    r.volume_after_recross = this->volume_name(view);
    return r;
}

//---------------------------------------------------------------------------//
void VgBasicTrackViewTest::check_optical_sequence(Real3 const& pos_cm,
                                                  Real3 const& dir,
                                                  std::string_view before,
                                                  std::string_view after,
                                                  Real3 const& normal)
{
    SCOPED_TRACE(::testing::Message() << "from " << pos_cm << " along " << dir);
    StateDataStore<VecgeomStateData, MemSpace::host> store{
        this->geometry()->host_ref(), 1};
    VgBasicTrackView geo(
        this->geometry()->host_ref(), store.ref(), TrackSlotId{0});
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
    geo.move_to_boundary(next.distance);
    // Normal points out of the current (pre-crossing) volume
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    EXPECT_VEC_SOFT_EQ(normal, geo.normal());
    geo.cross_boundary();
    EXPECT_NE(GeoStatus::error, geo.geo_status());
    EXPECT_EQ(after, name());
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    EXPECT_VEC_SOFT_EQ(neg_normal, geo.normal());

    // Reflect and return, then reflect and cross again
    for ([[maybe_unused]] auto i : range(2))
    {
        geo.set_dir(rev);
        EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
        geo.cross_boundary();
        EXPECT_NE(GeoStatus::error, geo.geo_status());
        EXPECT_TRUE(geo.is_on_boundary());
        EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
        EXPECT_EQ(before, name());
        EXPECT_VEC_SOFT_EQ(normal, geo.normal());

        geo.set_dir(dir);
        EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
        geo.cross_boundary();
        EXPECT_NE(GeoStatus::error, geo.geo_status());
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
    geo.move_to_boundary(next.distance);
    geo.set_dir(rev);
    EXPECT_EQ(GeoStatus::boundary_out, geo.geo_status());
    geo.cross_boundary();
    EXPECT_EQ(before, name());
    geo.set_dir(dir);
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
}

//---------------------------------------------------------------------------//
void VgBasicTrackViewTest::check_traversal(Real3 const& pos,
                                           Real3 const& dir,
                                           std::string_view before,
                                           std::string_view after,
                                           real_type distance,
                                           Real3 const& normal)
{
    SCOPED_TRACE(::testing::Message() << "from " << pos << " along " << dir);
    auto r = this->to_boundary(pos, dir);
    EXPECT_EQ(before, r.volume_before);
    EXPECT_EQ(after, r.volume_after);
    EXPECT_SOFT_EQ(distance, r.distance);
    EXPECT_VEC_SOFT_EQ(normal, r.normal);
    EXPECT_VEC_SOFT_EQ(normal, r.normal_set_dir);

    auto q = this->reflect_after_cross(pos, dir);
    EXPECT_EQ(after, q.volume_after_cross);
    EXPECT_EQ(vecgeom::NavFindResultKind::reentrant, q.find_kind);
    EXPECT_SOFT_EQ(0, q.find_distance);
    // Pointing from the post-crossing volume (current) to the pre-crossing
    EXPECT_VEC_SOFT_EQ((Real3{-normal[0], -normal[1], -normal[2]}), q.normal);
    EXPECT_EQ(before, q.volume_after_recross);
}

//---------------------------------------------------------------------------//
// The normal is only defined at a boundary
TEST_F(VgBasicTrackViewTest, no_normal_in_interior)
{
    auto nav = this->make_nav({-20, 0, 0}, {1, 0, 0});
    EXPECT_THROW(nav.normal(), std::exception);
}

//---------------------------------------------------------------------------//
// Entering the daughter from the mother: current is the mother, next is the
// daughter, so the normal is the negated daughter normal.
TEST_F(VgBasicTrackViewTest, enter_daughter)
{
    this->check_traversal(
        {-20, 0, 0}, {1, 0, 0}, "world", "inner", 15, {1, 0, 0});
}

// Exiting the daughter into the mother: current is the daughter, so the normal
// is the daughter's outward normal.
TEST_F(VgBasicTrackViewTest, exit_daughter)
{
    this->check_traversal({0, 0, 0}, {1, 0, 0}, "inner", "world", 5, {1, 0, 0});
}

// Exiting the mother out of the world: outward normal of the world solid.
// (There's no returning from outside the world.)
TEST_F(VgBasicTrackViewTest, exit_world)
{
    auto r = this->to_boundary({-20, 0, 0}, {-1, 0, 0});
    EXPECT_EQ("world", r.volume_before);
    EXPECT_EQ("[OUTSIDE]", r.volume_after);
    EXPECT_SOFT_EQ(480, r.distance);
    EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), r.normal);
    EXPECT_VEC_SOFT_EQ((Real3{-1, 0, 0}), r.normal_set_dir);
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
    this->check_optical_sequence(
        {-20, 0, 0}, {1, 0, 0}, "world", "inner", {1, 0, 0});
}

TEST_F(VgBasicTrackViewTest, optical_sequence_exit)
{
    this->check_optical_sequence(
        {0, 0, 0}, {1, 0, 0}, "inner", "world", {1, 0, 0});
}

TEST_F(VgLarSphereTest, optical_sequence_siblings)
{
    auto check = [&](auto&&... args) { this->check_optical_sequence(args...); };
    // sphere -> detshell_top and back, then detshell_top -> detshell_bot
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

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
