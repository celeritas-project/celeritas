//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/vg/VgBasicTrackView.test.cc
//---------------------------------------------------------------------------//
#include "geocel/vg/VgBasicTrackView.hh"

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
//---------------------------------------------------------------------------//
//! Result of crossing a boundary
struct CrossResult
{
    real_type distance{0};  // [cm]
    Real3 normal;
    std::string before;
    std::string after;

    struct Tol
    {
        double distance{Test::coarse_eps};
        double normal{Test::coarse_eps};
    };

    static constexpr char class_str[] = "CrossResult";

    friend std::ostream& operator<<(std::ostream& os, CrossResult const& r)
    {
        return os << '{' << CELER_REPR_ATTR(r, distance) << ", "
                  << CELER_REPR_ATTR(r, normal) << ", "
                  << CELER_REPR_ATTR(r, before) << ", "
                  << CELER_REPR_ATTR(r, after) << '}';
    }

    friend bool is_ref_eq(AssertionHelper& helper,
                          CrossResult const& expected,
                          CrossResult const& actual,
                          Tol const& tol)
    {
        RefComparer<CrossResult> compare{helper, expected, actual};
        CELER_INVOKE_TYPE_ATTR_TOL(
            compare.is_soft_eq, CrossResult, distance, tol.distance);
        CELER_INVOKE_TYPE_ATTR_TOL(
            compare.is_soft_eq, CrossResult, normal, tol.normal);
        CELER_INVOKE_TYPE_ATTR(compare.is_eq, CrossResult, before);
        CELER_INVOKE_TYPE_ATTR(compare.is_eq, CrossResult, after);
        return static_cast<bool>(compare);
    }

    friend bool is_ref_eq(AssertionHelper& helper,
                          CrossResult const& expected,
                          CrossResult const& actual)
    {
        return is_ref_eq(helper, expected, actual, {});
    }
};

//---------------------------------------------------------------------------//
/*!
 * Test surface normals and reentrant crossings of the basic track view.
 *
 * The \c two-boxes geometry has a 10 cm cube ("inner") centered at the origin
 * of a 1000 cm cube ("world"). The normal points outward from the \em current
 * volume.
 */
class VgBasicTrackViewTest : public VecgeomTestBase
{
  protected:
    using StateStore = StateDataStore<VecgeomStateData, MemSpace::host>;

    std::string_view gdml_basename() const override { return "two-boxes"; }

    VgBasicTrackView make_view(Real3 const& pos_cm, Real3 dir);
    std::string volume_name(VgBasicTrackView const&) const;
    CrossResult move_cross(VgBasicTrackView&) const;
    CrossResult flip_cross(VgBasicTrackView&) const;

  private:
    StateStore store_;
};

//---------------------------------------------------------------------------//
VgBasicTrackView VgBasicTrackViewTest::make_view(Real3 const& pos_cm, Real3 dir)
{
    if (!store_)
    {
        store_ = StateStore{this->geometry()->host_ref(), 1};
    }
    VgBasicTrackView geo{
        this->geometry()->host_ref(), store_.ref(), TrackSlotId{0}};
    geo = GeoTrackInitializer{from_cm(pos_cm), dir};
    return geo;
}

//---------------------------------------------------------------------------//
std::string VgBasicTrackViewTest::volume_name(VgBasicTrackView const& geo) const
{
    if (geo.is_outside())
    {
        return "[OUTSIDE]";
    }
    return to_string(this->geometry()->impl_volumes().at(geo.impl_volume_id()));
}

//---------------------------------------------------------------------------//
CrossResult VgBasicTrackViewTest::move_cross(VgBasicTrackView& geo) const
{
    CrossResult result;
    result.before = this->volume_name(geo);

    auto next = geo.find_next_step(from_cm(1000));
    EXPECT_TRUE(next.boundary);
    result.distance = to_cm(next.distance);
    geo.move_to_boundary(next.distance);
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());

    geo.cross_boundary();
    EXPECT_NE(GeoStatus::error, geo.geo_status());
    result.normal = geo.normal();
    result.after = this->volume_name(geo);
    return result;
}

//---------------------------------------------------------------------------//
CrossResult VgBasicTrackViewTest::flip_cross(VgBasicTrackView& geo) const
{
    CrossResult result;
    result.before = this->volume_name(geo);
    Real3 const dir = geo.dir();
    geo.set_dir({-dir[0], -dir[1], -dir[2]});
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    geo.cross_boundary();
    EXPECT_NE(GeoStatus::error, geo.geo_status());
    EXPECT_TRUE(geo.is_on_boundary());
    result.normal = geo.normal();
    result.after = this->volume_name(geo);
    return result;
}

//---------------------------------------------------------------------------//
// Entering the daughter from the mother
TEST_F(VgBasicTrackViewTest, enter_daughter)
{
    auto geo = this->make_view({-20, 0, 0}, {1, 0, 0});

    CrossResult enter{15, {-1, 0, 0}, "world", "inner"};
    EXPECT_REF_EQ(enter, this->move_cross(geo));
    CrossResult exit{0, {1, 0, 0}, "inner", "world"};
    EXPECT_REF_EQ(exit, this->flip_cross(geo));
    enter.distance = 0;
    EXPECT_REF_EQ(enter, this->flip_cross(geo));
    EXPECT_REF_EQ(exit, this->flip_cross(geo));
    EXPECT_REF_EQ(enter, this->flip_cross(geo));
}

// Exiting the daughter into the mother
TEST_F(VgBasicTrackViewTest, exit_daughter)
{
    auto geo = this->make_view({0, 0, 0}, {1, 0, 0});

    CrossResult exit{5, {-1, 0, 0}, "inner", "world"};
    EXPECT_REF_EQ(exit, this->move_cross(geo));
    CrossResult enter{0, {1, 0, 0}, "world", "inner"};
    EXPECT_REF_EQ(enter, this->flip_cross(geo));
    exit.distance = 0;
    EXPECT_REF_EQ(exit, this->flip_cross(geo));
    EXPECT_REF_EQ(enter, this->flip_cross(geo));
    EXPECT_REF_EQ(exit, this->flip_cross(geo));
}

// Exiting the world: no returning from outside
TEST_F(VgBasicTrackViewTest, exit_world)
{
    auto geo = this->make_view({-20, 0, 0}, {-1, 0, 0});

    CrossResult ref{480, {1, 0, 0}, "world", "[OUTSIDE]"};
    EXPECT_REF_EQ(ref, this->move_cross(geo));
}

//---------------------------------------------------------------------------//
//! The LAr sphere has touching sibling volumes
class VgLarSphereTest : public VgBasicTrackViewTest
{
  protected:
    std::string_view gdml_basename() const override { return "lar-sphere"; }
};

// Exit the sphere into a sibling (the shell's top half)
TEST_F(VgLarSphereTest, sibling_enter)
{
    auto geo = this->make_view({50, 10, 0}, {1, 0, 0});

    Real3 const n{0.99498743710662, 0.1, 0};
    EXPECT_REF_EQ(
        (CrossResult{
            49.498743710662, {-n[0], -n[1], -n[2]}, "sphere", "detshell_top"}),
        this->move_cross(geo));
    EXPECT_REF_EQ((CrossResult{0, n, "detshell_top", "sphere"}),
                  this->flip_cross(geo));
    EXPECT_REF_EQ(
        (CrossResult{0, {-n[0], -n[1], -n[2]}, "sphere", "detshell_top"}),
        this->flip_cross(geo));
}

// Enter the sphere from the sibling shell
TEST_F(VgLarSphereTest, sibling_exit)
{
    auto geo = this->make_view({105, 5, 0}, {-1, 0, 0});

    Real3 const n{-0.998749217771909, -0.05, 0};
    EXPECT_REF_EQ(
        (CrossResult{
            5.12507822280911, {-n[0], -n[1], -n[2]}, "detshell_top", "sphere"}),
        this->move_cross(geo));
    EXPECT_REF_EQ((CrossResult{0, n, "sphere", "detshell_top"}),
                  this->flip_cross(geo));
    EXPECT_REF_EQ(
        (CrossResult{0, {-n[0], -n[1], -n[2]}, "detshell_top", "sphere"}),
        this->flip_cross(geo));
}

// Siblings at the same level of the same parent
TEST_F(VgLarSphereTest, sibling_halves)
{
    auto geo = this->make_view({105, 5, 0}, {0, -1, 0});

    Real3 const n{0, -1, 0};
    EXPECT_REF_EQ((CrossResult{5, {0, 1, 0}, "detshell_top", "detshell_bot"}),
                  this->move_cross(geo));
    EXPECT_REF_EQ((CrossResult{0, n, "detshell_bot", "detshell_top"}),
                  this->flip_cross(geo));
    EXPECT_REF_EQ((CrossResult{0, {0, 1, 0}, "detshell_top", "detshell_bot"}),
                  this->flip_cross(geo));
}

// Exit a child and its parent into the world
TEST_F(VgLarSphereTest, exit_to_grandparent)
{
    auto geo = this->make_view({105, 5, 0}, {1, 0, 0});

    Real3 const n{0.9989664079925413, 0.045454545454545456, 0};
    EXPECT_REF_EQ(
        (CrossResult{
            4.886304879179548, {-n[0], -n[1], -n[2]}, "detshell_top", "world"}),
        this->move_cross(geo));
    EXPECT_REF_EQ((CrossResult{0, n, "world", "detshell_top"}),
                  this->flip_cross(geo));
    EXPECT_REF_EQ(
        (CrossResult{0, {-n[0], -n[1], -n[2]}, "detshell_top", "world"}),
        this->flip_cross(geo));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
