//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/vg/VgBasicTrackView.test.cc
//---------------------------------------------------------------------------//
#include "geocel/vg/VgBasicTrackView.hh"

#include <string>
#include <vector>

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
//! Result of crossing a boundary and repeatedly reflecting back and forth
struct TraversalResult
{
    real_type distance{-1};  // [cm]
    std::vector<std::string> volume;  //!< After each crossing, starting before
    std::vector<Real3> normal;  //!< After each crossing, starting before

    struct Tol
    {
        double distance{Test::coarse_eps};
        double normal{Test::coarse_eps};
    };

    static constexpr char class_str[] = "TraversalResult";

    friend std::ostream& operator<<(std::ostream& os, TraversalResult const& r)
    {
        return os << '{' << CELER_REPR_ATTR(r, distance) << ", "
                  << CELER_REPR_ATTR(r, volume) << ", "
                  << CELER_REPR_ATTR(r, normal) << '}';
    }

    friend bool is_ref_eq(AssertionHelper& helper,
                          TraversalResult const& expected,
                          TraversalResult const& actual,
                          Tol const& tol)
    {
        RefComparer<TraversalResult> compare{helper, expected, actual};
        compare.record_result(
            SoftEqual<>{tol.distance}(expected.distance, actual.distance));
        CELER_INVOKE_TYPE_ATTR(compare.is_eq, TraversalResult, volume);
        CELER_INVOKE_TYPE_ATTR_TOL(
            compare.is_soft_eq, TraversalResult, normal, tol.normal);
        return static_cast<bool>(compare);
    }

    friend bool is_ref_eq(AssertionHelper& helper,
                          TraversalResult const& expected,
                          TraversalResult const& actual)
    {
        return is_ref_eq(helper, expected, actual, {});
    }
};

//---------------------------------------------------------------------------//
}  // namespace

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

    // Find and cross the first boundary, then reflect and return twice
    TraversalResult traverse(
        Real3 const& pos_cm, Real3 const& dir, bool reenter = true);
};

//---------------------------------------------------------------------------//
TraversalResult VgBasicTrackViewTest::traverse(
    Real3 const& pos_cm, Real3 const& dir, bool reenter)
{
    StateStore store{this->geometry()->host_ref(), 1};
    VgBasicTrackView geo(
        this->geometry()->host_ref(), store.ref(), TrackSlotId{0});
    auto const& vols = this->geometry()->impl_volumes();

    TraversalResult result;
    auto record = [&] {
        result.volume.push_back(
            geo.is_outside() ? std::string{"[OUTSIDE]"}
                             : to_string(vols.at(geo.impl_volume_id())));
    };
    auto const rev = Real3{-dir[0], -dir[1], -dir[2]};

    geo = GeoTrackInitializer{from_cm(pos_cm), dir};
    record();
    auto next = geo.find_next_step(from_cm(1000));
    EXPECT_TRUE(next.boundary);
    result.distance = to_cm(next.distance);
    geo.move_to_boundary(next.distance);
    EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
    result.normal.push_back(geo.normal());

    geo.cross_boundary();
    EXPECT_NE(GeoStatus::error, geo.geo_status());
    record();
    result.normal.push_back(geo.normal());
    if (!reenter)
    {
        return result;
    }

    // Reflect and return, then reflect and cross again
    for ([[maybe_unused]] auto i : range(2))
    {
        for (auto const& d : {rev, dir})
        {
            geo.set_dir(d);
            EXPECT_EQ(GeoStatus::boundary_inc, geo.geo_status());
            geo.cross_boundary();
            EXPECT_NE(GeoStatus::error, geo.geo_status());
            EXPECT_TRUE(geo.is_on_boundary());
            record();
            result.normal.push_back(geo.normal());
        }
    }
    return result;
}

//---------------------------------------------------------------------------//
// Entering the daughter from the mother
TEST_F(VgBasicTrackViewTest, enter_daughter)
{
    auto result = this->traverse({-20, 0, 0}, {1, 0, 0});

    TraversalResult ref;
    ref.distance = 15;
    ref.volume = {"world", "inner", "world", "inner", "world", "inner"};
    ref.normal = {
        {1, 0, 0}, {-1, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
    EXPECT_REF_EQ(ref, result);
}

// Exiting the daughter into the mother
TEST_F(VgBasicTrackViewTest, exit_daughter)
{
    auto result = this->traverse({0, 0, 0}, {1, 0, 0});

    TraversalResult ref;
    ref.distance = 5;
    ref.volume = {"inner", "world", "inner", "world", "inner", "world"};
    ref.normal = {
        {1, 0, 0}, {-1, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
    EXPECT_REF_EQ(ref, result);
}

// Exiting the world: no returning from outside
TEST_F(VgBasicTrackViewTest, exit_world)
{
    auto result = this->traverse({-20, 0, 0}, {-1, 0, 0}, false);

    TraversalResult ref;
    ref.distance = 480;
    ref.volume = {"world", "[OUTSIDE]"};
    ref.normal = {{-1, 0, 0}, {1, 0, 0}};
    EXPECT_REF_EQ(ref, result);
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
    auto result = this->traverse({50, 10, 0}, {1, 0, 0});

    TraversalResult ref;
    ref.distance = 49.498743710662;
    ref.volume = {"sphere",
                  "detshell_top",
                  "sphere",
                  "detshell_top",
                  "sphere",
                  "detshell_top"};
    Real3 const n{0.99498743710662, 0.1, 0};
    Real3 const m{-n[0], -n[1], -n[2]};
    ref.normal = {n, m, n, m, n, m};
    EXPECT_REF_EQ(ref, result);
}

// Enter the sphere from the sibling shell
TEST_F(VgLarSphereTest, sibling_exit)
{
    auto result = this->traverse({105, 5, 0}, {-1, 0, 0});

    TraversalResult ref;
    ref.distance = 5.12507822280911;
    ref.volume = {"detshell_top",
                  "sphere",
                  "detshell_top",
                  "sphere",
                  "detshell_top",
                  "sphere"};
    Real3 const n{-0.998749217771909, -0.05, 0};
    Real3 const m{-n[0], -n[1], -n[2]};
    ref.normal = {n, m, n, m, n, m};
    EXPECT_REF_EQ(ref, result);
}

// Siblings at the same level of the same parent
TEST_F(VgLarSphereTest, sibling_halves)
{
    auto result = this->traverse({105, 5, 0}, {0, -1, 0});

    TraversalResult ref;
    ref.distance = 5;
    ref.volume = {"detshell_top",
                  "detshell_bot",
                  "detshell_top",
                  "detshell_bot",
                  "detshell_top",
                  "detshell_bot"};
    Real3 const n{0, -1, 0};
    Real3 const m{0, 1, 0};
    ref.normal = {n, m, n, m, n, m};
    EXPECT_REF_EQ(ref, result);
}

// Exit a child and its parent into the world
TEST_F(VgLarSphereTest, exit_to_grandparent)
{
    auto result = this->traverse({105, 5, 0}, {1, 0, 0});

    TraversalResult ref;
    ref.distance = 4.886304879179548;
    ref.volume = {"detshell_top",
                  "world",
                  "detshell_top",
                  "world",
                  "detshell_top",
                  "world"};
    Real3 const n{0.9989664079925413, 0.045454545454545456, 0};
    Real3 const m{-n[0], -n[1], -n[2]};
    ref.normal = {n, m, n, m, n, m};
    EXPECT_REF_EQ(ref, result);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
