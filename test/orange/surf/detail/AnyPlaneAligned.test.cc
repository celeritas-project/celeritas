//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/surf/detail/AnyPlaneAligned.test.cc
//---------------------------------------------------------------------------//
#include "orange/surf/detail/AnyPlaneAligned.hh"

#include <vector>

#include "corecel/math/ArrayUtils.hh"
#include "orange/surf/PlaneAligned.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace detail
{
namespace test
{
//---------------------------------------------------------------------------//

class AnyPlaneAlignedTest : public ::celeritas::test::Test
{
  protected:
    //! Check that the runtime-axis plane matches the compile-time one
    template<Axis T>
    void check_axis(real_type position)
    {
        PlaneAligned<T> const expected{position};
        AnyPlaneAligned const actual{static_cast<unsigned int>(to_int(T)),
                                     position};

        // Points on the plane, in front of it and behind it, and directions
        // toward it, away from it and parallel to it
        std::vector<real_type> const offsets{-2.5, -1e-12, 0, 1e-12, 3};
        std::vector<Real3> const dirs{{1, 0, 0},
                                      {-1, 0, 0},
                                      {0, 1, 0},
                                      {0, -1, 0},
                                      {0, 0, 1},
                                      {0, 0, -1},
                                      make_unit_vector(Real3{1, 1, 1}),
                                      make_unit_vector(Real3{-1, 2, -3}),
                                      make_unit_vector(Real3{3, -1, 2})};

        for (real_type offset : offsets)
        {
            Real3 pos{0.25, -0.5, 0.75};
            pos[to_int(T)] = position + offset;
            EXPECT_EQ(expected.calc_sense(pos), actual.calc_sense(pos));

            for (Real3 const& dir : dirs)
            {
                for (auto on_surface : {SurfaceState::off, SurfaceState::on})
                {
                    auto exp_isect
                        = expected.calc_intersections(pos, dir, on_surface);
                    auto act_isect
                        = actual.calc_intersections(pos, dir, on_surface);
                    EXPECT_EQ(exp_isect[0], act_isect[0])
                        << "axis " << to_int(T) << ", offset " << offset
                        << ", dir " << dir[0] << ' ' << dir[1] << ' '
                        << dir[2];
                }
            }
        }
    }
};

TEST_F(AnyPlaneAlignedTest, matches_plane_aligned)
{
    for (real_type position : {-1.5, 0.0, 2.0})
    {
        this->check_axis<Axis::x>(position);
        this->check_axis<Axis::y>(position);
        this->check_axis<Axis::z>(position);
    }
}

TEST_F(AnyPlaneAlignedTest, parallel)
{
    // A track parallel to the plane never intersects it, on either side
    AnyPlaneAligned const plane{1, 2.0};
    Real3 const dir{1, 0, 0};
    EXPECT_EQ(no_intersection(),
              plane.calc_intersections({0, 1, 0}, dir, SurfaceState::off)[0]);
    EXPECT_EQ(no_intersection(),
              plane.calc_intersections({0, 3, 0}, dir, SurfaceState::off)[0]);
    EXPECT_EQ(no_intersection(),
              plane.calc_intersections({0, 2, 0}, dir, SurfaceState::off)[0]);
}

TEST_F(AnyPlaneAlignedTest, intersect)
{
    // Moving toward the plane from below and above; moving away
    AnyPlaneAligned const plane{2, 1.0};
    EXPECT_SOFT_EQ(
        2.0,
        plane.calc_intersections({0, 0, -1}, {0, 0, 1}, SurfaceState::off)[0]);
    EXPECT_SOFT_EQ(4.0,
                   plane.calc_intersections(
                       {0, 0, 3}, {0, 0, -0.5}, SurfaceState::off)[0]);
    EXPECT_EQ(
        no_intersection(),
        plane.calc_intersections({0, 0, 3}, {0, 0, 1}, SurfaceState::off)[0]);
    EXPECT_EQ(
        no_intersection(),
        plane.calc_intersections({0, 0, 1}, {0, 0, 1}, SurfaceState::on)[0]);
    EXPECT_EQ(SignedSense::inside, plane.calc_sense({5, 5, 0}));
    EXPECT_EQ(SignedSense::on, plane.calc_sense({5, 5, 1}));
    EXPECT_EQ(SignedSense::outside, plane.calc_sense({5, 5, 2}));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
