//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/LookupTableInteractor.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/optical/surface/model/LookupTableInteractor.hh"

#include <cmath>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include "corecel/cont/Span.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/data/ParamsDataStore.hh"
#include "corecel/grid/UniformGrid.hh"
#include "corecel/grid/UniformGridData.hh"
#include "corecel/math/Turn.hh"
#include "corecel/random/SequenceEngine.hh"
#include "celeritas/Constants.hh"
#include "celeritas/optical/surface/model/LookupTableInteractionModel.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace optical
{
namespace test
{
using namespace ::celeritas::test;
using Action = SurfaceInteraction::Action;
constexpr double pi = static_cast<double>(constants::pi);
constexpr size_type num_edges = 91;
//---------------------------------------------------------------------------//

class LookupTableInteractorTest : public ::celeritas::test::Test
{
  protected:
    //! Azimuth and polar angle (radians) of a table direction
    struct Angles
    {
        float azimuth;
        float polar;
    };
    using List = std::vector<Angles>;

    //! Number of one-degree bins in the default table
    static constexpr size_type num_bins = 90;

    //! Tolerance for angles that are stored in single precision
    static constexpr real_type tol = 1e-4;

    //! Build a table with the same lists for every degree
    void build(List const& reflection, List const& transmission = {})
    {
        std::vector<List> refls(num_bins, reflection);
        std::vector<List> trans;
        if (!transmission.empty())
        {
            trans.assign(num_bins, transmission);
        }
        this->build(num_bins, refls, trans);
    }

    //! Build a table with one-degree bins and distinct lists per bin
    void build(std::vector<List> const& reflection,
               std::vector<List> const& transmission)
    {
        this->build(num_bins, reflection, transmission);
    }

    //! Build a table with uniform bins from 0 to pi/2
    void build(size_type bins,
               std::vector<List> const& reflection,
               std::vector<List> const& transmission)
    {
        HostVal<LookupTableInteractionData> host;
        auto build_lists = CollectionBuilder{&host.lists};
        auto build_directions = CollectionBuilder{&host.directions};

        auto insert = [&](std::vector<List> const& bins) {
            std::vector<LookupTableList> lists;
            for (auto const& b : bins)
            {
                std::vector<LookupTableDirection> dirs;
                for (auto const& a : b)
                {
                    dirs.push_back(
                        {native_value_to<Turn_t<float>>(flt(a.azimuth)).value(),
                         native_value_to<Turn_t<float>>(flt(a.polar)).value()});
                }
                // Directions are equally likely: no cumulative distribution
                LookupTableList list;
                list.directions
                    = build_directions.insert_back(dirs.begin(), dirs.end());
                lists.push_back(list);
            }
            return build_lists.insert_back(lists.begin(), lists.end());
        };

        LookupTableRecord record;
        record.incident_polar
            = UniformGridData::from_bounds({0.0, pi / 2}, bins + 1);
        record.reflection = insert(reflection);
        record.transmission = insert(transmission);

        CollectionBuilder{&host.tables}.push_back(record);
        CollectionBuilder{&host.surfaces}.push_back(LookupTableId{0});
        data_ = ParamsDataStore<LookupTableInteractionData>{std::move(host)};
    }

    //! Incident direction at the given angle (rad) from the normal (+z)
    static Real3 incident_rad(double theta)
    {
        return {static_cast<real_type>(std::sin(theta)),
                0,
                -static_cast<real_type>(std::cos(theta))};
    }

    //! Incident direction at the given angle (deg) from the normal (+z)
    static Real3 incident(double degrees)
    {
        return incident_rad(native_value_from(Turn_t<double>{degrees / 360}));
    }

    //! Sample with the given random number sequence
    SurfaceInteraction sample(
        std::vector<double> const& seq,
        Real3 const& dir,
        ReflectivityAction action = ReflectivityAction::interact) const
    {
        Real3 const pol = make_unit_vector(
            Real3{real_type{0.3}, 1, real_type{0.2} * dir[0]});
        return this->sample(
            seq, dir, make_unit_vector(make_orthogonal(pol, dir)), action);
    }

    //! Sample with the given incident polarization
    SurfaceInteraction sample(std::vector<double> const& seq,
                              Real3 const& dir,
                              Real3 const& pol,
                              ReflectivityAction action) const
    {
        return this->sample(seq, dir, pol, Real3{0, 0, 1}, action);
    }

    //! Sample with the given incident polarization and surface normal
    SurfaceInteraction sample(std::vector<double> const& seq,
                              Real3 const& dir,
                              Real3 const& pol,
                              Real3 const& normal,
                              ReflectivityAction action) const
    {
        auto const& ref = data_.host_ref();
        SequenceEngine rng = SequenceEngine::from_reals(make_span(seq));
        return LookupTableInteractor{
            ref, ref.tables[LookupTableId{0}], action, dir, pol, normal}(rng);
    }

    static float flt(double v) { return static_cast<float>(v); }

    //! Polar angle in turns, in single precision, from radians
    static Turn_t<float> turn_f(double radians)
    {
        return native_value_to<Turn_t<float>>(flt(radians));
    }

    static real_type polar(SurfaceInteraction const& result)
    {
        return std::acos(result.direction[2]);
    }

    ParamsDataStore<LookupTableInteractionData> data_;
};

//---------------------------------------------------------------------------//
// Incidence angle selects the table bin
TEST_F(LookupTableInteractorTest, angle_bins)
{
    // Bin i has a single reflection direction with polar angle (i + 1) / 100
    std::vector<List> refls;
    for (size_type i = 0; i < num_bins; ++i)
    {
        refls.push_back(List{{0.f, flt((i + 1) * 0.01)}});
    }
    this->build(refls, {});

    auto check = [&](double degrees, size_type expected_bin) {
        auto result = this->sample({0.5}, this->incident(degrees));
        EXPECT_EQ(Action::reflected, result.action) << degrees;
        EXPECT_SOFT_NEAR(
            real_type((expected_bin + 1) * 0.01), polar(result), tol)
            << degrees;
    };
    check(0.5, 0);
    check(1.001, 1);
    check(1.999, 1);
    check(45.5, 45);
    check(89.9, 89);
}

//---------------------------------------------------------------------------//
// An angle just below the last grid point is in the last bin, even where the
// grid index rounds up to the grid point (single precision: 1.57079625 gives
// index 90 of 91 points)
TEST(IncidentBinTest, below_last_grid_point)
{
    UniformGridData const data
        = UniformGridData::from_bounds({0, pi / 2}, num_edges);
    UniformGrid const grid{data};
    auto find_incident_bin = &LookupTableInteractor::find_incident_bin;

    EXPECT_EQ(0, find_incident_bin(grid, 0));
    EXPECT_EQ(89, find_incident_bin(grid, real_type(1.57079625)));
    EXPECT_EQ(
        89, find_incident_bin(grid, std::nextafter(grid.back(), real_type{0})));
    EXPECT_EQ(89, find_incident_bin(grid, grid.back()));
    EXPECT_EQ(89, find_incident_bin(grid, real_type(2)));
    // Just below the start of the last bin
    EXPECT_EQ(88,
              find_incident_bin(grid, std::nextafter(grid[89], real_type{0})));
    EXPECT_EQ(89, find_incident_bin(grid, grid[89]));
}

//---------------------------------------------------------------------------//
// Uniform bins other than one degree: three bins with edges {0, pi/6, pi/3,
// pi/2}
TEST_F(LookupTableInteractorTest, three_bins)
{
    this->build(
        3, {List{{0.f, 0.1f}}, List{{0.f, 0.2f}}, List{{0.f, 0.3f}}}, {});

    auto polar_at = [&](double theta) {
        auto result = this->sample({0.5}, this->incident_rad(theta));
        EXPECT_EQ(Action::reflected, result.action) << theta;
        return polar(result);
    };
    // Just below and above each interior edge select different bins
    EXPECT_SOFT_NEAR(real_type{0.1}, polar_at(pi / 6 - 0.001), tol);
    EXPECT_SOFT_NEAR(real_type{0.2}, polar_at(pi / 6 + 0.001), tol);
    EXPECT_SOFT_NEAR(real_type{0.2}, polar_at(pi / 3 - 0.001), tol);
    EXPECT_SOFT_NEAR(real_type{0.3}, polar_at(pi / 3 + 0.001), tol);
    EXPECT_SOFT_NEAR(real_type{0.1}, polar_at(0.0), tol);
    // The last edge belongs to the last bin
    EXPECT_SOFT_NEAR(real_type{0.3}, polar_at(pi / 2), tol);
}

//---------------------------------------------------------------------------//
// The reflectivity action selects reflection or transmission
TEST_F(LookupTableInteractorTest, action)
{
    this->build(List{{0.f, 0.5f}}, List{{0.f, 2.5f}});
    Real3 const dir = this->incident(30);
    {
        auto result = this->sample({0.5}, dir, ReflectivityAction::interact);
        EXPECT_EQ(Action::reflected, result.action);
        EXPECT_SOFT_NEAR(0.5, polar(result), tol);
    }
    {
        auto result = this->sample({0.5}, dir, ReflectivityAction::refract);
        EXPECT_EQ(Action::refracted, result.action);
        EXPECT_SOFT_NEAR(2.5, polar(result), tol);
    }
}

//---------------------------------------------------------------------------//
// Azimuth and polar angle map to a direction in the (t, s, n) frame
TEST_F(LookupTableInteractorTest, direction)
{
    double const el = pi / 4;
    Real3 const dir = this->incident(30);
    real_type const c = static_cast<real_type>(std::cos(el));
    real_type const s = static_cast<real_type>(std::sin(el));

    // Incident (sin30, 0, -cos30): s = n x d = +y, t = s x n = +x
    this->build(List{{0.f, flt(el)}});
    {
        auto result = this->sample({0.5}, dir);
        EXPECT_VEC_NEAR((Real3{s, 0, c}), result.direction, tol);
    }
    this->build(List{{flt(pi / 2), flt(el)}});
    {
        auto result = this->sample({0.5}, dir);
        EXPECT_VEC_NEAR((Real3{0, s, c}), result.direction, tol);
    }
    this->build(List{{flt(-pi / 2), flt(el)}});
    {
        auto result = this->sample({0.5}, dir);
        EXPECT_VEC_NEAR((Real3{0, -s, c}), result.direction, tol);
    }

    // Incident along +x-z diagonal in the xz plane flips the frame: d with
    // negative x has s = -y
    this->build(List{{flt(pi / 2), flt(el)}});
    {
        auto result = this->sample({0.5}, Real3{-dir[0], 0, dir[2]});
        EXPECT_VEC_NEAR((Real3{0, -s, c}), result.direction, tol);
    }

    // Exactly normal incidence: s = n x e is -x for polarization +y, and t is
    // +y; polar angle and unit length are preserved
    {
        Real3 const pol{0, 1, 0};
        auto result = this->sample(
            {0.5}, Real3{0, 0, -1}, pol, ReflectivityAction::interact);
        EXPECT_SOFT_NEAR(el, polar(result), tol);
        EXPECT_SOFT_EQ(1.0, norm(result.direction));
        EXPECT_VEC_NEAR((Real3{-s, 0, c}), result.direction, tol);
        this->build(List{{0.f, flt(el)}});
        result = this->sample(
            {0.5}, Real3{0, 0, -1}, pol, ReflectivityAction::interact);
        EXPECT_VEC_NEAR((Real3{0, s, c}), result.direction, tol);
    }
}

//---------------------------------------------------------------------------//
// Normal incidence on a surface whose normal is not along z: the in-plane axes
// are chosen from the normal, and the azimuth has no reference
TEST_F(LookupTableInteractorTest, normal_incidence_oblique_normal)
{
    Real3 const normal = make_unit_vector(Real3{2, 2, 1});
    Real3 const dir = -normal;
    Real3 const pol = make_unit_vector(
        make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));

    for (double el : {0.4, 2.5})
    {
        SCOPED_TRACE(el);
        this->build(List{{0.7f, flt(el)}}, List{{0.7f, flt(el)}});
        auto result = this->sample({0.5},
                                   dir,
                                   pol,
                                   normal,
                                   el < pi / 2 ? ReflectivityAction::interact
                                               : ReflectivityAction::refract);
        EXPECT_EQ(el < pi / 2 ? Action::reflected : Action::refracted,
                  result.action);
        EXPECT_SOFT_EQ(1.0, norm(result.direction));
        EXPECT_SOFT_NEAR(
            std::cos(el), dot_product(result.direction, normal), tol);
        EXPECT_SOFT_EQ(1.0, norm(result.polarization));
        EXPECT_SOFT_NEAR(
            0, dot_product(result.polarization, result.direction), tol);
    }
}

//---------------------------------------------------------------------------//
// A transmitted direction that is almost opposite to the incident direction
// (both nearly along the surface) cannot rotate the polarization: it is kept
// and made perpendicular to the new direction
TEST_F(LookupTableInteractorTest, transmission_backward_tangent)
{
    // Incident 1e-6 radian above the surface plane (moving in +x), and
    // transmitted 1e-6 radian below it, backward (azimuth of half a turn)
    constexpr double eps = 1e-6;
    this->build(List{{0.f, 0.1f}}, List{{flt(pi), flt(pi / 2 + eps)}});
    Real3 const dir
        = make_unit_vector(Real3{1, 0, -static_cast<real_type>(eps)});
    Real3 const pol{0, 1, 0};
    auto result = this->sample({0.5}, dir, pol, ReflectivityAction::refract);
    EXPECT_EQ(Action::refracted, result.action);
    EXPECT_LT(dot_product(dir, result.direction), -0.999);
    // The polarization is the incident one, made perpendicular
    EXPECT_SOFT_EQ(1.0, norm(result.polarization));
    EXPECT_SOFT_NEAR(
        0, dot_product(result.polarization, result.direction), tol);
    EXPECT_SOFT_NEAR(1.0, std::fabs(result.polarization[1]), tol);
}

//---------------------------------------------------------------------------//
// A normal and direction that are not aligned with the axes
TEST_F(LookupTableInteractorTest, oblique_normal)
{
    Real3 const normal = make_unit_vector(Real3{1, 2, 2});
    // Perpendicular to the normal
    Real3 const w = make_unit_vector(cross_product(normal, Real3{0, 0, 1}));
    double const theta = native_value_from(Turn_t<double>{40.0 / 360});
    Real3 dir;
    for (size_type i = 0; i < 3; ++i)
    {
        dir[i] = static_cast<real_type>(std::sin(theta)) * w[i]
                 - static_cast<real_type>(std::cos(theta)) * normal[i];
    }
    dir = make_unit_vector(dir);
    ASSERT_LT(dot_product(dir, normal), 0);
    Real3 const pol = make_unit_vector(
        make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));

    // Forward in-plane direction, and the other in-plane axis
    Real3 const tangent = make_unit_vector(make_orthogonal(dir, normal));
    Real3 const side = cross_product(normal, tangent);

    // Reflected and transmitted cases
    for (auto [azimuth, el] : {std::pair<double, double>{0.6, 0.9},
                               std::pair<double, double>{-1.0, 2.3}})
    {
        SCOPED_TRACE(el);
        this->build(List{{flt(azimuth), flt(el)}},
                    List{{flt(azimuth), flt(el)}});
        auto result = this->sample({0.5},
                                   dir,
                                   pol,
                                   normal,
                                   el < pi / 2 ? ReflectivityAction::interact
                                               : ReflectivityAction::refract);
        EXPECT_EQ(el < pi / 2 ? Action::reflected : Action::refracted,
                  result.action);

        // Polar angle relative to the normal, azimuth relative to the plane of
        // incidence
        EXPECT_SOFT_EQ(1.0, norm(result.direction));
        EXPECT_SOFT_NEAR(
            std::cos(el), dot_product(result.direction, normal), tol);
        EXPECT_SOFT_NEAR(std::atan2(dot_product(result.direction, side),
                                    dot_product(result.direction, tangent)),
                         azimuth,
                         tol);

        // Polarization stays a unit vector perpendicular to the direction
        EXPECT_SOFT_EQ(1.0, norm(result.polarization));
        EXPECT_SOFT_NEAR(
            0, dot_product(result.polarization, result.direction), tol);
    }
}

//---------------------------------------------------------------------------//
// Choose uniformly among the directions of a list
TEST_F(LookupTableInteractorTest, direction_selection)
{
    this->build(List{{0.f, 0.1f}, {0.f, 0.2f}, {0.f, 0.3f}, {0.f, 0.4f}});
    Real3 const dir = this->incident(10);
    EXPECT_SOFT_NEAR(0.1, polar(this->sample({0.0}, dir)), tol);
    EXPECT_SOFT_NEAR(0.2, polar(this->sample({0.3}, dir)), tol);
    EXPECT_SOFT_NEAR(0.3, polar(this->sample({0.6}, dir)), tol);
    EXPECT_SOFT_NEAR(0.4, polar(this->sample({0.999}, dir)), tol);
}

//---------------------------------------------------------------------------//
// Polarization is a unit vector perpendicular to the new direction
TEST_F(LookupTableInteractorTest, polarization)
{
    this->build(List{{0.7f, 0.9f}, {-2.0f, 0.2f}},
                List{{0.3f, 2.5f}, {2.0f, 1.9f}});
    for (double degrees : {0.0, 0.3, 20.0, 60.0, 85.0})
    {
        Real3 const dir = this->incident(degrees);
        for (auto action :
             {ReflectivityAction::interact, ReflectivityAction::refract})
        {
            for (double pick : {0.1, 0.9})
            {
                auto result = this->sample({pick}, dir, action);
                EXPECT_EQ(action == ReflectivityAction::interact
                              ? Action::reflected
                              : Action::refracted,
                          result.action);
                EXPECT_TRUE(result.is_valid());
                EXPECT_SOFT_EQ(1.0, norm(result.direction));
                EXPECT_SOFT_EQ(1.0, norm(result.polarization));
                EXPECT_SOFT_NEAR(
                    real_type{0},
                    dot_product(result.direction, result.polarization),
                    real_type(1e-6));
            }
        }
    }
}

//---------------------------------------------------------------------------//
// Round-off in the incident polarization is not passed on
TEST_F(LookupTableInteractorTest, polarization_round_off)
{
    // Reflection to 0.3 rad and transmission to 2.5 rad from the normal
    this->build(List{{0.7f, 0.3f}}, List{{0.3f, 2.5f}});
    for (double degrees : {20.0, 60.0, 89.0})
    {
        // Incident polarization off by 1e-4 rad from transverse
        Real3 const dir = this->incident(degrees);
        Real3 pol = make_unit_vector(
            make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));
        pol = make_unit_vector(pol + real_type{1e-4} * dir);
        ASSERT_NEAR(1e-4, dot_product(dir, pol), 1e-6);

        for (auto action :
             {ReflectivityAction::interact, ReflectivityAction::refract})
        {
            auto result = this->sample({0.5}, dir, pol, action);
            EXPECT_TRUE(result.is_valid())
                << degrees << ' ' << static_cast<int>(action);
            EXPECT_SOFT_NEAR(real_type{0},
                             dot_product(result.direction, result.polarization),
                             real_type(1e-6))
                << degrees << ' ' << static_cast<int>(action);
        }
    }
}

//---------------------------------------------------------------------------//
// Reflection mirrors the polarization, transmission rotates it
TEST_F(LookupTableInteractorTest, polarization_values)
{
    // Incident at 30 degrees in the x-z plane: the in-plane perpendicular
    // vector is p = (sqrt(3)/2, 0, 1/2) and the out-of-plane one is y
    real_type const sqrt3 = static_cast<real_type>(std::sqrt(3.0));
    Real3 const dir = this->incident(30);
    Real3 const pol{real_type{0.6} * sqrt3 / 2, real_type{0.8}, real_type{0.3}};
    ASSERT_NEAR(0.0, dot_product(dir, pol), 1e-6);

    real_type const a = static_cast<real_type>(0.6 * std::sqrt(0.5));

    // Reflection to (1/sqrt2, 0, 1/sqrt2): the mirror flips the component
    // out of the plane
    this->build(List{{0.f, flt(pi / 4)}});
    {
        auto result
            = this->sample({0.5}, dir, pol, ReflectivityAction::interact);
        ASSERT_EQ(Action::reflected, result.action);
        EXPECT_VEC_NEAR((Real3{-a, -0.8, a}), result.polarization, tol);
    }

    // Transmission to (1/sqrt2, 0, -1/sqrt2): rotation by -15 degrees about
    // y keeps the out-of-plane component
    this->build(List{{0.f, 0.5f}}, List{{0.f, flt(3 * pi / 4)}});
    {
        auto result
            = this->sample({0.5}, dir, pol, ReflectivityAction::refract);
        ASSERT_EQ(Action::refracted, result.action);
        EXPECT_VEC_NEAR((Real3{a, 0.8, a}), result.polarization, tol);
    }
}

//---------------------------------------------------------------------------//
// An undeflected transmitted photon keeps its polarization
TEST_F(LookupTableInteractorTest, transmission_undeflected)
{
    // Polar angle 150 degrees from the normal at azimuth zero is the incident
    // direction at 30 degrees
    this->build(List{{0.f, 0.5f}}, List{{0.f, flt(5 * pi / 6)}});
    Real3 const dir = this->incident(30);
    real_type const sqrt3 = static_cast<real_type>(std::sqrt(3.0));
    Real3 const pol{real_type{0.6} * sqrt3 / 2, real_type{0.8}, real_type{0.3}};

    auto result = this->sample({0.5}, dir, pol, ReflectivityAction::refract);
    ASSERT_EQ(Action::refracted, result.action);
    EXPECT_VEC_NEAR(dir, result.direction, real_type(1e-6));
    EXPECT_VEC_NEAR(pol, result.polarization, real_type(1e-6));
}

//---------------------------------------------------------------------------//
// Direction (almost) unchanged still gives a unit polarization
TEST_F(LookupTableInteractorTest, no_deflection)
{
    // Polar angle pi at normal incidence returns the incident direction (d = -n)
    this->build(List{{0.f, 0.5f}}, List{{0.f, flt(pi)}});
    Real3 const dir{0, 0, -1};
    auto result = this->sample({0.5}, dir, ReflectivityAction::refract);
    EXPECT_VEC_NEAR(dir, result.direction, tol);
    EXPECT_EQ(Action::refracted, result.action);
    EXPECT_SOFT_NEAR(1.0, norm(result.polarization), tol);
    EXPECT_SOFT_NEAR(
        0.0, dot_product(result.direction, result.polarization), tol);
}

//---------------------------------------------------------------------------//
// A table without transmission data absorbs a refracted photon
TEST_F(LookupTableInteractorTest, absorption)
{
    List refl{{0.f, 0.5f}};
    List trans{{0.f, 2.5f}};
    Real3 const dir = this->incident(30);

    this->build(refl, trans);
    EXPECT_EQ(Action::refracted,
              this->sample({0.5}, dir, ReflectivityAction::refract).action);

    this->build(refl);
    EXPECT_EQ(Action::absorbed,
              this->sample({0.5}, dir, ReflectivityAction::refract).action);
    EXPECT_EQ(Action::reflected,
              this->sample({0.5}, dir, ReflectivityAction::interact).action);
}

//---------------------------------------------------------------------------//
// A direction 1e-4 radians from the normal keeps its angle (the cosine of
// that angle in single precision is exactly one)
TEST_F(LookupTableInteractorTest, near_normal)
{
    this->build(List{{0.f, 1e-4f}});
    auto const result = this->sample({0.5}, this->incident(0));
    EXPECT_EQ(Action::reflected, result.action);
    EXPECT_SOFT_NEAR(real_type{1e-4},
                     std::hypot(result.direction[0], result.direction[1]),
                     tol);
    EXPECT_SOFT_EQ(1.0, norm(result.direction));
}

//---------------------------------------------------------------------------//
// The reflectivity action selects the list; the polar angle of its direction
// (below or above a quarter turn) agrees with it
TEST_F(LookupTableInteractorTest, polar_sign)
{
    this->build(List{{0.f, 1.5f}}, List{{0.f, 1.7f}});
    Real3 const dir = this->incident(5);
    EXPECT_EQ(Action::reflected,
              this->sample({0.5}, dir, ReflectivityAction::interact).action);
    EXPECT_EQ(Action::refracted,
              this->sample({0.5}, dir, ReflectivityAction::refract).action);
}

//---------------------------------------------------------------------------//
// Weights select the direction by cumulative probability, and a uniform bin
// of the same table is not changed
class WeightedLookupTableInteractorTest : public LookupTableInteractorTest
{
  protected:
    //! Three directions with polar angles 0.1, 0.2, 0.3 and these weights,
    //! and a uniform bin of two directions
    void build_weighted(std::vector<float> const& weights)
    {
        using Turn = Turn_t<float>;
        inp::SurfaceLookupTable table;
        table.label = "weighted";
        table.incident_polar_grid
            = {Turn_t<double>{0}, Turn_t<double>{0.25}, 3};
        inp::SurfaceLookupTable::DirectionBin bin;
        for (size_type i = 0; i < weights.size(); ++i)
        {
            bin.push_back({Turn{0.f},
                           turn_f(0.1 * static_cast<double>(i + 1)),
                           weights[i]});
        }
        table.reflection
            = {bin,
               {{Turn{0.f}, turn_f(0.4), 1.f}, {Turn{0.f}, turn_f(0.5), 1.f}}};

        inp::LookupTableInteraction input;
        input.table = LookupTableId{0};
        model_ = std::make_unique<LookupTableInteractionModel>(
            SurfaceModelId{0},
            std::map<PhysSurfaceId, inp::LookupTableInteraction>{
                {PhysSurfaceId{0}, input}},
            std::vector<inp::SurfaceLookupTable>{table});
    }

    template<class Engine>
    SurfaceInteraction sample_model(Engine& rng, Real3 const& dir) const
    {
        auto const& ref = model_->host_ref();
        Real3 const pol
            = make_unit_vector(make_orthogonal(Real3{0.3, 1, 0.2}, dir));
        return LookupTableInteractor{ref,
                                     ref.tables[LookupTableId{0}],
                                     ReflectivityAction::interact,
                                     dir,
                                     pol,
                                     Real3{0, 0, 1}}(rng);
    }

    std::unique_ptr<LookupTableInteractionModel> model_;
};

// Cumulative distribution 0.1, 0.3, 1 for weights 1, 2, 7
TEST_F(WeightedLookupTableInteractorTest, cdf_boundaries)
{
    this->build_weighted({1, 2, 7});
    Real3 const dir = this->incident(10);
    auto polar_at = [&](double xi) {
        auto seq = std::vector<double>{xi};
        SequenceEngine rng = SequenceEngine::from_reals(make_span(seq));
        return polar(this->sample_model(rng, dir));
    };
    EXPECT_SOFT_NEAR(0.1, polar_at(0.0), tol);
    EXPECT_SOFT_NEAR(0.1, polar_at(0.0999), tol);
    EXPECT_SOFT_NEAR(0.2, polar_at(0.1001), tol);
    EXPECT_SOFT_NEAR(0.2, polar_at(0.2999), tol);
    EXPECT_SOFT_NEAR(0.3, polar_at(0.3001), tol);
    EXPECT_SOFT_NEAR(0.3, polar_at(0.99999), tol);

    // Uniform bin (45 degrees) in the same table: two equal halves
    Real3 const steep = this->incident(80);
    auto uniform_at = [&](double xi) {
        auto seq = std::vector<double>{xi};
        SequenceEngine rng = SequenceEngine::from_reals(make_span(seq));
        return polar(this->sample_model(rng, steep));
    };
    EXPECT_SOFT_NEAR(0.4, uniform_at(0.49), tol);
    EXPECT_SOFT_NEAR(0.5, uniform_at(0.51), tol);
}

// Frequencies of 3 directions with weights 1, 2, 7 are 10%, 20%, 70% within
// four standard deviations
TEST_F(WeightedLookupTableInteractorTest, frequencies)
{
    this->build_weighted({1, 2, 7});
    Real3 const dir = this->incident(10);
    std::mt19937 rng(20261216);
    constexpr size_type num_samples = 20000;
    std::vector<size_type> counts(3, 0);
    for (size_type i = 0; i < num_samples; ++i)
    {
        auto result = this->sample_model(rng, dir);
        ASSERT_EQ(Action::reflected, result.action);
        double const p = polar(result);
        counts[static_cast<size_type>(std::lround(p * 10)) - 1]++;
    }
    std::vector<double> const expected = {0.1, 0.2, 0.7};
    for (size_type k = 0; k < 3; ++k)
    {
        double const sigma = std::sqrt(expected[k] * (1 - expected[k])
                                       / static_cast<double>(num_samples));
        EXPECT_NEAR(expected[k],
                    static_cast<double>(counts[k]) / num_samples,
                    4 * sigma)
            << "direction " << k;
    }
}

// Weighted transmission of the second of two tables, whose grid extends half a
// degree beyond both ends (as for LBNL tables): identical bins share a
// cumulative distribution, but a bin with the same directions and other
// weights does not
TEST_F(WeightedLookupTableInteractorTest, second_table_wide_grid)
{
    using Turn = Turn_t<float>;
    using DirectionBin = inp::SurfaceLookupTable::DirectionBin;
    auto trans_bin = [](std::vector<float> const& weights) {
        DirectionBin bin;
        for (size_type i = 0; i < weights.size(); ++i)
        {
            bin.push_back({Turn{0.f},
                           turn_f(pi - 0.1 * static_cast<double>(i + 1)),
                           weights[i]});
        }
        return bin;
    };

    inp::SurfaceLookupTable first;
    first.label = "first";
    first.incident_polar_grid = {Turn_t<double>{0}, Turn_t<double>{0.25}, 2};
    first.reflection = {DirectionBin{{Turn{0.f}, turn_f(std::acos(0.5)), 1.f}}};

    inp::SurfaceLookupTable wide;
    wide.label = "wide";
    wide.incident_polar_grid
        = {Turn_t<double>{-0.5 / 360}, Turn_t<double>{90.5 / 360}, 92};
    wide.reflection.assign(
        91, DirectionBin{{Turn{0.f}, turn_f(std::acos(0.9)), 1.f}});
    wide.transmission.assign(91, trans_bin({1, 2, 7}));
    wide.transmission[90] = trans_bin({7, 2, 1});

    inp::LookupTableInteraction in_first, in_wide;
    in_first.table = LookupTableId{0};
    in_wide.table = LookupTableId{1};
    LookupTableInteractionModel model(
        SurfaceModelId{0},
        std::map<PhysSurfaceId, inp::LookupTableInteraction>{
            {PhysSurfaceId{0}, in_first}, {PhysSurfaceId{1}, in_wide}},
        std::vector<inp::SurfaceLookupTable>{first, wide});
    auto const& ref = model.host_ref();
    auto const& record = ref.tables[LookupTableId{1}];

    auto polar_at = [&](double degrees, double xi) {
        Real3 const dir = this->incident(degrees);
        Real3 const pol
            = make_unit_vector(make_orthogonal(Real3{0.3, 1, 0.2}, dir));
        auto seq = std::vector<double>{xi};
        SequenceEngine rng = SequenceEngine::from_reals(make_span(seq));
        auto result = LookupTableInteractor{ref,
                                            record,
                                            ReflectivityAction::refract,
                                            dir,
                                            pol,
                                            Real3{0, 0, 1}}(rng);
        EXPECT_EQ(Action::refracted, result.action);
        return polar(result);
    };

    // Weights 1, 2, 7 (shared by bins 0 to 89), including normal incidence
    for (double degrees : {0.0, 10.0, 89.0})
    {
        SCOPED_TRACE(degrees);
        EXPECT_SOFT_NEAR(pi - 0.1, polar_at(degrees, 0.05), tol);
        EXPECT_SOFT_NEAR(pi - 0.2, polar_at(degrees, 0.2), tol);
        EXPECT_SOFT_NEAR(pi - 0.3, polar_at(degrees, 0.9), tol);
    }
    // Weights 7, 2, 1 in the last bin, which includes 90 degrees
    for (double degrees : {89.6, 90.0})
    {
        SCOPED_TRACE(degrees);
        EXPECT_SOFT_NEAR(pi - 0.1, polar_at(degrees, 0.05), tol);
        EXPECT_SOFT_NEAR(pi - 0.1, polar_at(degrees, 0.65), tol);
        EXPECT_SOFT_NEAR(pi - 0.2, polar_at(degrees, 0.8), tol);
        EXPECT_SOFT_NEAR(pi - 0.3, polar_at(degrees, 0.95), tol);
    }
}

//---------------------------------------------------------------------------//
// A table with transmission lists takes the bin of the Davis reflectivity, so
// a refracted photon never reaches a list that is empty because the
// reflectivity is one there. At some cosines the bin of the Davis formula
// (int(theta * N / quarter turn)) is one below the bin of the grid search
// (int(theta / delta)): in double, cos(44 delta) is one.
TEST_F(LookupTableInteractorTest, davis_bin_at_edge)
{
    UniformGridData const grid_data
        = UniformGridData::from_bounds({0, pi / 2}, num_edges);
    UniformGrid const grid{grid_data};
    real_type const quarter = static_cast<real_type>(pi / 2);

    // Find a cosine, near the cosine of an edge, for which the bins differ
    size_type edge = 0;
    real_type cos_theta = 0;
    for (size_type e = 1; e < num_bins && !edge; ++e)
    {
        real_type const c0 = std::cos(static_cast<real_type>(grid[e]));
        for (int sign : {1, -1})
        {
            real_type cc = c0;
            for (int i = 0; i < 40 && !edge; ++i)
            {
                real_type const angle = std::acos(cc);
                auto const davis = static_cast<size_type>(
                    angle * static_cast<real_type>(num_bins) / quarter);
                if (davis + 1 == e && grid.find(angle) == e)
                {
                    edge = e;
                    cos_theta = cc;
                }
                cc = std::nextafter(cc, real_type(2 * sign));
            }
        }
    }
    ASSERT_GT(edge, 0u) << "no cosine where the bins differ";

    // Reflectivity below one up to the bin below the edge and one from the
    // edge: transmission lists exist below the edge only, with polar angle
    // 1.6 + 0.01 i radians
    std::vector<List> refls(num_bins, List{{0.f, 0.1f}});
    std::vector<List> trans(num_bins);
    for (size_type i = 0; i < edge; ++i)
    {
        trans[i] = List{{0.f, flt(1.6 + i * 0.01)}};
    }
    this->build(refls, trans);

    Real3 const dir{std::sqrt(1 - cos_theta * cos_theta), 0, -cos_theta};
    auto const result = this->sample({0.5}, dir, ReflectivityAction::refract);
    EXPECT_EQ(Action::refracted, result.action);
    // The direction of the bin below the edge
    EXPECT_SOFT_NEAR(
        static_cast<real_type>(1.6 + (edge - 1) * 0.01), polar(result), tol);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
