//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/LookupTableInteractor.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/optical/surface/model/LookupTableInteractor.hh"

#include <cmath>
#include <vector>

#include "corecel/cont/Span.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/data/ParamsDataStore.hh"
#include "corecel/grid/UniformGrid.hh"
#include "corecel/grid/UniformGridData.hh"
#include "corecel/math/Turn.hh"
#include "corecel/random/SequenceEngine.hh"
#include "celeritas/Constants.hh"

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
            std::vector<ItemRange<LookupTableDirection>> ranges;
            for (auto const& b : bins)
            {
                std::vector<LookupTableDirection> dirs;
                for (auto const& a : b)
                {
                    dirs.push_back(
                        {native_value_to<Turn_t<float>>(flt(a.azimuth)).value(),
                         native_value_to<Turn_t<float>>(flt(a.polar)).value()});
                }
                ranges.push_back(
                    build_directions.insert_back(dirs.begin(), dirs.end()));
            }
            return build_lists.insert_back(ranges.begin(), ranges.end());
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
