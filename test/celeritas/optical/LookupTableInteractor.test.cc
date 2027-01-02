//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/LookupTableInteractor.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/optical/surface/model/LookupTableInteractor.hh"

#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "corecel/cont/Span.hh"
#include "corecel/data/CollectionBuilder.hh"
#include "corecel/data/ParamsDataStore.hh"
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
//---------------------------------------------------------------------------//

class LookupTableInteractorTest : public ::celeritas::test::Test
{
  protected:
    //! Angle stored in a table direction
    using FloatTurn = Turn_t<float>;
    using Bin = std::vector<LookupTableDirection>;

    //! Which side of the reflectivity draw a sample takes
    enum class Side
    {
        reflect,
        transmit,
    };

    //! One degree
    static constexpr Turn_t<double> degree{1.0 / 360};

    //! Number of one-degree bins in the default table
    static constexpr size_type num_bins = 90;

    //! Tolerance for angles that are stored in single precision
    static constexpr real_type tol = 1e-4;

    //! Build a table with the same bins for every degree
    void build(Bin const& reflection, Bin const& transmission = {})
    {
        std::vector<Bin> refls(num_bins, reflection);
        std::vector<Bin> trans;
        if (!transmission.empty())
        {
            trans.assign(num_bins, transmission);
        }
        this->build(num_bins, refls, trans);
    }

    //! Build a table with one-degree bins and distinct directions per bin
    void build(std::vector<Bin> const& reflection,
               std::vector<Bin> const& transmission)
    {
        this->build(num_bins, reflection, transmission);
    }

    //! Build a table with uniform bins from 0 to pi/2
    void build(size_type bins,
               std::vector<Bin> const& reflection,
               std::vector<Bin> const& transmission,
               std::vector<double> reflectivity = {})
    {
        // Reflect half of the photons unless given: see sample
        if (reflectivity.empty())
        {
            reflectivity.assign(bins, 0.5);
        }
        HostVal<LookupTableInteractionData> host;
        auto build_reals = CollectionBuilder{&host.reals};
        auto build_bins = CollectionBuilder{&host.bins};
        auto build_directions = CollectionBuilder{&host.directions};

        auto insert = [&](std::vector<Bin> const& bins) {
            std::vector<LookupTableBin> ranges;
            for (auto const& b : bins)
            {
                ranges.push_back(
                    build_directions.insert_back(b.begin(), b.end()));
            }
            return build_bins.insert_back(ranges.begin(), ranges.end());
        };

        LookupTableRecord record;
        std::vector<real_type> const values(reflectivity.begin(),
                                            reflectivity.end());
        record.reflectivity
            = build_reals.insert_back(values.begin(), values.end());
        record.reflection = insert(reflection);
        record.transmission = insert(transmission);

        CollectionBuilder{&host.tables}.push_back(record);
        CollectionBuilder{&host.table_ids}.push_back(LookupTableId{0});
        data_ = ParamsDataStore<LookupTableInteractionData>{std::move(host)};
    }

    //! Incident direction at the given angle from the normal (+z)
    static Real3 incident(Turn_t<double> theta)
    {
        // Take the sine and cosine of the angle in radians so that a quarter
        // turn still enters the surface (its cosine is not exactly zero)
        double const rad = native_value_from(theta);
        return {static_cast<real_type>(std::sin(rad)),
                0,
                -static_cast<real_type>(std::cos(rad))};
    }

    //! Sample with the given random number for the choice of direction
    SurfaceInteraction sample(
        double pick, Real3 const& dir, Side side = Side::reflect) const
    {
        Real3 const pol = make_unit_vector(
            Real3{real_type{0.3}, 1, real_type{0.2} * dir[0]});
        return this->sample(
            pick, dir, make_unit_vector(make_orthogonal(pol, dir)), side);
    }

    //! Sample with the given incident polarization
    SurfaceInteraction sample(
        double pick, Real3 const& dir, Real3 const& pol, Side side) const
    {
        return this->sample(pick, dir, pol, Real3{0, 0, 1}, side);
    }

    //! Sample with the given incident polarization and surface normal
    SurfaceInteraction sample(double pick,
                              Real3 const& dir,
                              Real3 const& pol,
                              Real3 const& normal,
                              Side side) const
    {
        // The first number is below or above the reflectivity of one half
        std::vector<double> const seq{side == Side::reflect ? 0.25 : 0.75,
                                      pick};
        return this->sample_sequence(seq, dir, pol, normal);
    }

    //! Sample with the given random number sequence
    SurfaceInteraction sample_sequence(std::vector<double> const& seq,
                                       Real3 const& dir,
                                       Real3 const& pol,
                                       Real3 const& normal) const
    {
        auto const& ref = data_.host_ref();
        SequenceEngine rng = SequenceEngine::from_reals(make_span(seq));
        return LookupTableInteractor{
            ref, ref.tables[LookupTableId{0}], dir, pol, normal}(rng);
    }

    //! Number of reflected photons out of many at an incidence angle
    size_type count_reflected(Turn_t<double> theta, size_type num_samples) const
    {
        auto const& ref = data_.host_ref();
        // The interactor keeps references to the track data
        Real3 const dir = this->incident(theta);
        Real3 const pol{0, 1, 0};
        Real3 const normal{0, 0, 1};
        LookupTableInteractor interact{
            ref, ref.tables[LookupTableId{0}], dir, pol, normal};
        std::mt19937 rng;
        size_type result{0};
        for (size_type i = 0; i < num_samples; ++i)
        {
            auto const sampled = interact(rng);
            result += (sampled.action == Action::reflected);
        }
        return result;
    }

    static float flt(double v) { return static_cast<float>(v); }

    //! Polar angle (turns) of the new direction from the +z normal
    static real_type polar(SurfaceInteraction const& result)
    {
        return std::acos(result.direction[2])
               / native_value_from(Turn_t<real_type>{1});
    }

    ParamsDataStore<LookupTableInteractionData> data_;
};

//---------------------------------------------------------------------------//
// Incidence angle selects the table bin
TEST_F(LookupTableInteractorTest, angle_bins)
{
    // Bin i has one reflection direction, at a polar angle of (i + 1) / 400 turns
    std::vector<Bin> refls;
    for (size_type i = 0; i < num_bins; ++i)
    {
        refls.push_back(Bin{{FloatTurn{0}, FloatTurn{flt((i + 1) * 0.0025)}}});
    }
    this->build(refls, {});

    auto check = [&](Turn_t<double> theta, size_type expected_bin) {
        auto result = this->sample(0.5, this->incident(theta));
        EXPECT_EQ(Action::reflected, result.action) << theta;
        EXPECT_SOFT_NEAR(
            real_type((expected_bin + 1) * 0.0025), polar(result), tol)
            << theta;
    };
    check(0.5 * degree, 0);
    check(1.001 * degree, 1);
    check(1.999 * degree, 1);
    check(45.5 * degree, 45);
    check(89.9 * degree, 89);
}

//---------------------------------------------------------------------------//
// Cosine of an incidence angle in radians
real_type cosine(double theta)
{
    return static_cast<real_type>(std::cos(theta));
}

//---------------------------------------------------------------------------//
// Geant4 reads the values of bin floor(theta / degree), capped at the last of
// 90
TEST(IncidentAngularBinTest, degrees)
{
    double const deg = native_value_from(Turn_t<double>{1.0 / 360});
    EXPECT_EQ(0, find_incident_angular_bin(cosine(0), 90));
    EXPECT_EQ(0, find_incident_angular_bin(cosine(0.5 * deg), 90));
    EXPECT_EQ(1, find_incident_angular_bin(cosine(1.5 * deg), 90));
    EXPECT_EQ(44, find_incident_angular_bin(cosine(44.9 * deg), 90));
    EXPECT_EQ(45, find_incident_angular_bin(cosine(45.5 * deg), 90));
    EXPECT_EQ(89, find_incident_angular_bin(cosine(89.5 * deg), 90));

    // Three bins: angles just inside each side of the interior edges
    double const third = pi / 6;
    EXPECT_EQ(0, find_incident_angular_bin(cosine(0.99 * third), 3));
    EXPECT_EQ(1, find_incident_angular_bin(cosine(1.01 * third), 3));
    EXPECT_EQ(1, find_incident_angular_bin(cosine(1.99 * third), 3));
    EXPECT_EQ(2, find_incident_angular_bin(cosine(2.01 * third), 3));
}

//---------------------------------------------------------------------------//
// The cosine is not clamped by the caller: head-on is the first bin and
// grazing the last, whatever the rounding of the cosine
TEST(IncidentAngularBinTest, limits)
{
    constexpr real_type eps = std::numeric_limits<real_type>::epsilon();

    // Head-on: cosine one, or above one by rounding
    EXPECT_EQ(0, find_incident_angular_bin(1, 90));
    EXPECT_EQ(0, find_incident_angular_bin(1 + eps, 90));
    EXPECT_EQ(0, find_incident_angular_bin(2, 90));
    // Grazing: cosine zero, or below zero by rounding
    EXPECT_EQ(89, find_incident_angular_bin(0, 90));
    EXPECT_EQ(89, find_incident_angular_bin(-eps, 90));
    EXPECT_EQ(89, find_incident_angular_bin(-1, 90));
    // Just inside each limit
    EXPECT_EQ(0, find_incident_angular_bin(1 - eps, 90));
    EXPECT_EQ(89, find_incident_angular_bin(eps, 90));
}

//---------------------------------------------------------------------------//
// An angle just below the last edge is in the last bin, never past it, for
// bin counts where the quotient of the angle by the bin width can round up
TEST(IncidentAngularBinTest, below_last_edge)
{
    real_type const last_edge = static_cast<real_type>(pi / 2);
    real_type const below = cosine(std::nextafter(last_edge, real_type{0}));
    EXPECT_EQ(89, find_incident_angular_bin(below, 90));
    EXPECT_EQ(
        89,
        find_incident_angular_bin(
            cosine(native_value_from(Turn_t<double>{89.999999 / 360})), 90));

    // Bin counts that are not 90, including odd and large ones
    for (size_type n : {2, 3, 7, 1000, 100000})
    {
        EXPECT_EQ(n - 1, find_incident_angular_bin(below, n)) << n;
        EXPECT_EQ(n - 1,
                  find_incident_angular_bin(
                      std::nextafter(real_type{0}, real_type{1}), n))
            << n;
    }
}

//---------------------------------------------------------------------------//
// The reflected share of a bin is its reflectivity. The counts are binomial:
// the tolerance is four standard deviations, 4 sqrt(N R (1 - R))
TEST_F(LookupTableInteractorTest, reflected_share)
{
    constexpr size_type n = 10000;
    for (bool transmission : {true, false})
    {
        SCOPED_TRACE(transmission);
        std::vector<Bin> const refls(3, Bin{{FloatTurn{0}, FloatTurn{0.02f}}});
        std::vector<Bin> trans;
        if (transmission)
        {
            trans.assign(3, Bin{{FloatTurn{0}, FloatTurn{0.4f}}});
        }
        this->build(3, refls, trans, {0.2, 0.7, 1.0});

        EXPECT_NEAR(2000,
                    static_cast<double>(this->count_reflected(15 * degree, n)),
                    160);
        EXPECT_NEAR(7000,
                    static_cast<double>(this->count_reflected(45 * degree, n)),
                    184);
        EXPECT_EQ(n, this->count_reflected(75 * degree, n));
    }
}

//---------------------------------------------------------------------------//
// The reflectivity and the directions change together at a bin edge
TEST_F(LookupTableInteractorTest, reflectivity_at_bin_edge)
{
    std::vector<Bin> const refls{Bin{{FloatTurn{0}, FloatTurn{0.02f}}},
                                 Bin{{FloatTurn{0}, FloatTurn{0.03f}}},
                                 Bin{{FloatTurn{0}, FloatTurn{0.05f}}}};
    std::vector<Bin> const trans{Bin{{FloatTurn{0}, FloatTurn{0.33f}}},
                                 Bin{{FloatTurn{0}, FloatTurn{0.35f}}},
                                 Bin{{FloatTurn{0}, FloatTurn{0.37f}}}};
    this->build(3, refls, trans, {1.0, 0.0, 1.0});

    auto check = [&](Turn_t<double> theta, Action action, double expected) {
        auto const result = this->sample(0.5, this->incident(theta));
        EXPECT_EQ(action, result.action) << theta;
        EXPECT_SOFT_NEAR(real_type(expected), polar(result), tol) << theta;
    };
    check(29.95 * degree, Action::reflected, 0.02);
    check(30.05 * degree, Action::refracted, 0.35);
    check(59.95 * degree, Action::refracted, 0.35);
    check(60.05 * degree, Action::reflected, 0.05);
}

//---------------------------------------------------------------------------//
// A photon is reflected if the first random number is below the reflectivity
TEST_F(LookupTableInteractorTest, random_numbers)
{
    std::vector<Bin> const refls(1,
                                 Bin{{FloatTurn{0}, FloatTurn{0.02f}},
                                     {FloatTurn{0}, FloatTurn{0.03f}}});
    std::vector<Bin> const trans(1,
                                 Bin{{FloatTurn{0}, FloatTurn{0.33f}},
                                     {FloatTurn{0}, FloatTurn{0.35f}}});
    this->build(1, refls, trans, {0.4});

    Real3 const dir = this->incident(30 * degree);
    Real3 const pol{0, 1, 0};
    auto sample = [&](double first, double second) {
        return this->sample_sequence({first, second}, dir, pol, Real3{0, 0, 1});
    };
    EXPECT_SOFT_NEAR(real_type(0.02), polar(sample(0.39, 0.1)), tol);
    EXPECT_SOFT_NEAR(real_type(0.03), polar(sample(0.39, 0.9)), tol);
    EXPECT_SOFT_NEAR(real_type(0.33), polar(sample(0.41, 0.1)), tol);
    EXPECT_SOFT_NEAR(real_type(0.35), polar(sample(0.41, 0.9)), tol);
}

//---------------------------------------------------------------------------//
// The draw against the reflectivity selects reflection or transmission
TEST_F(LookupTableInteractorTest, hemisphere)
{
    this->build(Bin{{FloatTurn{0}, FloatTurn{0.08f}}},
                Bin{{FloatTurn{0}, FloatTurn{0.4f}}});
    Real3 const dir = this->incident(30 * degree);
    {
        auto result = this->sample(0.5, dir, Side::reflect);
        EXPECT_EQ(Action::reflected, result.action);
        EXPECT_SOFT_NEAR(0.08, polar(result), tol);
    }
    {
        auto result = this->sample(0.5, dir, Side::transmit);
        EXPECT_EQ(Action::refracted, result.action);
        EXPECT_SOFT_NEAR(0.4, polar(result), tol);
    }
}

//---------------------------------------------------------------------------//
// Azimuth and polar angle map to a direction in the (s, p, n) frame
TEST_F(LookupTableInteractorTest, direction)
{
    FloatTurn const polar_angle{0.125f};
    FloatTurn const forward{0};
    FloatTurn const left{0.25f};
    FloatTurn const right{-0.25f};
    Real3 const dir = this->incident(30 * degree);
    real_type const c = static_cast<real_type>(std::cos(pi / 4));
    real_type const s = static_cast<real_type>(std::sin(pi / 4));

    // Incident (sin30, 0, -cos30): p = n x d = +y, s = p x n = +x
    this->build(Bin{{forward, polar_angle}});
    {
        auto result = this->sample(0.5, dir);
        EXPECT_VEC_NEAR((Real3{s, 0, c}), result.direction, tol);
    }
    this->build(Bin{{left, polar_angle}});
    {
        auto result = this->sample(0.5, dir);
        EXPECT_VEC_NEAR((Real3{0, s, c}), result.direction, tol);
    }
    this->build(Bin{{right, polar_angle}});
    {
        auto result = this->sample(0.5, dir);
        EXPECT_VEC_NEAR((Real3{0, -s, c}), result.direction, tol);
    }

    // Incident along +x-z diagonal in the xz plane flips the frame: d with
    // negative x has p = -y
    this->build(Bin{{left, polar_angle}});
    {
        auto result = this->sample(0.5, Real3{-dir[0], 0, dir[2]});
        EXPECT_VEC_NEAR((Real3{0, -s, c}), result.direction, tol);
    }

    // Exactly normal incidence: p = n x e is -x for polarization +y, and s is
    // +y; polar angle and unit length are preserved
    {
        Real3 const pol{0, 1, 0};
        auto result = this->sample(0.5, Real3{0, 0, -1}, pol, Side::reflect);
        EXPECT_SOFT_NEAR(0.125, polar(result), tol);
        EXPECT_SOFT_EQ(1.0, norm(result.direction));
        EXPECT_VEC_NEAR((Real3{-s, 0, c}), result.direction, tol);
        this->build(Bin{{forward, polar_angle}});
        result = this->sample(0.5, Real3{0, 0, -1}, pol, Side::reflect);
        EXPECT_VEC_NEAR((Real3{0, s, c}), result.direction, tol);
    }
}

//---------------------------------------------------------------------------//
// Normal incidence on a surface whose normal is not along z: the in-plane axes
// are chosen from the normal, and the azimuth is measured from the
// polarization
TEST_F(LookupTableInteractorTest, normal_incidence_oblique_normal)
{
    Real3 const normal = make_unit_vector(Real3{2, 2, 1});
    Real3 const dir = -normal;
    Real3 const pol = make_unit_vector(
        make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));

    for (float polar_turns : {0.0625f, 0.4f})
    {
        SCOPED_TRACE(polar_turns);
        bool const reflected = polar_turns < 0.25f;
        Bin const bin{{FloatTurn{0.11f}, FloatTurn{polar_turns}}};
        this->build(bin, bin);
        auto result = this->sample(
            0.5, dir, pol, normal, reflected ? Side::reflect : Side::transmit);
        EXPECT_EQ(reflected ? Action::reflected : Action::refracted,
                  result.action);
        EXPECT_TRUE(result.is_valid());
        EXPECT_SOFT_NEAR(cos(Turn_t<real_type>{polar_turns}),
                         dot_product(result.direction, normal),
                         tol);
    }
}

//---------------------------------------------------------------------------//
// A transmitted direction that is almost opposite to the incident direction
// (both nearly along the surface) cannot rotate the polarization: it is kept
// and made perpendicular to the new direction. Rotating it would flip its
// component normal to the surface.
TEST_F(LookupTableInteractorTest, transmission_backward_tangent)
{
    // Incident 1e-6 radian above the surface plane (moving in +x), and
    // transmitted 1e-6 radian below it, backward (azimuth of half a turn)
    constexpr double eps = 1e-6;
    FloatTurn const below_plane{
        flt(0.25 + eps / native_value_from(Turn_t<double>{1}))};
    this->build(Bin{{FloatTurn{0}, FloatTurn{0.02f}}},
                Bin{{FloatTurn{0.5f}, below_plane}});
    Real3 const dir
        = make_unit_vector(Real3{1, 0, -static_cast<real_type>(eps)});
    // Out of the plane of incidence (y) and in it (nearly z)
    Real3 const pol = make_unit_vector(
        make_orthogonal(Real3{0, real_type{0.8}, real_type{0.6}}, dir));
    auto result = this->sample(0.5, dir, pol, Side::transmit);
    EXPECT_EQ(Action::refracted, result.action);
    EXPECT_LT(dot_product(dir, result.direction), -0.999);
    EXPECT_TRUE(result.is_valid());
    EXPECT_VEC_NEAR((Real3{0, 0.8, 0.6}), result.polarization, tol);
}

//---------------------------------------------------------------------------//
// A normal and direction that are not aligned with the axes
TEST_F(LookupTableInteractorTest, oblique_normal)
{
    Real3 const normal = make_unit_vector(Real3{1, 2, 2});
    // Perpendicular to the normal
    Real3 const w = make_unit_vector(cross_product(normal, Real3{0, 0, 1}));
    Turn_t<double> const theta = 40 * degree;
    Real3 const dir
        = make_unit_vector(static_cast<real_type>(sin(theta)) * w
                           - static_cast<real_type>(cos(theta)) * normal);
    ASSERT_LT(dot_product(dir, normal), 0);
    Real3 const pol = make_unit_vector(
        make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));

    // Forward in-plane direction, and the other in-plane axis
    Real3 const tangent = make_unit_vector(make_orthogonal(dir, normal));
    Real3 const side = cross_product(normal, tangent);

    // Reflected and transmitted cases
    for (auto [azimuth, polar_angle] : {std::pair<float, float>{0.1f, 0.14f},
                                        std::pair<float, float>{-0.16f, 0.37f}})
    {
        SCOPED_TRACE(polar_angle);
        bool const reflected = polar_angle < 0.25f;
        Bin const bin{{FloatTurn{azimuth}, FloatTurn{polar_angle}}};
        this->build(bin, bin);
        auto result = this->sample(
            0.5, dir, pol, normal, reflected ? Side::reflect : Side::transmit);
        EXPECT_EQ(reflected ? Action::reflected : Action::refracted,
                  result.action);

        // Polar angle relative to the normal, azimuth relative to the plane of
        // incidence
        EXPECT_TRUE(result.is_valid());
        EXPECT_SOFT_NEAR(cos(Turn_t<real_type>{polar_angle}),
                         dot_product(result.direction, normal),
                         tol);
        EXPECT_SOFT_NEAR(
            real_type{azimuth},
            atan2turn<real_type>(dot_product(result.direction, side),
                                 dot_product(result.direction, tangent))
                .value(),
            tol);
    }
}

//---------------------------------------------------------------------------//
// Choose uniformly among the directions of a bin
TEST_F(LookupTableInteractorTest, direction_selection)
{
    this->build(Bin{{FloatTurn{0}, FloatTurn{0.02f}},
                    {FloatTurn{0}, FloatTurn{0.03f}},
                    {FloatTurn{0}, FloatTurn{0.05f}},
                    {FloatTurn{0}, FloatTurn{0.06f}}});
    Real3 const dir = this->incident(10 * degree);
    EXPECT_SOFT_NEAR(0.02, polar(this->sample(0.0, dir)), tol);
    EXPECT_SOFT_NEAR(0.03, polar(this->sample(0.3, dir)), tol);
    EXPECT_SOFT_NEAR(0.05, polar(this->sample(0.6, dir)), tol);
    EXPECT_SOFT_NEAR(0.06, polar(this->sample(0.999, dir)), tol);
}

//---------------------------------------------------------------------------//
// Polarization is a unit vector perpendicular to the new direction
TEST_F(LookupTableInteractorTest, polarization)
{
    this->build(Bin{{FloatTurn{0.11f}, FloatTurn{0.14f}},
                    {FloatTurn{-0.32f}, FloatTurn{0.03f}}},
                Bin{{FloatTurn{0.05f}, FloatTurn{0.4f}},
                    {FloatTurn{0.32f}, FloatTurn{0.3f}}});
    for (auto theta : {0.0 * degree,
                       0.3 * degree,
                       20.0 * degree,
                       60.0 * degree,
                       85.0 * degree})
    {
        Real3 const dir = this->incident(theta);
        for (auto side : {Side::reflect, Side::transmit})
        {
            for (double pick : {0.1, 0.9})
            {
                auto result = this->sample(pick, dir, side);
                EXPECT_EQ(side == Side::reflect ? Action::reflected
                                                : Action::refracted,
                          result.action);
                EXPECT_TRUE(result.is_valid());
            }
        }
    }
}

//---------------------------------------------------------------------------//
// Round-off in the incident polarization is not passed on
TEST_F(LookupTableInteractorTest, polarization_round_off)
{
    // Reflection to 0.05 turns and transmission to 0.4 turns from the normal
    this->build(Bin{{FloatTurn{0.11f}, FloatTurn{0.05f}}},
                Bin{{FloatTurn{0.05f}, FloatTurn{0.4f}}});
    for (auto theta : {20.0 * degree, 60.0 * degree, 89.0 * degree})
    {
        // Incident polarization off by 1e-4 rad from transverse
        Real3 const dir = this->incident(theta);
        Real3 pol = make_unit_vector(
            make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));
        pol = make_unit_vector(pol + real_type{1e-4} * dir);
        ASSERT_NEAR(1e-4, dot_product(dir, pol), 1e-6);

        for (auto side : {Side::reflect, Side::transmit})
        {
            auto result = this->sample(0.5, dir, pol, side);
            EXPECT_TRUE(result.is_valid())
                << theta << ' ' << static_cast<int>(side);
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
    Real3 const dir = this->incident(30 * degree);
    Real3 const pol{real_type{0.6} * sqrt3 / 2, real_type{0.8}, real_type{0.3}};
    ASSERT_NEAR(0.0, dot_product(dir, pol), 1e-6);

    real_type const a = static_cast<real_type>(0.6 * std::sqrt(0.5));

    // Reflection to (1/sqrt2, 0, 1/sqrt2): the mirror flips the component
    // out of the plane
    this->build(Bin{{FloatTurn{0}, FloatTurn{0.125f}}});
    {
        auto result = this->sample(0.5, dir, pol, Side::reflect);
        ASSERT_EQ(Action::reflected, result.action);
        EXPECT_VEC_NEAR((Real3{-a, -0.8, a}), result.polarization, tol);
    }

    // Transmission to (1/sqrt2, 0, -1/sqrt2): rotation by -15 degrees about
    // y keeps the out-of-plane component
    this->build(Bin{{FloatTurn{0}, FloatTurn{0.08f}}},
                Bin{{FloatTurn{0}, FloatTurn{0.375f}}});
    {
        auto result = this->sample(0.5, dir, pol, Side::transmit);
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
    this->build(Bin{{FloatTurn{0}, FloatTurn{0.08f}}},
                Bin{{FloatTurn{0}, FloatTurn{flt(5.0 / 12)}}});
    Real3 const dir = this->incident(30 * degree);
    real_type const sqrt3 = static_cast<real_type>(std::sqrt(3.0));
    Real3 const pol{real_type{0.6} * sqrt3 / 2, real_type{0.8}, real_type{0.3}};

    auto result = this->sample(0.5, dir, pol, Side::transmit);
    ASSERT_EQ(Action::refracted, result.action);
    EXPECT_VEC_NEAR(dir, result.direction, real_type(1e-6));
    EXPECT_VEC_NEAR(pol, result.polarization, real_type(1e-6));
}

//---------------------------------------------------------------------------//
// Direction (almost) unchanged still gives a unit polarization
TEST_F(LookupTableInteractorTest, no_deflection)
{
    // Polar angle of half a turn at normal incidence returns the incident
    // direction (d = -n)
    this->build(Bin{{FloatTurn{0}, FloatTurn{0.08f}}},
                Bin{{FloatTurn{0}, FloatTurn{0.5f}}});
    Real3 const dir{0, 0, -1};
    auto result = this->sample(0.5, dir, Side::transmit);
    EXPECT_VEC_NEAR(dir, result.direction, tol);
    EXPECT_EQ(Action::refracted, result.action);
    EXPECT_TRUE(result.is_valid());
}

//---------------------------------------------------------------------------//
// A table without transmission data absorbs a photon that is not reflected
TEST_F(LookupTableInteractorTest, absorption)
{
    Bin refl{{FloatTurn{0}, FloatTurn{0.08f}}};
    Bin trans{{FloatTurn{0}, FloatTurn{0.4f}}};
    Real3 const dir = this->incident(30 * degree);

    this->build(refl, trans);
    EXPECT_EQ(Action::refracted, this->sample(0.5, dir, Side::transmit).action);

    this->build(refl);
    EXPECT_EQ(Action::absorbed, this->sample(0.5, dir, Side::transmit).action);
    EXPECT_EQ(Action::reflected, this->sample(0.5, dir, Side::reflect).action);
}

//---------------------------------------------------------------------------//
// A direction 1e-4 radians from the normal keeps its angle (the cosine of
// that angle in single precision is exactly one)
TEST_F(LookupTableInteractorTest, near_normal)
{
    // 1e-4 radians
    this->build(
        Bin{{FloatTurn{0},
             FloatTurn{flt(1e-4 / native_value_from(Turn_t<double>{1}))}}});
    auto const result = this->sample(0.5, this->incident(0 * degree));
    EXPECT_EQ(Action::reflected, result.action);
    EXPECT_SOFT_NEAR(real_type{1e-4},
                     std::hypot(result.direction[0], result.direction[1]),
                     tol);
    EXPECT_SOFT_EQ(1.0, norm(result.direction));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
