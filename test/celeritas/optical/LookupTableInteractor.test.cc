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
    using Block = std::vector<Angles>;

    //! Number of one-degree bins in the default table
    static constexpr size_type num_bins = 90;

    //! Tolerance for angles that are stored in single precision
    static constexpr real_type tol = 1e-4;

    //! Build a table with the same reflectivity and blocks for every degree
    void build(real_type refl,
               Block const& reflection,
               Block const& transmission = {})
    {
        std::vector<Block> refls(num_bins, reflection);
        std::vector<Block> trans;
        if (!transmission.empty())
        {
            trans.assign(num_bins, transmission);
        }
        this->build(
            num_bins, std::vector<real_type>(num_bins, refl), refls, trans);
    }

    //! Build a table with one-degree bins and distinct blocks per bin
    void build(std::vector<real_type> const& refl,
               std::vector<Block> const& reflection,
               std::vector<Block> const& transmission)
    {
        this->build(num_bins, refl, reflection, transmission);
    }

    //! Build a table with uniform bins from 0 to pi/2
    void build(size_type bins,
               std::vector<real_type> const& refl,
               std::vector<Block> const& reflection,
               std::vector<Block> const& transmission)
    {
        HostVal<LookupTableInteractionData> host;
        auto build_reals = CollectionBuilder{&host.reals};
        auto build_blocks = CollectionBuilder{&host.blocks};
        auto build_directions = CollectionBuilder{&host.directions};

        auto insert = [&](std::vector<Block> const& bins) {
            std::vector<ItemRange<LookupTableDirection>> ranges;
            for (auto const& b : bins)
            {
                std::vector<LookupTableDirection> dirs;
                for (auto const& a : b)
                {
                    dirs.push_back(
                        {flt(a.azimuth / (2 * pi)), flt(std::cos(a.polar))});
                }
                ranges.push_back(
                    build_directions.insert_back(dirs.begin(), dirs.end()));
            }
            return build_blocks.insert_back(ranges.begin(), ranges.end());
        };

        LookupTableRecord record;
        record.incident_polar
            = UniformGridData::from_bounds({0.0, pi / 2}, bins + 1);
        record.reflectivity = build_reals.insert_back(refl.begin(), refl.end());
        record.reflection = insert(reflection);
        record.transmission = insert(transmission);

        CollectionBuilder{&host.tables}.push_back(record);
        CollectionBuilder{&host.surfaces}.push_back(LookupTableSurfaceRecord{
            LookupTableId{0}, NonuniformGridRecord{}});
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
        return incident_rad(degrees * pi / 180);
    }

    //! Sample with the given random number sequence
    SurfaceInteraction sample(std::vector<double> const& seq,
                              Real3 const& dir,
                              real_type efficiency = 0) const
    {
        Real3 const pol = make_unit_vector(
            Real3{real_type{0.3}, 1, real_type{0.2} * dir[0]});
        return this->sample(
            seq, dir, make_unit_vector(make_orthogonal(pol, dir)), efficiency);
    }

    //! Sample with the given incident polarization
    SurfaceInteraction sample(std::vector<double> const& seq,
                              Real3 const& dir,
                              Real3 const& pol,
                              real_type efficiency) const
    {
        return this->sample(seq, dir, pol, Real3{0, 0, 1}, efficiency);
    }

    //! Sample with the given incident polarization and surface normal
    SurfaceInteraction sample(std::vector<double> const& seq,
                              Real3 const& dir,
                              Real3 const& pol,
                              Real3 const& normal,
                              real_type efficiency) const
    {
        auto const& ref = data_.host_ref();
        SequenceEngine rng = SequenceEngine::from_reals(make_span(seq));
        return LookupTableInteractor{
            ref, ref.tables[LookupTableId{0}], efficiency, dir, pol, normal}(
            rng);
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
    std::vector<Block> refls;
    for (size_type i = 0; i < num_bins; ++i)
    {
        refls.push_back(Block{{0.f, flt((i + 1) * 0.01)}});
    }
    this->build(std::vector<real_type>(num_bins, 1), refls, {});

    auto check = [&](double degrees, size_type expected_bin) {
        auto result = this->sample({0.5, 0.5}, this->incident(degrees));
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
// Uniform bins other than one degree: three bins with edges {0, pi/6, pi/3,
// pi/2}
TEST_F(LookupTableInteractorTest, three_bins)
{
    this->build(3,
                {1, 1, 1},
                {Block{{0.f, 0.1f}}, Block{{0.f, 0.2f}}, Block{{0.f, 0.3f}}},
                {});

    auto polar_at = [&](double theta) {
        auto result = this->sample({0.5, 0.5}, this->incident_rad(theta));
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
// Reflectivity of 0 and 1 select the branch
TEST_F(LookupTableInteractorTest, reflectivity)
{
    Block refl{{0.f, 0.5f}};
    Block trans{{0.f, 2.5f}};
    Real3 const dir = this->incident(30);
    {
        this->build(1, refl, trans);
        auto result = this->sample({0.999, 0.5}, dir);
        EXPECT_EQ(Action::reflected, result.action);
        EXPECT_SOFT_NEAR(0.5, polar(result), tol);
    }
    {
        this->build(0, refl, trans);
        auto result = this->sample({0.5, 0.5}, dir);
        EXPECT_EQ(Action::refracted, result.action);
        EXPECT_SOFT_NEAR(2.5, polar(result), tol);
    }
    {
        // Intermediate: xi <= R reflects
        this->build(0.4, refl, trans);
        EXPECT_EQ(Action::reflected, this->sample({0.4, 0.5}, dir).action);
        EXPECT_EQ(Action::refracted, this->sample({0.41, 0.5}, dir).action);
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
    this->build(1, Block{{0.f, flt(el)}});
    {
        auto result = this->sample({0.5, 0.5}, dir);
        EXPECT_VEC_NEAR((Real3{s, 0, c}), result.direction, tol);
    }
    this->build(1, Block{{flt(pi / 2), flt(el)}});
    {
        auto result = this->sample({0.5, 0.5}, dir);
        EXPECT_VEC_NEAR((Real3{0, s, c}), result.direction, tol);
    }
    this->build(1, Block{{flt(-pi / 2), flt(el)}});
    {
        auto result = this->sample({0.5, 0.5}, dir);
        EXPECT_VEC_NEAR((Real3{0, -s, c}), result.direction, tol);
    }

    // Incident along +x-z diagonal in the xz plane flips the frame: d with
    // negative x has s = -y
    this->build(1, Block{{flt(pi / 2), flt(el)}});
    {
        auto result = this->sample({0.5, 0.5}, Real3{-dir[0], 0, dir[2]});
        EXPECT_VEC_NEAR((Real3{0, -s, c}), result.direction, tol);
    }

    // Exactly normal incidence: polar angle and unit length are preserved
    {
        auto result = this->sample({0.5, 0.5}, Real3{0, 0, -1});
        EXPECT_SOFT_NEAR(el, polar(result), tol);
        EXPECT_SOFT_EQ(1.0, norm(result.direction));
        EXPECT_SOFT_NEAR(0, dot_product(result.direction, Real3{1, 0, 0}), tol);
        EXPECT_SOFT_NEAR(s, std::fabs(result.direction[1]), tol);
    }
}

//---------------------------------------------------------------------------//
// A normal and direction that are not aligned with the axes
TEST_F(LookupTableInteractorTest, oblique_normal)
{
    Real3 const normal = make_unit_vector(Real3{1, 2, 2});
    // Perpendicular to the normal
    Real3 const w = make_unit_vector(cross_product(normal, Real3{0, 0, 1}));
    double const theta = 40 * pi / 180;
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
        this->build(el < pi / 2 ? 1 : 0,
                    Block{{flt(azimuth), flt(el)}},
                    Block{{flt(azimuth), flt(el)}});
        auto result = this->sample({0.5, 0.5}, dir, pol, normal, 0);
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
// Choose uniformly among the directions of a block
TEST_F(LookupTableInteractorTest, direction_selection)
{
    this->build(1, Block{{0.f, 0.1f}, {0.f, 0.2f}, {0.f, 0.3f}, {0.f, 0.4f}});
    Real3 const dir = this->incident(10);
    EXPECT_SOFT_NEAR(0.1, polar(this->sample({0.5, 0.0}, dir)), tol);
    EXPECT_SOFT_NEAR(0.2, polar(this->sample({0.5, 0.3}, dir)), tol);
    EXPECT_SOFT_NEAR(0.3, polar(this->sample({0.5, 0.6}, dir)), tol);
    EXPECT_SOFT_NEAR(0.4, polar(this->sample({0.5, 0.999}, dir)), tol);
}

//---------------------------------------------------------------------------//
// Polarization is a unit vector perpendicular to the new direction
TEST_F(LookupTableInteractorTest, polarization)
{
    this->build(0.5,
                Block{{0.7f, 0.9f}, {-2.0f, 0.2f}},
                Block{{0.3f, 2.5f}, {2.0f, 1.9f}});
    for (double degrees : {0.0, 0.3, 20.0, 60.0, 85.0})
    {
        Real3 const dir = this->incident(degrees);
        for (double xi : {0.1, 0.9})
        {
            for (double pick : {0.1, 0.9})
            {
                auto result = this->sample({xi, pick}, dir);
                EXPECT_TRUE(result.action == Action::reflected
                            || result.action == Action::refracted);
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
    this->build(0.5, Block{{0.7f, 0.3f}}, Block{{0.3f, 2.5f}});
    for (double degrees : {20.0, 60.0, 89.0})
    {
        // Incident polarization off by 1e-4 rad from transverse
        Real3 const dir = this->incident(degrees);
        Real3 pol = make_unit_vector(
            make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));
        pol = make_unit_vector(pol + real_type{1e-4} * dir);
        ASSERT_NEAR(1e-4, dot_product(dir, pol), 1e-6);

        for (double xi : {0.1, 0.9})
        {
            auto result = this->sample({xi, 0.5}, dir, pol, 0);
            EXPECT_TRUE(result.is_valid()) << degrees << ' ' << xi;
            EXPECT_SOFT_NEAR(real_type{0},
                             dot_product(result.direction, result.polarization),
                             real_type(1e-6))
                << degrees << ' ' << xi;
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
    this->build(1, Block{{0.f, flt(pi / 4)}});
    {
        auto result = this->sample({0.5, 0.5}, dir, pol, 0);
        ASSERT_EQ(Action::reflected, result.action);
        EXPECT_VEC_NEAR((Real3{-a, -0.8, a}), result.polarization, tol);
    }

    // Transmission to (1/sqrt2, 0, -1/sqrt2): rotation by -15 degrees about
    // y keeps the out-of-plane component
    this->build(0, Block{{0.f, 0.5f}}, Block{{0.f, flt(3 * pi / 4)}});
    {
        auto result = this->sample({0.5, 0.5}, dir, pol, 0);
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
    this->build(0, Block{{0.f, 0.5f}}, Block{{0.f, flt(5 * pi / 6)}});
    Real3 const dir = this->incident(30);
    real_type const sqrt3 = static_cast<real_type>(std::sqrt(3.0));
    Real3 const pol{real_type{0.6} * sqrt3 / 2, real_type{0.8}, real_type{0.3}};

    auto result = this->sample({0.5, 0.5}, dir, pol, 0);
    ASSERT_EQ(Action::refracted, result.action);
    EXPECT_VEC_NEAR(dir, result.direction, real_type(1e-6));
    EXPECT_VEC_NEAR(pol, result.polarization, real_type(1e-6));
}

//---------------------------------------------------------------------------//
// Direction (almost) unchanged still gives a unit polarization
TEST_F(LookupTableInteractorTest, no_deflection)
{
    // Polar angle pi at normal incidence returns the incident direction (d = -n)
    this->build(1, Block{{0.f, flt(pi)}});
    Real3 const dir{0, 0, -1};
    auto result = this->sample({0.5, 0.5}, dir);
    EXPECT_VEC_NEAR(dir, result.direction, tol);
    EXPECT_EQ(Action::refracted, result.action);
    EXPECT_SOFT_NEAR(1.0, norm(result.polarization), tol);
    EXPECT_SOFT_NEAR(
        0.0, dot_product(result.direction, result.polarization), tol);
}

//---------------------------------------------------------------------------//
// Absorption and detection
TEST_F(LookupTableInteractorTest, efficiency)
{
    Block refl{{0.f, 0.5f}};
    Block trans{{0.f, 2.5f}};
    Real3 const dir = this->incident(30);

    // With transmission and no efficiency: transmitted
    this->build(0, refl, trans);
    EXPECT_EQ(Action::refracted, this->sample({0.5, 0.5}, dir, 0).action);

    // Efficiency 1: always detected (transmitted without change)
    EXPECT_EQ(Action::transmitted, this->sample({0.5, 0.999}, dir, 1).action);

    // Efficiency 0.5: Bernoulli draw
    EXPECT_EQ(Action::transmitted, this->sample({0.5, 0.25}, dir, 0.5).action);
    EXPECT_EQ(Action::absorbed, this->sample({0.5, 0.75}, dir, 0.5).action);

    // No transmission and no efficiency: absorbed
    this->build(0, refl);
    EXPECT_EQ(Action::absorbed, this->sample({0.5, 0.5}, dir, 0).action);
    // No transmission and efficiency: detected or absorbed
    EXPECT_EQ(Action::transmitted, this->sample({0.5, 0.25}, dir, 0.5).action);
    EXPECT_EQ(Action::absorbed, this->sample({0.5, 0.75}, dir, 0.5).action);

    // Reflection always takes precedence
    this->build(1, refl);
    EXPECT_EQ(Action::reflected, this->sample({0.5, 0.5}, dir, 1).action);
}

//---------------------------------------------------------------------------//
// The sign of cos(polar angle) selects reflection or refraction
TEST_F(LookupTableInteractorTest, polar_sign)
{
    this->build(1, Block{{0.f, 1.5f}});
    Real3 const dir = this->incident(5);
    EXPECT_EQ(Action::reflected, this->sample({0.5, 0.5}, dir).action);
    this->build(1, Block{{0.f, 1.7f}});
    EXPECT_EQ(Action::refracted, this->sample({0.5, 0.5}, dir).action);
}

//---------------------------------------------------------------------------//
// A bin without reflection directions reverses the direction and keeps the
// polarization
TEST_F(LookupTableInteractorTest, empty_reflection_bin)
{
    this->build(1, {1}, {Block{}}, {Block{Angles{0.f, 2.5f}}});
    Real3 const dir = this->incident(30);
    Real3 const pol = make_unit_vector(
        make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));

    auto result = this->sample({0.5, 0.5}, dir, pol, 0);
    EXPECT_EQ(Action::reflected, result.action);
    EXPECT_VEC_NEAR(-dir, result.direction, real_type(1e-6));
    EXPECT_VEC_EQ(pol, result.polarization);
    EXPECT_TRUE(result.is_valid());
}

//---------------------------------------------------------------------------//
// A bin without transmission directions keeps direction and polarization
TEST_F(LookupTableInteractorTest, empty_transmission_bin)
{
    this->build(1, {0}, {Block{Angles{0.f, 0.5f}}}, {Block{}});
    Real3 const dir = this->incident(30);
    Real3 const pol = make_unit_vector(
        make_orthogonal(Real3{real_type{0.3}, 1, real_type{0.2}}, dir));

    auto result = this->sample({0.5, 0.5}, dir, pol, 0);
    EXPECT_EQ(Action::refracted, result.action);
    EXPECT_VEC_EQ(dir, result.direction);
    EXPECT_VEC_EQ(pol, result.polarization);
    EXPECT_TRUE(result.is_valid());
}

//---------------------------------------------------------------------------//
// Weights select the direction by cumulative probability, and a uniform block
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
        table.reflectivity = {1, 1};
        inp::SurfaceLookupTable::DirectionBin bin;
        for (size_type i = 0; i < weights.size(); ++i)
        {
            bin.push_back({Turn{0.f},
                           flt(std::cos(0.1 * static_cast<double>(i + 1))),
                           weights[i]});
        }
        table.reflection = {bin,
                            {{Turn{0.f}, flt(std::cos(0.4)), 1.f},
                             {Turn{0.f}, flt(std::cos(0.5)), 1.f}}};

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
        return LookupTableInteractor{
            ref, ref.tables[LookupTableId{0}], 0, dir, pol, Real3{0, 0, 1}}(
            rng);
    }

    std::unique_ptr<LookupTableInteractionModel> model_;
};

// Cumulative distribution 0.1, 0.3, 1 for weights 1, 2, 7
TEST_F(WeightedLookupTableInteractorTest, cdf_boundaries)
{
    this->build_weighted({1, 2, 7});
    Real3 const dir = this->incident(10);
    // The first number selects reflection (reflectivity is one)
    auto polar_at = [&](double xi) {
        auto seq = std::vector<double>{0.5, xi};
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
        auto seq = std::vector<double>{0.5, xi};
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

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
