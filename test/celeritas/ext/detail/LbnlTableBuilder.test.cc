//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/LbnlTableBuilder.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/detail/LbnlTableBuilder.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/Turn.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace detail
{
namespace test
{
//---------------------------------------------------------------------------//
namespace
{
using Vec3 = Array<double, 3>;
double const deg = native_value_from(Turn_t<double>{1.0 / 360});

//! Rotate a vector about an axis (right-handed), as CLHEP's rotate does
Vec3 rotate(Vec3 const& v, double angle, Vec3 const& axis)
{
    Vec3 const k = make_unit_vector(axis);
    return std::cos(angle) * v + std::sin(angle) * cross_product(k, v)
           + ((1 - std::cos(angle)) * dot_product(k, v)) * k;
}

/*!
 * Geant4's \c DielectricLUT rotation, step by step: \c old is the photon
 * direction, \c normal points against it (into the incident volume).
 */
Vec3 geant4_direction(
    Vec3 const& old, Vec3 const& normal, int theta_index, int phi_index)
{
    double const incident = std::acos(dot_product(old, -normal));
    double const theta = (-90 + 4 * theta_index) * deg;
    double const phi = (-90 + 5 * phi_index) * deg;
    Vec3 const reversed = -old;
    Vec3 const perp_theta = cross_product(reversed, normal);
    Vec3 const turned = rotate(reversed, incident - theta, perp_theta);
    Vec3 const perp_phi = cross_product(perp_theta, turned);
    return rotate(turned, -phi, perp_phi);
}

/*!
 * Celeritas's direction from a stored (azimuth, polar angle), in the frame of
 * \c LookupTableInteractor : s = n x d, t = s x n.
 */
Vec3 celeritas_direction(Vec3 const& old,
                         Vec3 const& normal,
                         inp::SurfaceLookupTable::Direction const& dir)
{
    Vec3 const s = make_unit_vector(cross_product(normal, old));
    Vec3 const t = cross_product(s, normal);
    double const polar = native_value_from(Turn_t<double>{dir.polar.value()});
    double const cos_polar = std::cos(polar);
    double const sin_polar = std::sin(polar);
    double const az = native_value_from(dir.azimuth);
    return (sin_polar * std::cos(az)) * t + (sin_polar * std::sin(az)) * s
           + cos_polar * normal;
}
}  // namespace

//---------------------------------------------------------------------------//
class LbnlTableBuilderTest : public ::celeritas::test::Test
{
  protected:
    using Builder = LbnlTableBuilder;
    using Direction = inp::SurfaceLookupTable::Direction;
    static constexpr size_type num_incident = Builder::num_incident;
    //! Sizes of Geant4's LBNL tables, which its accessors return
    static constexpr size_type num_theta = 45;
    static constexpr size_type num_phi = 37;

    void SetUp() override
    {
        // Every row needs a direction: use a cell that is always sampled
        values.assign(num_incident * num_theta * num_phi, 0.f);
        for (size_type a = 0; a < num_incident; ++a)
        {
            this->set(a, 22, 18, 1.f);
        }
    }

    //! Geant4's layout: incidence fastest, then theta, then phi
    void set(size_type a, size_type t, size_type p, float value)
    {
        values[a + num_incident * t + num_incident * num_theta * p] = value;
    }

    inp::SurfaceLookupTable build() const
    {
        return Builder{}(make_span(values), num_theta, num_phi);
    }

    //! Find the direction of a bin with the given weight
    static Direction find_weight(
        inp::SurfaceLookupTable::DirectionBin const& bin, float weight)
    {
        auto iter = std::find_if(bin.begin(), bin.end(), [&](auto const& d) {
            return d.weight == weight;
        });
        EXPECT_TRUE(iter != bin.end()) << "no weight " << weight;
        return iter != bin.end() ? *iter : Direction{};
    }

    std::vector<float> values;
};

//---------------------------------------------------------------------------//
// One bin per whole degree with edges at half degrees, certain reflection
TEST_F(LbnlTableBuilderTest, grid)
{
    auto const table = this->build();
    ASSERT_TRUE(table);
    EXPECT_EQ(92, table.incident_polar_grid.num);
    EXPECT_SOFT_EQ(-0.5 / 360, table.incident_polar_grid.min.value());
    EXPECT_SOFT_EQ(90.5 / 360, table.incident_polar_grid.max.value());
    EXPECT_EQ(91, table.reflection.size());
    EXPECT_TRUE(table.transmission.empty());
}

//---------------------------------------------------------------------------//
// Each cell is the direction from Geant4's two rotations, with its value as
// weight
TEST_F(LbnlTableBuilderTest, cell_direction)
{
    size_type const a = 37;
    // (theta index, phi index) with distinct weights
    std::vector<std::pair<int, int>> const cells
        = {{23, 18}, {10, 5}, {40, 30}, {1, 1}, {43, 35}, {1, 35}, {43, 1}};
    float weight = 0.5f;
    for (auto [t, p] : cells)
    {
        weight -= 0.01f;
        this->set(a, t, p, weight);
    }
    auto const table = this->build();
    auto const& bin = table.reflection[a];
    // The cells and the filler of the row
    ASSERT_EQ(cells.size() + 1, bin.size());

    // Photon direction in an oblique frame at the row's incidence angle
    Vec3 const normal = make_unit_vector(Vec3{1, 2, 2});
    Vec3 const along = make_unit_vector(cross_product(normal, Vec3{0, 0, 1}));
    Vec3 const old = make_unit_vector(
        (std::sin(a * deg)) * along + (-std::cos(a * deg)) * normal);
    ASSERT_NEAR(a * deg, std::acos(dot_product(old, -normal)), 1e-12);

    weight = 0.5f;
    for (auto [t, p] : cells)
    {
        weight -= 0.01f;
        SCOPED_TRACE(
            "theta " + std::to_string(t) + ", phi " + std::to_string(p));
        Direction const dir = find_weight(bin, weight);
        Vec3 const expected = geant4_direction(old, normal, t, p);
        Vec3 const actual = celeritas_direction(old, normal, dir);
        EXPECT_SOFT_NEAR(expected[0], actual[0], 1e-5);
        EXPECT_SOFT_NEAR(expected[1], actual[1], 1e-5);
        EXPECT_SOFT_NEAR(expected[2], actual[2], 1e-5);
        EXPECT_LT(dir.polar.value(), 0.25f);
        EXPECT_SOFT_NEAR(
            dot_product(expected, normal),
            std::cos(native_value_from(Turn_t<double>{dir.polar.value()})),
            1e-5);
    }
}

//---------------------------------------------------------------------------//
// The cell with theta = -incidence and phi = 0 is the mirror of the incident
// direction
TEST_F(LbnlTableBuilderTest, specular_cell)
{
    // Theta = -38 degrees (index 13) and phi = 0 (index 18) mirrors 38 degrees
    this->set(38, 13, 18, 0.25f);
    auto const table = this->build();
    Vec3 const normal = {0, 0, 1};
    Vec3 const old = {std::sin(38 * deg), 0, -std::cos(38 * deg)};
    // Textbook mirror: flip the normal component
    Vec3 const mirror = {old[0], old[1], -old[2]};
    Direction const dir = find_weight(table.reflection[38], 0.25f);
    Vec3 const actual = celeritas_direction(old, normal, dir);
    EXPECT_SOFT_NEAR(mirror[0], actual[0], 1e-6);
    EXPECT_SOFT_NEAR(mirror[1], actual[1], 1e-6);
    EXPECT_SOFT_NEAR(mirror[2], actual[2], 1e-6);
    // The other bins are not changed
    EXPECT_EQ(1, table.reflection[39].size());
}

//---------------------------------------------------------------------------//
// Geant4 never samples the last theta and phi indices, and the builder omits
// the cells tangent to the surface (theta or phi of -90 degrees), which
// Geant4 mostly keeps and Celeritas does not use
TEST_F(LbnlTableBuilderTest, omitted_cells)
{
    size_type const a = 10;
    this->set(a, num_theta - 1, 18, 0.5f);  // last theta index
    this->set(a, 22, num_phi - 1, 0.5f);  // last phi index
    this->set(a, 0, 18, 0.5f);  // theta = -90 degrees
    this->set(a, 22, 0, 0.5f);  // phi = -90 degrees
    this->set(a, 23, 18, 0.f);  // zero weight
    this->set(a, 1, 1, 0.5f);  // the first cells that are used
    this->set(
        a, num_theta - 2, num_phi - 2, 0.5f);  // the last cells that are used
    auto const table = this->build();
    // The filler of the row and the two cells that are used
    ASSERT_EQ(3, table.reflection[a].size());
    for (auto const& dir : table.reflection[a])
    {
        EXPECT_LT(dir.polar.value(), 0.25f);
        EXPECT_GT(dir.weight, 0);
    }
}

//---------------------------------------------------------------------------//
TEST_F(LbnlTableBuilderTest, errors)
{
    // Row without a direction that is used
    for (size_type t = 0; t < num_theta; ++t)
    {
        this->set(5, t, 18, 0.f);
    }
    this->set(5, 22, 0, 1.f);
    EXPECT_THROW(this->build(), RuntimeError);

    // Invalid value
    this->SetUp();
    this->set(6, 20, 20, 1.5f);
    EXPECT_THROW(this->build(), RuntimeError);
    this->set(6, 20, 20, -0.1f);
    EXPECT_THROW(this->build(), RuntimeError);
    this->set(6, 20, 20, std::numeric_limits<float>::quiet_NaN());
    EXPECT_THROW(this->build(), RuntimeError);

    // Wrong size
    this->SetUp();
    values.pop_back();
    EXPECT_THROW(this->build(), RuntimeError);

    // Index counts that give angles beyond 90 degrees (or too few indices)
    this->SetUp();
    EXPECT_THROW(Builder{}(make_span(values), 46, num_phi), RuntimeError);
    EXPECT_THROW(Builder{}(make_span(values), num_theta, 38), RuntimeError);
    EXPECT_THROW(Builder{}(make_span(values), 2, num_phi), RuntimeError);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
