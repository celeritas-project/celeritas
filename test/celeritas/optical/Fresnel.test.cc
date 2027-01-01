//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/Fresnel.test.cc
//---------------------------------------------------------------------------//
#include <cmath>
#include <limits>

#include "corecel/Types.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/SoftEqual.hh"
#include "celeritas/optical/surface/model/DielectricInteractor.hh"
#include "celeritas/optical/surface/model/FresnelCalculator.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace optical
{
namespace test
{
using namespace ::celeritas::test;
//---------------------------------------------------------------------------//
// HELPER CLASSES
//---------------------------------------------------------------------------//
/*!
 * In the \c CoordinateAxes definition, the transverse-electric mode is the
 * polarization component along \f(\hat{p}\f), and the transverse-magnetic mode
 * is the remaining component.
 */
struct LinearPolarization
{
    real_type t_e;
    real_type t_m;
};

static LinearPolarization const TE{1, 0};
static LinearPolarization const TM{0, 1};

//---------------------------------------------------------------------------//
/*!
 * Coordinate frame for a surface normal with an incident photon.
 *
 * The \f(\hat{n}\f) axis is the surface normal. If the incident photon
 * direction is antiparallel to the normal, then \f(\hat{p}\f) is the photon
 * polarization. Otherwise, \f(\hat{s}\f) is the orthogonal component of the
 * direction from the normal. In both cases, the remaining vector is defined
 * through the remaining cross product.
 */
struct CoordinateAxes
{
    real_type rel_r_index;

    Real3 n_hat;  //!< surface normal
    Real3 s_hat;  //!< direction in plane (along photon direction)
    Real3 p_hat;  //!< out-of-plane direction

    explicit operator bool() const
    {
        return rel_r_index > 0 && soft_zero(dot_product(n_hat, s_hat))
               && soft_zero(dot_product(n_hat, p_hat))
               && soft_zero(dot_product(s_hat, p_hat));
    }

    Real3 make_direction(real_type inc_angle) const
    {
        return std::sin(inc_angle) * s_hat - std::cos(inc_angle) * n_hat;
    }

    Real3 make_polarization(real_type inc_angle,
                            LinearPolarization const& pol) const
    {
        return make_unit_vector(pol.t_e * p_hat
                                + pol.t_m
                                      * (std::cos(inc_angle) * s_hat
                                         + std::sin(inc_angle) * n_hat));
    }

    real_type calc_reflectivity(real_type angle,
                                LinearPolarization const& pol) const
    {
        return FresnelCalculator{this->make_direction(angle),
                                 this->make_polarization(angle, pol),
                                 n_hat,
                                 rel_r_index}
            .calc_reflectivity();
    }

    SurfaceInteraction calc_refraction(real_type angle,
                                       LinearPolarization const& pol) const
    {
        return FresnelCalculator{this->make_direction(angle),
                                 this->make_polarization(angle, pol),
                                 n_hat,
                                 rel_r_index}
            .refracted_interaction();
    }
};

struct ScatteringResult
{
    std::vector<real_type> cos_theta;
    std::vector<real_type> s_component;
    std::vector<real_type> p_component;
};

ScatteringResult scan_refraction(CoordinateAxes const& axes,
                                 LinearPolarization const& pol,
                                 std::vector<real_type> const& angles)
{
    ScatteringResult result;

    for (auto angle : angles)
    {
        auto refract = axes.calc_refraction(angle, pol);

        EXPECT_EQ(SurfaceInteraction::Action::refracted, refract.action);
        EXPECT_SOFT_EQ(0, dot_product(refract.direction, axes.p_hat));

        real_type cos_theta
            = clamp(-dot_product(refract.direction, axes.n_hat), 0_r, 1_r);
        real_type theta = std::acos(cos_theta);

        result.cos_theta.push_back(cos_theta);
        result.s_component.push_back(dot_product(
            refract.polarization, axes.make_polarization(theta, TE)));
        result.p_component.push_back(dot_product(
            refract.polarization, axes.make_polarization(theta, TM)));
    }

    return result;
}

//---------------------------------------------------------------------------//
// TEST CHASIS
//---------------------------------------------------------------------------//

class FresnelTest : public ::celeritas::test::Test
{
  protected:
    void SetUp() override {}

    void check_special_reflectivity_cases(CoordinateAxes const& axes)
    {
        // Reflectivities equal at normal incidence
        EXPECT_SOFT_EQ(axes.calc_reflectivity(0, TE),
                       axes.calc_reflectivity(0, TM));

        // Brewster angle has zero TM reflection
        real_type brewster_angle = std::atan(axes.rel_r_index);
        EXPECT_SOFT_EQ(0, axes.calc_reflectivity(brewster_angle, TM));
    }
};

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//
// Scan reflectivities for external reflection
TEST_F(FresnelTest, external_reflectivity)
{
    // External reflectivity has relative index > 1
    CoordinateAxes axes{13.0 / 7.0,
                        make_unit_vector(Real3{-2, 1, -1}),
                        make_unit_vector(Real3{-8, -5, 11}),
                        make_unit_vector(Real3{1, 5, 3})};

    CELER_ASSERT(axes);

    this->check_special_reflectivity_cases(axes);

    // Scan reflectivities

    std::vector<real_type> angles{
        0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
        1.2,
        1.4,
    };

    std::vector<real_type> te_reflectivity;
    std::vector<real_type> tm_reflectivity;
    std::vector<real_type> linear_reflectivity;

    for (real_type angle : angles)
    {
        te_reflectivity.push_back(axes.calc_reflectivity(angle, TE));
        tm_reflectivity.push_back(axes.calc_reflectivity(angle, TM));
        linear_reflectivity.push_back(axes.calc_reflectivity(angle, {3, -2}));
    }

    static real_type const expected_te_reflectivity[] = {
        0.09,
        0.093959811114961,
        0.1068867418024,
        0.13234720927357,
        0.17787352246194,
        0.2579546756256,
        0.39926995878306,
        0.6481760438648,
    };
    static real_type const expected_tm_reflectivity[] = {
        0.09,
        0.086108869837097,
        0.07429855400311,
        0.054477043367531,
        0.028097426313942,
        0.0034910285529347,
        0.015585640163587,
        0.20911860856539,
    };
    static real_type const expected_linear_reflectivity[] = {
        0.09,
        0.091544136875618,
        0.096859607094928,
        0.10838715822556,
        0.13178856980102,
        0.17965816883401,
        0.28121324536169,
        0.51308144838806,
    };

    EXPECT_VEC_SOFT_EQ(expected_te_reflectivity, te_reflectivity);
    EXPECT_VEC_SOFT_EQ(expected_tm_reflectivity, tm_reflectivity);
    EXPECT_VEC_SOFT_EQ(expected_linear_reflectivity, linear_reflectivity);
}

//---------------------------------------------------------------------------//
// Scan reflectivities for internal reflection
TEST_F(FresnelTest, internal_reflectivity)
{
    // Internal reflection has relative index < 1
    CoordinateAxes axes{2.0 / 3.0,
                        make_unit_vector(Real3{-2, 1, -1}),
                        make_unit_vector(Real3{-8, -5, 11}),
                        make_unit_vector(Real3{1, 5, 3})};

    this->check_special_reflectivity_cases(axes);

    // Angles just past the critical angle imply total internal reflection
    auto critical_angle
        = std::asin(axes.rel_r_index)
          + std::sqrt(std::numeric_limits<real_type>::epsilon());
    EXPECT_SOFT_EQ(1, axes.calc_reflectivity(critical_angle, TE));
    EXPECT_SOFT_EQ(1, axes.calc_reflectivity(critical_angle, TM));

    // Scan reflectivities

    std::vector<real_type> angles{
        0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
        1.2,
        1.4,
    };

    std::vector<real_type> te_reflectivity;
    std::vector<real_type> tm_reflectivity;
    std::vector<real_type> linear_reflectivity;

    for (real_type angle : angles)
    {
        te_reflectivity.push_back(axes.calc_reflectivity(angle, TE));
        tm_reflectivity.push_back(axes.calc_reflectivity(angle, TM));
        linear_reflectivity.push_back(axes.calc_reflectivity(angle, {1, 4}));
    }

    std::vector<real_type> expected_te_reflectivity{
        0.04,
        0.045207804703,
        0.0675250297305,
        0.15931858889,
        1,
        1,
        1,
        1,
    };
    std::vector<real_type> expected_tm_reflectivity{
        0.04,
        0.0350857872156,
        0.0192136283867742,
        0.000294721694597205,
        1,
        1,
        1,
        1,
    };
    std::vector<real_type> expected_linear_reflectivity{
        0.04,
        0.035681200009,
        0.0220554755246424,
        0.00964906682373,
        1,
        1,
        1,
        1,
    };

    EXPECT_VEC_SOFT_EQ(expected_te_reflectivity, te_reflectivity);
    EXPECT_VEC_SOFT_EQ(expected_tm_reflectivity, tm_reflectivity);
    EXPECT_VEC_SOFT_EQ(expected_linear_reflectivity, linear_reflectivity);
}

//---------------------------------------------------------------------------//
// Test dielectric-dielectric refracted wave calculation
TEST_F(FresnelTest, external_refracted)
{
    CoordinateAxes axes{13.0 / 7.0,
                        make_unit_vector(Real3{-2, 1, -1}),
                        make_unit_vector(Real3{-8, -5, 11}),
                        make_unit_vector(Real3{1, 5, 3})};

    CELER_ASSERT(axes);

    std::vector<real_type> angles{
        0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
        1.2,
        1.4,
    };

    static real_type const expected_cos_theta[] = {
        1,
        0.99426162533,
        0.977768605566,
        0.952659823628,
        0.922386317633,
        0.891459817679,
        0.864944688074,
        0.847605582097,
    };

    static real_type const expected_all_parl[] = {0, 0, 0, 0, 0, 0, 0, 0};
    static real_type const expected_all_perp[] = {1, 1, 1, 1, 1, 1, 1, 1};

    // Incident TE
    {
        auto result = scan_refraction(axes, TE, angles);

        EXPECT_VEC_SOFT_EQ(expected_cos_theta, result.cos_theta);
        EXPECT_VEC_SOFT_EQ(expected_all_perp, result.s_component);
        EXPECT_VEC_SOFT_EQ(expected_all_parl, result.p_component);
    }
    // Incident TM
    {
        auto result = scan_refraction(axes, TM, angles);

        EXPECT_VEC_SOFT_EQ(expected_cos_theta, result.cos_theta);
        EXPECT_VEC_SOFT_EQ(expected_all_parl, result.s_component);
        EXPECT_VEC_SOFT_EQ(expected_all_perp, result.p_component);
    }
    // Incident Linear
    {
        auto result = scan_refraction(axes, {-7, -24}, angles);

        static double const expected_s_component[] = {
            -0.28,
            -0.27888864422717,
            -0.27540763657069,
            -0.26909249877705,
            -0.25909290202042,
            -0.24407539431421,
            -0.22215066620199,
            -0.19095364609923,
        };

        static double const expected_p_component[] = {
            -0.96,
            -0.96032344765768,
            -0.96132753716855,
            -0.963114337502,
            -0.96585240493703,
            -0.96975625901067,
            -0.97501234941205,
            -0.98159905513474,
        };

        EXPECT_VEC_SOFT_EQ(expected_cos_theta, result.cos_theta);
        EXPECT_VEC_SOFT_EQ(expected_s_component, result.s_component);
        EXPECT_VEC_SOFT_EQ(expected_p_component, result.p_component);
    }
}

//---------------------------------------------------------------------------//
// Test dielectric-dielectric refracted wave calculation
TEST_F(FresnelTest, internal_refracted)
{
    CoordinateAxes axes{2.0 / 3.0,
                        make_unit_vector(Real3{-2, 1, -1}),
                        make_unit_vector(Real3{-8, -5, 11}),
                        make_unit_vector(Real3{1, 5, 3})};

    CELER_ASSERT(axes);

    std::vector<real_type> angles{
        0,
        0.2,
        0.4,
        0.6,
    };

    static real_type const expected_cos_theta[] = {
        1,
        0.954564622356,
        0.811661904992,
        0.53165070656,
    };

    static real_type const expected_all_parl[] = {0, 0, 0, 0};
    static real_type const expected_all_perp[] = {1, 1, 1, 1};

    // Incident TE
    {
        auto result = scan_refraction(axes, TE, angles);

        EXPECT_VEC_SOFT_EQ(expected_cos_theta, result.cos_theta);
        EXPECT_VEC_SOFT_EQ(expected_all_perp, result.s_component);
        EXPECT_VEC_SOFT_EQ(expected_all_parl, result.p_component);
    }
    // Incident TM
    {
        auto result = scan_refraction(axes, TM, angles);

        EXPECT_VEC_SOFT_EQ(expected_cos_theta, result.cos_theta);
        EXPECT_VEC_SOFT_EQ(expected_all_parl, result.s_component);
        EXPECT_VEC_SOFT_EQ(expected_all_perp, result.p_component);
    }
    // Incident Linear
    {
        auto result = scan_refraction(axes, {4, 3}, angles);

        static double const expected_s_component[] = {
            0.8,
            0.79847777172855,
            0.79264214760758,
            0.77407754200857,
        };
        static double const expected_p_component[] = {
            0.6,
            0.60202429191471,
            0.60968715406842,
            0.633090798352,
        };

        EXPECT_VEC_SOFT_EQ(expected_cos_theta, result.cos_theta);
        EXPECT_VEC_SOFT_EQ(expected_s_component, result.s_component);
        EXPECT_VEC_SOFT_EQ(expected_p_component, result.p_component);
    }
}

//---------------------------------------------------------------------------//
// Reflected polarization: amplitudes written out independently here
// (r_s, r_p from the Fresnel equations, signed incident components)
//---------------------------------------------------------------------------//
struct ExpectedReflection
{
    Real3 direction;
    Real3 polarization;
};

ExpectedReflection expected_reflection(
    CoordinateAxes const& axes, real_type angle, LinearPolarization const& pol)
{
    real_type const n = axes.rel_r_index;
    real_type const ci = std::cos(angle);
    real_type const ct = std::sqrt(1 - ipow<2>(std::sin(angle) / n));
    real_type const rs = (ci - n * ct) / (ci + n * ct);
    real_type const rp = (n * ci - ct) / (n * ci + ct);

    // Upward TM axis for the reflected direction (r_p > 0 keeps H direction)
    Real3 tm = std::cos(angle) * axes.s_hat - std::sin(angle) * axes.n_hat;
    return {std::sin(angle) * axes.s_hat + std::cos(angle) * axes.n_hat,
            make_unit_vector(rs * pol.t_e * axes.p_hat - rp * pol.t_m * tm)};
}

CoordinateAxes make_axes(real_type rel_r_index)
{
    return {rel_r_index,
            make_unit_vector(Real3{-2, 1, -1}),
            make_unit_vector(Real3{-8, -5, 11}),
            make_unit_vector(Real3{1, 5, 3})};
}

Real3 calc_reflected(CoordinateAxes const& axes,
                     real_type angle,
                     LinearPolarization const& pol,
                     Real3 const& new_dir)
{
    return FresnelCalculator{axes.make_direction(angle),
                             axes.make_polarization(angle, pol),
                             axes.n_hat,
                             axes.rel_r_index}
        .reflected_polarization(new_dir);
}

TEST_F(FresnelTest, reflected_polarization)
{
    for (real_type n : {1.5, 1.0 / 1.58, 1.889, 0.9})
    {
        auto axes = make_axes(n);
        for (real_type angle : {0.05, 0.2, 0.4, 0.6})
        {
            for (auto pol : {LinearPolarization{1, 1},
                             LinearPolarization{1, -1},
                             LinearPolarization{0.3, 1},
                             LinearPolarization{1, 0},
                             LinearPolarization{0, 1}})
            {
                auto expected = expected_reflection(axes, angle, pol);
                auto actual
                    = calc_reflected(axes, angle, pol, expected.direction);
                auto negated = calc_reflected(
                    axes, angle, {-pol.t_e, -pol.t_m}, expected.direction);
                // Same axis (overall sign is not physical)
                EXPECT_SOFT_EQ(
                    1, std::fabs(dot_product(expected.polarization, actual)));
                EXPECT_SOFT_EQ(1, std::fabs(dot_product(negated, actual)));
                EXPECT_SOFT_EQ(0, dot_product(actual, expected.direction));
                EXPECT_SOFT_EQ(1, norm(actual));
            }
        }
    }
}

TEST_F(FresnelTest, reflected_polarization_brewster)
{
    auto axes = make_axes(1.5);
    real_type angle = std::atan(1.5);
    auto dir = expected_reflection(axes, angle, {1, 1}).direction;
    auto actual = calc_reflected(axes, angle, {1, 1}, dir);
    EXPECT_SOFT_EQ(1, std::fabs(dot_product(actual, axes.p_hat)));
}

TEST_F(FresnelTest, reflected_polarization_near_normal)
{
    // At normal incidence the polarization axis must not change, and the
    // limit must be continuous although the plane of incidence is undefined
    for (real_type n : {1.5, 1.0 / 1.58})
    {
        auto axes = make_axes(n);
        for (real_type angle : {0.0, 1e-12, 1e-9, 1e-8, 1e-6, 1e-4})
        {
            auto dir = expected_reflection(axes, angle, {1, 1}).direction;
            auto actual = calc_reflected(axes, angle, {1, 1}, dir);
            auto inc = axes.make_polarization(angle, {1, 1});
            EXPECT_SOFT_EQ(1, norm(actual));
            EXPECT_SOFT_NEAR(1, std::fabs(dot_product(actual, inc)), coarse_eps)
                << "angle " << angle;
            EXPECT_SOFT_EQ(0, dot_product(actual, dir));
        }
    }
}

TEST_F(FresnelTest, reflected_polarization_tilted_facet)
{
    // Specular spike on a rough surface: amplitudes from the facet normal,
    // reflection about another (global) normal. Only transversality and
    // normalization are defined.
    auto axes = make_axes(1.5);
    for (real_type tilt : {-0.3, -0.05, 0.05, 0.3})
    {
        Real3 normal = make_unit_vector(axes.n_hat + tilt * axes.p_hat
                                        + real_type(0.5) * tilt * axes.s_hat);
        for (real_type angle : {0.0, 0.3, 0.9})
        {
            Real3 inc = axes.make_direction(angle);
            Real3 dir = make_unit_vector(
                inc - 2 * dot_product(inc, normal) * normal);
            auto actual = calc_reflected(axes, angle, {1, 0.5}, dir);
            EXPECT_SOFT_EQ(1, norm(actual));
            EXPECT_SOFT_EQ(0, dot_product(actual, dir));
        }
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
