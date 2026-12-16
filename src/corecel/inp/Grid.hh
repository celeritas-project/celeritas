//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/inp/Grid.hh
//---------------------------------------------------------------------------//
#pragma once

#include <limits>
#include <vector>

#include "corecel/Types.hh"
#include "corecel/cont/EnumArray.hh"
#include "corecel/grid/GridTypes.hh"

namespace celeritas
{
namespace inp
{
//---------------------------------------------------------------------------//
/*!
 * Interpolation options for the physics grids.
 *
 * \c order is only used for \c poly_spline interpolation and \c bc is only
 * used for \c cubic_spline interpolation.
 *
 * \todo Let's just use "Geant4 spline" and linear interpolation, and maybe
 * it shouldn't be inside every single grid?
 */
struct Interpolation
{
    using BC = SplineBoundaryCondition;

    InterpolationType type{InterpolationType::linear};
    //! Polynomial order for spline interpolation
    size_type order{1};
    //! Boundary conditions for calculating cubic spline second derivatives
    BC bc{BC::geant};
};

//---------------------------------------------------------------------------//
/*!
 * Grid specification for a single axis.
 *
 * This specifies the minimum and maximum coordinate values and the number of
 * grid points.
 */
template<class T>
struct AxisGrid
{
    T min{};
    T max{};
    size_type num{};

    //! Check if parameters are valid
    explicit operator bool() const { return max > min && num > 1; }
};

//---------------------------------------------------------------------------//
/*!
 * A grid of increasing, sorted 1D data.
 *
 * This is used to store tabulated physics data such as cross sections or
 * energy loss.
 */
struct Grid
{
    using VecDbl = std::vector<double>;

    VecDbl x;
    VecDbl y;
    Interpolation interpolation{};

    explicit operator bool() const
    {
        return !y.empty() && x.size() == y.size();
    }

    //! Construct a grid with a constant value for all real numbers
    static Grid from_constant(double y)
    {
        Grid result;
        result.x = {0, std::numeric_limits<double>::infinity()};
        result.y = {y, y};
        return result;
    }
};

//---------------------------------------------------------------------------//
/*!
 * A uniform grid of increasing, sorted 1D data.
 *
 * The \c x bounds are the first and last grid points, and the \c y values are
 * evenly spaced between them.
 */
struct UniformGrid
{
    using GridBound = EnumArray<Bound, double>;
    using VecDbl = std::vector<double>;

    GridBound x{};
    VecDbl y;
    Interpolation interpolation{};

    explicit operator bool() const
    {
        return !y.empty() && x[Bound::hi] > x[Bound::lo];
    }
};

//---------------------------------------------------------------------------//
/*!
 * Uniform grids for storing macroscopic cross sections.
 *
 * Both grids are uniform in log energy, with \c x bounds in log(E/MeV). The
 * upper grid values are expected to be pre-scaled by a factor of 1 / E.
 */
struct XsGrid
{
    UniformGrid lower;
    UniformGrid upper;

    explicit operator bool() const
    {
        return (lower || upper)
               && (!lower || !upper
                   || lower.x[Bound::hi] == upper.x[Bound::lo]);
    }
};

//---------------------------------------------------------------------------//
/*!
 * An increasing, sorted 2D grid with node-centered data.
 *
 * Data is interpolated linearly and indexed as '[x][y]'.
 */
struct TwodGrid
{
    using VecDbl = std::vector<double>;

    VecDbl x;
    VecDbl y;
    VecDbl value;

    explicit operator bool() const
    {
        return !value.empty() && value.size() == x.size() * y.size();
    }
};

//---------------------------------------------------------------------------//
// HELPER FUNCTIONS
//---------------------------------------------------------------------------//
/*!
 * Equality operator, mainly for debugging.
 */
inline bool operator==(TwodGrid const& a, TwodGrid const& b)
{
    return a.x == b.x && a.y == b.y && a.value == b.value;
}

//---------------------------------------------------------------------------//
}  // namespace inp
}  // namespace celeritas
