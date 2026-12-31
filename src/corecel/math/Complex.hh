//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/math/Complex.hh
//! \sa corecel/math/Complex.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>
#include <type_traits>

#include "corecel/Macros.hh"
#include "corecel/math/Algorithms.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//

/*!
 * Device-compatible complex number used by math solvers.
 * \tparam T floating point value type
 *
 * The minimal \c Complex type here provides a device-compatible \em subset of
 * the \c std::complex interface.
 *
 * It can be default-initialized, initialized from a
 * real value or real and imaginary values, or converted from another
 * \c Complex specialization.
 * As with \c std::complex, real and imaginary components are available through
 * accessor and mutator functions, and the type supports common arithmetic and
 * \c abs, \c conj, and \c sqrt found through argument-dependent lookup.
 *
 * It does \em not have the same strict guarantees for edge cases (overflows,
 * NaN) as the standard library.
 *
 * \par Example
 * \code
   Complex<double> z{3.0, 4.0};
   Complex<float> w = z;
   z.real(5.0);
   auto magnitude = abs(z);
   auto next = 2.0 * z + conj(w);
   \endcode
 */
template<class T>
class Complex
{
    static_assert(std::is_floating_point_v<T>,
                  "Complex value type must be floating point");

  public:
    //!@{
    //! \name Type aliases
    using value_type = T;
    //!@}

    //// FUNCTIONS ////

    //!@{
    //! \name Implicit constructors
    CELER_CEF Complex() = default;
    CELER_CEF Complex(T r) : Complex(r, 0) {}
    CELER_CEF Complex(T r, T i) : re_{r}, im_{i} {}
    //!@}

    //! Implicit conversion from another complex
    template<class U, std::enable_if_t<!std::is_same_v<T, U>, bool> = true>
    CELER_CEF Complex(Complex<U> const& other)
        : Complex{static_cast<T>(other.real()), static_cast<T>(other.imag())}
    {
    }

    //! Implicit assignment from another complex
    template<class U, std::enable_if_t<!std::is_same_v<T, U>, bool> = true>
    CELER_CEF Complex& operator=(Complex<U> const& other)
    {
        this->re_ = static_cast<T>(other.real());
        this->im_ = static_cast<T>(other.imag());
        return *this;
    }

    //!@{
    //! \name Accessors/mutators
    CELER_CEF T real() const { return re_; }
    CELER_CEF T imag() const { return im_; }
    CELER_CEF void real(T value) { re_ = value; }
    CELER_CEF void imag(T value) { im_ = value; }
    //!@}

    //!@{
    //! \name Compound assignment
    CELER_CEF Complex& operator*=(T b)
    {
        this->re_ *= b;
        this->im_ *= b;
        return *this;
    }
    CELER_CEF Complex& operator+=(Complex const& b)
    {
        re_ += b.re_;
        im_ += b.im_;
        return *this;
    }
    //!@}

    //!@{
    //! \name Mathematical functions
    CELER_FUNCTION friend T abs(Complex const& c)
    {
        return hypot<T>(c.re_, c.im_);
    }

    CELER_FUNCTION friend Complex conj(Complex const& c)
    {
        return {c.re_, -c.im_};
    }

    CELER_FUNCTION friend Complex sqrt(Complex const& c)
    {
        T absv = abs(c);
        return {std::sqrt((absv + c.re_) / 2),
                copysign(std::sqrt((absv - c.re_) / 2), c.im_)};
    }
    //!@}

    //!@{
    //! \name Operators with complex values
    CELER_CEF friend Complex operator+(Complex const& a, Complex const& b)
    {
        return Complex{a} += b;
    }

    CELER_CEF friend Complex operator-(Complex const& a, Complex const& b)
    {
        return {a.re_ - b.re_, a.im_ - b.im_};
    }

    CELER_CEF friend Complex operator*(Complex const& a, Complex const& b)
    {
        return {a.re_ * b.re_ - a.im_ * b.im_, a.im_ * b.re_ + a.re_ * b.im_};
    }

    CELER_FUNCTION friend Complex operator/(Complex const& a, Complex const& b)
    {
        return (a * conj(b)) / (ipow<2>(b.re_) + ipow<2>(b.im_));
    }
    //!@}

    //!@{
    //! \name Friend operators with real values
    CELER_CEF friend Complex operator+(Complex const& a, T b)
    {
        return {a.re_ + b, a.im_};
    }

    CELER_CEF friend Complex operator+(T a, Complex const& b)
    {
        return {a + b.re_, b.im_};
    }

    CELER_CEF friend Complex operator-(Complex const& a, T b)
    {
        return {a.re_ - b, a.im_};
    }

    CELER_CEF friend Complex operator-(T a, Complex const& b)
    {
        return {a - b.re_, -b.im_};
    }

    CELER_CEF friend Complex operator*(Complex const& a, T b)
    {
        return {a.re_ * b, a.im_ * b};
    }

    CELER_CEF friend Complex operator*(T a, Complex const& b)
    {
        return {a * b.re_, a * b.im_};
    }

    CELER_CEF friend Complex operator/(Complex const& a, T b)
    {
        return {a.re_ / b, a.im_ / b};
    }
    //!@}

  private:
    T re_{};
    T im_{};
};

}  // namespace celeritas
