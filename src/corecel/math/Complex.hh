//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/math/Complex.hh
//! \sa corecel/math/Complex.test.cc
//---------------------------------------------------------------------------//
#pragma once

#include <cmath>
#include <limits>
#include <type_traits>

#include "corecel/Macros.hh"
#include "corecel/cont/Array.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"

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
    Complex<float> w{z};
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

    template<class U>
    static constexpr bool is_non_narrowing_v
        = std::is_same_v<std::common_type_t<T, U>, T>;
    template<class U>
    static constexpr bool is_implicit_v
        = !std::is_same_v<T, U> && is_non_narrowing_v<U>;
    template<class U>
    static constexpr bool is_explicit_v
        = !std::is_same_v<T, U> && !is_non_narrowing_v<U>;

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
    CELER_CEF Complex(T r, T i) : values_{r, i} {}

    //! Conversion from another complex without narrowing
    template<class U, std::enable_if_t<is_implicit_v<U>, bool> = true>
    CELER_CEF Complex(Complex<U> const& other)
        : Complex{other.real(), other.imag()}
    {
    }
    //!@}

    //! Explicit narrowing conversion from another complex
    template<class U, std::enable_if_t<is_explicit_v<U>, bool> = true>
    CELER_CEF explicit Complex(Complex<U> const& other)
        : Complex{static_cast<T>(other.real()), static_cast<T>(other.imag())}
    {
    }

    //! Assignment from another complex
    template<class U, std::enable_if_t<is_implicit_v<U>, bool> = true>
    CELER_CEF Complex& operator=(Complex<U> const& other)
    {
        this->real(static_cast<T>(other.real()));
        this->imag(static_cast<T>(other.imag()));
        return *this;
    }
    template<class U, std::enable_if_t<is_explicit_v<U>, bool> = true>
    CELER_CEF Complex& operator=(Complex<U> const& other)
    {
        this->real(static_cast<T>(other.real()));
        this->imag(static_cast<T>(other.imag()));
        return *this;
    }

    //!@{
    //! \name Accessors/mutators
    CELER_CEF T real() const { return values_[0]; }
    CELER_CEF T imag() const { return values_[1]; }
    CELER_CEF void real(T value) { values_[0] = value; }
    CELER_CEF void imag(T value) { values_[1] = value; }
    //!@}

    //!@{
    //! \name Compound assignment with other complex
    CELER_CEF Complex& operator+=(Complex const& b)
    {
        this->values_ += b.values_;
        return *this;
    }
    CELER_CEF Complex& operator-=(Complex const& b)
    {
        this->values_ -= b.values_;
        return *this;
    }
    CELER_CEF Complex& operator*=(Complex const& b)
    {
        *this = {this->real() * b.real() - this->imag() * b.imag(),
                 this->imag() * b.real() + this->real() * b.imag()};
        return *this;
    }
    CELER_FUNCTION Complex& operator/=(Complex const& b)
    {
        // z = a * b' / (b * b')
        T const n = norm(b);
        values_ = {(this->real() * b.real() + this->imag() * b.imag()) / n,
                   (this->imag() * b.real() - this->real() * b.imag()) / n};
        return *this;
    }
    //!@}

    //!@{
    //! \name Compound assignment with real
    CELER_CEF Complex& operator+=(T b)
    {
        this->real(this->real() + b);
        return *this;
    }

    CELER_CEF Complex& operator-=(T b)
    {
        this->real(this->real() - b);
        return *this;
    }
    CELER_CEF Complex& operator*=(T b)
    {
        this->values_ *= b;
        return *this;
    }

    CELER_CEF Complex& operator/=(T b)
    {
        this->values_ /= b;
        return *this;
    }
    //!@}

    //!@{
    //! \name Mathematical functions
    //! Field norm or "square norm", *not* Euclidean norm
    CELER_FUNCTION friend T norm(Complex const& c)
    {
        return dot_product(c.values_, c.values_);
    }

    CELER_FUNCTION friend T abs(Complex const& c)
    {
        return std::sqrt(norm(c));
    }

    CELER_FUNCTION friend Complex conj(Complex const& c)
    {
        return {c.real(), -c.imag()};
    }

    CELER_FUNCTION friend Complex sqrt(Complex const& c)
    {
        T absv = abs(c);
        return {std::sqrt(T{0.5} * (absv + c.real())),
                copysign(std::sqrt(T{0.5} * (absv - c.real())), c.imag())};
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
        return Complex{a} -= b;
    }
    CELER_CEF friend Complex operator*(Complex const& a, Complex const& b)
    {
        return Complex{a} *= b;
    }
    CELER_FUNCTION friend Complex operator/(Complex const& a, Complex const& b)
    {
        return Complex{a} /= b;
    }
    //!@}

    //!@{
    //! \name Friend operators with real values
    CELER_CEF friend Complex operator+(Complex const& a, T b)
    {
        return Complex{a} += b;
    }
    CELER_CEF friend Complex operator+(T a, Complex const& b)
    {
        return Complex{b} += a;
    }
    CELER_CEF friend Complex operator-(Complex const& a, T b)
    {
        return Complex{a} -= b;
    }
    CELER_CEF friend Complex operator-(T a, Complex const& b)
    {
        return Complex{a} -= b;
    }
    CELER_CEF friend Complex operator*(Complex const& a, T b)
    {
        return Complex{a} *= b;
    }
    CELER_CEF friend Complex operator*(T a, Complex const& b)
    {
        return Complex{b} *= a;
    }
    CELER_CEF friend Complex operator/(Complex const& a, T b)
    {
        return Complex{a} /= b;
    }
    //!@}

  private:
    Array<T, 2> values_{};
};

}  // namespace celeritas
