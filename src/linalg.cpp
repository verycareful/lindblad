// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// linalg.cpp - the public decompositions, over detail::eigen_backend
//
// The checks and the layout are here; every factorisation is the backend's,
// which returns column-major factors.

#include "lindblad/linalg.hpp"

#include "lindblad/detail/eigen_backend.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <string>
#include <utility>

namespace lindblad {
namespace linalg {

namespace {

using detail::MatrixOrder;

// The backend's view of a buffer. Complex128 is two doubles, real part first,
// which is the layout std::complex<double> guarantees.
const std::complex<double>* backend(const std::vector<Complex128>& v) {
    return reinterpret_cast<const std::complex<double>*>(v.data());
}
std::complex<double>* backend(std::vector<Complex128>& v) {
    return reinterpret_cast<std::complex<double>*>(v.data());
}
const double* backend(const std::vector<double>& v) { return v.data(); }
double* backend(std::vector<double>& v) { return v.data(); }

bool finite(const Complex128& z) {
    return is_finite_strict(z.real) && is_finite_strict(z.imag);
}
bool finite(double x) { return is_finite_strict(x); }

double largest_part(const Complex128& z) {
    return std::max(std::abs(z.real), std::abs(z.imag));
}
double largest_part(double x) { return std::abs(x); }

// x·2^exponent, exact unless the result is subnormal or overflows.
Complex128 times_power(const Complex128& z, int exponent) {
    return Complex128(std::ldexp(z.real, exponent), std::ldexp(z.imag, exponent));
}
double times_power(double x, int exponent) { return std::ldexp(x, exponent); }

std::size_t count(int rows, int cols) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
}

template <typename Scalar>
void check_operand(const std::vector<Scalar>& a, int rows, int cols, const char* ctx) {
    if (rows < 1 || cols < 1)
        detail::throw_structure(ctx, "the matrix must be at least 1 x 1, got " +
                                         std::to_string(rows) + " x " +
                                         std::to_string(cols));
    detail::check_size(a.size(), count(rows, cols), ctx, "matrix");
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!finite(a[i]))
            detail::throw_structure(
                ctx, "entry (" + std::to_string(i / cols) + ", " +
                         std::to_string(i % cols) + ") is not finite");
    }
}

template <typename Scalar>
std::vector<Scalar> to_row_major(const std::vector<Scalar>& col_major, int rows, int cols) {
    const std::size_t r = rows, c = cols;
    std::vector<Scalar> out(r * c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j) out[i * c + j] = col_major[j * r + i];
    return out;
}

template <typename Result, typename Scalar>
Result svd_of(const std::vector<Scalar>& a, int rows, int cols, SVDMethod method) {
    constexpr const char* ctx = "linalg::svd";
    check_operand(a, rows, cols, ctx);
    const int k = std::min(rows, cols);
    std::vector<Scalar> U(count(rows, k)), V(count(cols, k));
    Result out;
    out.S.resize(k);
    if (!detail::svd_thin(backend(a), rows, cols, MatrixOrder::RowMajor, method,
                          backend(U), out.S.data(), backend(V)))
        detail::raise<RuntimeFailure>(ctx, std::string("SVDMethod::") + to_string(method) +
                                               " did not factorise the matrix");
    out.U = to_row_major(U, rows, k);
    out.V = to_row_major(V, cols, k);
    out.k = k;
    return out;
}

template <typename Result, typename Scalar>
Result qr_of(const std::vector<Scalar>& a, int rows, int cols) {
    constexpr const char* ctx = "linalg::qr";
    check_operand(a, rows, cols, ctx);
    const int k = std::min(rows, cols);

    // The kernel squares the entries, so it works on a copy whose largest entry is
    // in [1/2, 1). A power of two leaves Q as it is and scales R exactly.
    double largest = 0.0;
    for (const Scalar& x : a) largest = std::max(largest, largest_part(x));
    int exponent = 0;
    std::frexp(largest, &exponent);
    std::vector<Scalar> scaled(a);
    for (Scalar& x : scaled) x = times_power(x, -exponent);

    std::vector<Scalar> Q(count(rows, k)), R(count(k, cols));
    // Householder QR has no iteration to fail, so false means an empty shape.
    if (!detail::qr_thin(backend(std::as_const(scaled)), rows, cols, MatrixOrder::RowMajor, backend(Q),
                         backend(R)))
        detail::raise_internal(ctx, "the QR kernel refused a shape that was checked");
    Result out;
    out.Q = to_row_major(Q, rows, k);
    out.R = to_row_major(R, k, cols);
    for (Scalar& x : out.R) {
        x = times_power(x, exponent);
        // A column's norm can exceed its largest entry, and with it the range.
        if (!finite(x))
            detail::raise<RuntimeFailure>(ctx, "an entry of R is too large for a double");
    }
    out.k = k;
    return out;
}

template <typename Result, typename Scalar>
Result eigh_of(const std::vector<Scalar>& a, int n, const ValidationOptions& validation) {
    constexpr const char* ctx = "linalg::eigh";
    check_operand(a, n, n, ctx);
    if (!detail::measurement_unused(validation))
        detail::enforce_physical(detail::hermiticity_deviation(a.data(), n), validation,
                                 ctx, detail::HERMITICITY);
    std::vector<Scalar> W(count(n, n));
    Result out;
    out.values.resize(n);
    if (!detail::eigh(backend(a), n, MatrixOrder::RowMajor, out.values.data(), backend(W)))
        detail::raise<RuntimeFailure>(ctx, "the eigenvalue iteration did not converge");
    out.vectors = to_row_major(W, n, n);
    return out;
}

}  // namespace

Svd svd(const std::vector<Complex128>& a, int rows, int cols, SVDMethod method) {
    return svd_of<Svd>(a, rows, cols, method);
}
RealSvd svd(const std::vector<double>& a, int rows, int cols, SVDMethod method) {
    return svd_of<RealSvd>(a, rows, cols, method);
}

Qr qr(const std::vector<Complex128>& a, int rows, int cols) {
    return qr_of<Qr>(a, rows, cols);
}
RealQr qr(const std::vector<double>& a, int rows, int cols) {
    return qr_of<RealQr>(a, rows, cols);
}

Eigh eigh(const std::vector<Complex128>& a, int n, ValidationOptions validation) {
    return eigh_of<Eigh>(a, n, validation);
}
RealEigh eigh(const std::vector<double>& a, int n, ValidationOptions validation) {
    return eigh_of<RealEigh>(a, n, validation);
}

}  // namespace linalg
}  // namespace lindblad
