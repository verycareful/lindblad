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
#include "lindblad/detail/svd_truncate.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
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

// The exponent that brings the largest entry of `a` into [1/2, 1), or 0 for a
// matrix of zeros.
template <typename Scalar>
int scale_of(const std::vector<Scalar>& a) {
    double largest = 0.0;
    for (const Scalar& x : a) largest = std::max(largest, largest_part(x));
    int exponent = 0;
    std::frexp(largest, &exponent);
    return exponent;
}

// row -= u·s·conj(v), entry by entry. Written on the parts, since the operators of
// Complex128 are inline and may be linked from a file built with fast-math.
void subtract_term(Complex128* row, const Complex128& u, double s, const Complex128* v,
                   int cols) {
    const double re = u.real * s, im = u.imag * s;
    for (int j = 0; j < cols; ++j) {
        row[j].real -= re * v[j].real + im * v[j].imag;
        row[j].imag -= im * v[j].real - re * v[j].imag;
    }
}
void subtract_term(double* row, double u, double s, const double* v, int cols) {
    const double c = u * s;
    for (int j = 0; j < cols; ++j) row[j] -= c * v[j];
}
double size_sq(const Complex128& z) { return z.real * z.real + z.imag * z.imag; }
double size_sq(double x) { return x * x; }

// One factorisation, U and V column-major as the backend writes them.
template <typename Scalar>
struct Factors {
    std::vector<Scalar> U, V;
    std::vector<double> S;
};

// Why the factors cannot be trusted, or empty when they are finite and rebuild `a`
// to within 64·N·eps·‖a‖. Both sides are scaled by the same power of two, so no
// square overflows or vanishes.
template <typename Scalar>
std::string defect(const std::vector<Scalar>& a, int rows, int cols,
                   const Factors<Scalar>& f) {
    constexpr double kSlack = 64.0;
    const int k = std::min(rows, cols);
    for (const double s : f.S)
        if (!finite(s)) return "a singular value is not finite";
    for (const auto* factor : {&f.U, &f.V})
        for (const Scalar& x : *factor)
            if (!finite(x)) return "a singular vector is not finite";

    const int exponent = -scale_of(a);
    double error_sq = 0.0, norm_sq = 0.0;
    std::vector<Scalar> row(cols);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            row[j] = times_power(a[count(i, cols) + j], exponent);
            norm_sq += size_sq(row[j]);
        }
        for (int l = 0; l < k; ++l)
            subtract_term(row.data(), f.U[count(l, rows) + i],
                          std::ldexp(f.S[l], exponent), f.V.data() + count(l, cols), cols);
        for (const Scalar& x : row) error_sq += size_sq(x);
    }
    const double allowed = kSlack * std::max(rows, cols) *
                           std::numeric_limits<double>::epsilon() * std::sqrt(norm_sq);
    const double error = std::sqrt(error_sq);
    if (error <= allowed) return {};
    return "the factors miss the matrix by " + detail::format_residual(error / std::sqrt(norm_sq)) +
           " of its norm, over the allowed " +
           detail::format_residual(allowed / std::sqrt(norm_sq));
}

// What a kernel made of the matrix.
enum class Outcome { Verified, Rejected, Nothing };

// `why` receives the reason for anything but Verified.
template <typename Scalar>
Outcome factorise(const std::vector<Scalar>& a, int rows, int cols, SVDMethod method,
                  Factors<Scalar>& f, std::string& why) {
    const int k = std::min(rows, cols);
    f.U.assign(count(rows, k), Scalar{});
    f.V.assign(count(cols, k), Scalar{});
    f.S.assign(k, 0.0);
    if (!detail::svd_thin(backend(a), rows, cols, MatrixOrder::RowMajor, method,
                          backend(f.U), f.S.data(), backend(f.V))) {
        why = " produced nothing (the kernel declined the matrix)";
        return Outcome::Nothing;
    }
    const std::string reason = defect(a, rows, cols, f);
    if (reason.empty()) return Outcome::Verified;
    why = " failed verification (" + reason + ")";
    return Outcome::Rejected;
}

// The ladder of the MPS bond split (detail/svd_truncate.hpp) without its Gram rung.
template <typename Result, typename Scalar>
Result svd_of(const std::vector<Scalar>& a, int rows, int cols, SVDMethod method,
              const SvdOptions& options) {
    constexpr const char* ctx = "linalg::svd";
    check_operand(a, rows, cols, ctx);
    detail::note_nondefault_svd_method(detail::SvdLayer::Linalg, method);
    detail::note_nondefault_svd_policy(
        detail::SvdLayer::Linalg,
        {options.svd_rejection, /*accept_gram=*/false, options.svd_report});

    const bool ignore = options.svd_rejection == SvdRejection::Ignore;
    const auto report = [&](const std::string& text) {
        if (options.svd_report == SvdReport::Warn)
            emit_warning(std::string(ctx) + ": " + text);
    };
    const char* const kUnverified = "; returned as it is, unverified, under SvdRejection::Ignore";

    Factors<Scalar> f;
    std::string why;
    SVDMethod used = method;
    Outcome got = factorise(a, rows, cols, method, f, why);
    if (got != Outcome::Verified) {
        std::string trail = std::string("the ") + to_string(method) + " factorisation of a " +
                            std::to_string(rows) + "x" + std::to_string(cols) + " matrix" + why;
        if (options.svd_rejection == SvdRejection::Throw)
            detail::raise<RuntimeFailure>(ctx, trail + " and svd_rejection is SvdRejection::Throw");
        if (got == Outcome::Rejected && ignore) {
            report(trail + kUnverified);
        } else {
            if (method != SVDMethod::Jacobi) {
                report(trail + "; retrying with SVDMethod::Jacobi");
                used = SVDMethod::Jacobi;
                got = factorise(a, rows, cols, used, f, why);
                trail += "; the Jacobi rescue" + why;
            }
            if (got == Outcome::Rejected && ignore)
                report(trail + kUnverified);
            else if (got != Outcome::Verified)
                detail::raise<RuntimeFailure>(ctx, trail + "; no kernel is left to try");
        }
    }

    Result out;
    out.k = std::min(rows, cols);
    out.U = to_row_major(f.U, rows, out.k);
    out.S = std::move(f.S);
    out.V = to_row_major(f.V, cols, out.k);
    out.method = used;
    out.verified = got == Outcome::Verified;
    return out;
}

template <typename Result, typename Scalar>
Result qr_of(const std::vector<Scalar>& a, int rows, int cols) {
    constexpr const char* ctx = "linalg::qr";
    check_operand(a, rows, cols, ctx);
    const int k = std::min(rows, cols);

    // The kernel squares the entries, so it works on a copy whose largest entry is
    // in [1/2, 1). A power of two leaves Q as it is and scales R exactly.
    const int exponent = scale_of(a);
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
    for (const double value : out.values)
        if (!finite(value))
            detail::raise<RuntimeFailure>(ctx, "an eigenvalue is not finite");
    out.vectors = to_row_major(W, n, n);
    for (const Scalar& x : out.vectors)
        if (!finite(x))
            detail::raise<RuntimeFailure>(ctx, "an entry of an eigenvector is not finite");
    return out;
}

}  // namespace

Svd svd(const std::vector<Complex128>& a, int rows, int cols, SVDMethod method,
        const SvdOptions& options) {
    return svd_of<Svd>(a, rows, cols, method, options);
}
RealSvd svd(const std::vector<double>& a, int rows, int cols, SVDMethod method,
            const SvdOptions& options) {
    return svd_of<RealSvd>(a, rows, cols, method, options);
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
