// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.1 - lindblad::linalg on the matrices that are hard for a kernel: rank-deficient
// and graded ones, repeated values, thin shapes, and entries at either end of the range
// of a double.

#include <gtest/gtest.h>

#include "lindblad/detail/autonne_backend.hpp"
#include "lindblad/detail/eigen_backend.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/linalg.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"
#include "v11331_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace lindblad;
using namespace v11331;

namespace {

constexpr std::uint64_t kSeed = 0x5EED1332ULL;
constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
constexpr SVDMethod kMethods[] = {SVDMethod::Jacobi, SVDMethod::BDC, SVDMethod::EigenJacobi,
                                  SVDMethod::EigenBDC};

// What the header states: relative to the norm for a residual, absolute for the
// orthonormality of a factor.
double bound(int rows, int cols) { return 64.0 * std::max(rows, cols) * kEps; }

template <typename Scalar>
constexpr bool kIsReal = std::is_same_v<Scalar, double>;

Cx wide(double x) { return {x, 0}; }
Cx wide(const Complex128& z) { return {z.real, z.imag}; }

template <typename Scalar>
Scalar narrow(Cx z) {
    if constexpr (kIsReal<Scalar>) return static_cast<double>(z.re);
    else return {static_cast<double>(z.re), static_cast<double>(z.im)};
}

double times_power(double x, int e) { return std::ldexp(x, e); }
Complex128 times_power(const Complex128& z, int e) {
    return {std::ldexp(z.real, e), std::ldexp(z.imag, e)};
}

template <typename Scalar>
std::vector<Scalar> scaled(std::vector<Scalar> a, int e) {
    for (Scalar& x : a) x = times_power(x, e);
    return a;
}

std::string shape(int rows, int cols) {
    return std::to_string(rows) + "x" + std::to_string(cols);
}

// =============================================================================
// Matrices. Every one is row-major.
// =============================================================================

double next_symmetric(std::mt19937_64& rng) { return 2.0 * next_unit(rng) - 1.0; }

template <typename Scalar>
Cx next_entry(std::mt19937_64& rng) {
    const double re = next_symmetric(rng);
    return {re, kIsReal<Scalar> ? 0.0 : next_symmetric(rng)};
}

template <typename Scalar>
std::vector<Scalar> random_matrix(int rows, int cols, std::mt19937_64& rng) {
    std::vector<Scalar> a(static_cast<std::size_t>(rows) * cols);
    for (Scalar& x : a) x = narrow<Scalar>(next_entry<Scalar>(rng));
    return a;
}

// n x k with orthonormal columns, by Gram-Schmidt run twice.
template <typename Scalar>
std::vector<Cx> orthonormal(int n, int k, std::mt19937_64& rng) {
    std::vector<Cx> q(static_cast<std::size_t>(n) * k);
    for (Cx& z : q) z = next_entry<Scalar>(rng);
    for (int j = 0; j < k; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                Cx dot;
                for (int i = 0; i < n; ++i) dot = dot + conj(q[i * k + p]) * q[i * k + j];
                for (int i = 0; i < n; ++i) q[i * k + j] = q[i * k + j] - dot * q[i * k + p];
            }
        }
        Real norm = 0;
        for (int i = 0; i < n; ++i)
            norm += q[i * k + j].re * q[i * k + j].re + q[i * k + j].im * q[i * k + j].im;
        for (int i = 0; i < n; ++i)
            q[i * k + j] = Cx{1 / std::sqrt(norm), 0} * q[i * k + j];
    }
    return q;
}

// X·diag(d)·Y† in long double: X is rows x k and Y is cols x k.
std::vector<Cx> product(const std::vector<Cx>& x, const std::vector<double>& d,
                        const std::vector<Cx>& y, int rows, int cols) {
    const int k = static_cast<int>(d.size());
    std::vector<Cx> out(static_cast<std::size_t>(rows) * cols);
    for (int i = 0; i < rows; ++i)
        for (int l = 0; l < k; ++l) {
            const Cx left = Cx{d[l], 0} * x[i * k + l];
            for (int j = 0; j < cols; ++j)
                out[i * cols + j] = out[i * cols + j] + left * conj(y[j * k + l]);
        }
    return out;
}

// A rows x cols matrix with these singular values, to the rounding of its entries.
template <typename Scalar>
std::vector<Scalar> with_singular_values(const std::vector<double>& d, int rows, int cols,
                                         std::mt19937_64& rng) {
    const int k = static_cast<int>(d.size());
    const std::vector<Cx> x = orthonormal<Scalar>(rows, k, rng);
    const std::vector<Cx> y = orthonormal<Scalar>(cols, k, rng);
    std::vector<Scalar> out;
    for (const Cx& z : product(x, d, y, rows, cols)) out.push_back(narrow<Scalar>(z));
    return out;
}

// Exactly Hermitian, with these eigenvalues to the rounding of its entries.
template <typename Scalar>
std::vector<Scalar> with_eigenvalues(const std::vector<double>& d, std::mt19937_64& rng) {
    const int n = static_cast<int>(d.size());
    const std::vector<Cx> x = orthonormal<Scalar>(n, n, rng);
    std::vector<Cx> a = product(x, d, x, n, n);
    for (int i = 0; i < n; ++i) {
        a[i * n + i].im = 0;
        for (int j = 0; j < i; ++j) a[j * n + i] = conj(a[i * n + j]);
    }
    std::vector<Scalar> out;
    for (const Cx& z : a) out.push_back(narrow<Scalar>(z));
    return out;
}

template <typename Scalar>
struct Hard {
    std::string name;
    std::vector<Scalar> a;
    // The singular values, where they are known.
    std::optional<std::vector<double>> values;
    bool full_rank = false;
};

template <typename Scalar>
std::vector<Hard<Scalar>> hard_matrices(int rows, int cols, std::mt19937_64& rng) {
    const int k = std::min(rows, cols);
    const std::size_t entries = static_cast<std::size_t>(rows) * cols;
    std::vector<Hard<Scalar>> out;

    const int rank = std::max(1, k / 3);
    const std::vector<double> weights(rank, 1.0);
    std::vector<Cx> left, right;
    for (int i = 0; i < rows * rank; ++i) left.push_back(next_entry<Scalar>(rng));
    for (int i = 0; i < cols * rank; ++i) right.push_back(next_entry<Scalar>(rng));
    std::vector<Scalar> deficient;
    for (const Cx& z : product(left, weights, right, rows, cols))
        deficient.push_back(narrow<Scalar>(z));
    out.push_back({"rank " + std::to_string(rank), deficient, std::nullopt});

    std::vector<double> graded(k), half(k, 0.0);
    for (int l = 0; l < k; ++l) graded[l] = std::pow(10.0, -12.0 * l / std::max(k - 1, 1));
    std::fill_n(half.begin(), (k + 1) / 2, 1.0);
    const std::vector<double> equal(k, 1.0);
    out.push_back({"graded", with_singular_values<Scalar>(graded, rows, cols, rng), graded, true});
    out.push_back({"all equal", with_singular_values<Scalar>(equal, rows, cols, rng), equal, true});
    out.push_back({"half zero", with_singular_values<Scalar>(half, rows, cols, rng), half});

    std::vector<double> one(k, 0.0);
    one[0] = std::sqrt(static_cast<double>(entries));
    out.push_back({"ones", std::vector<Scalar>(entries, Scalar(1.0)), one});
    out.push_back({"zero", std::vector<Scalar>(entries), std::vector<double>(k, 0.0)});
    return out;
}

// =============================================================================
// Measurements, in long double
// =============================================================================

// The entries times 2^-e, which is exact.
template <typename Scalar>
std::vector<Cx> at_unit_scale(const std::vector<Scalar>& a, int e) {
    std::vector<Cx> out;
    for (const Scalar& x : a) {
        const Cx z = wide(x);
        out.push_back({std::ldexp(z.re, -e), std::ldexp(z.im, -e)});
    }
    return out;
}

double frobenius(const std::vector<Cx>& a) {
    Real sum = 0;
    for (const Cx& z : a) sum += z.re * z.re + z.im * z.im;
    return static_cast<double>(std::sqrt(sum));
}

double distance(const std::vector<Cx>& a, const std::vector<Cx>& b) {
    std::vector<Cx> difference;
    for (std::size_t i = 0; i < a.size(); ++i) difference.push_back(a[i] - b[i]);
    return frobenius(difference);
}

template <typename Scalar>
std::vector<Cx> widened(const std::vector<Scalar>& a) {
    return at_unit_scale(a, 0);
}

// ‖A - X·diag(d)·Y†‖ and ‖A‖, both times 2^-e. The values are scaled down with A,
// so nothing overflows or loses a digit here.
struct Residual {
    double error, norm;
};
template <typename Scalar>
Residual residual(const std::vector<Scalar>& a, int rows, int cols, const std::vector<Scalar>& x,
                  const std::vector<double>& d, const std::vector<Scalar>& y, int e = 0) {
    const std::vector<Cx> want = at_unit_scale(a, e);
    return {distance(want, product(widened(x), scaled(d, -e), widened(y), rows, cols)),
            frobenius(want)};
}

// max |X†X - I| of an n x k X.
template <typename Scalar>
double overlap_error(const std::vector<Scalar>& factor, int n, int k) {
    const std::vector<Cx> x = widened(factor);
    Real worst = 0;
    for (int p = 0; p < k; ++p) {
        for (int q = p; q < k; ++q) {
            Cx sum{p == q ? Real(-1) : Real(0), 0};
            for (int i = 0; i < n; ++i) sum = sum + conj(x[i * k + p]) * x[i * k + q];
            worst = std::max(worst, size(sum));
        }
    }
    return static_cast<double>(worst);
}

template <typename Scalar>
bool all_finite(const std::vector<Scalar>& a) {
    return std::all_of(a.begin(), a.end(), [](const Scalar& x) {
        const Cx z = wide(x);
        return is_finite_strict(static_cast<double>(z.re)) &&
               is_finite_strict(static_cast<double>(z.im));
    });
}

template <typename Result>
bool same_factors(const Result& a, const Result& b) {
    const auto same = [](const auto& x, const auto& y) {
        return std::equal(x.begin(), x.end(), y.begin(), y.end(), [](const auto& p, const auto& q) {
            return wide(p).re == wide(q).re && wide(p).im == wide(q).im;
        });
    };
    return a.method == b.method && a.verified == b.verified && same(a.S, b.S) &&
           same(a.U, b.U) && same(a.V, b.V);
}

// `call`, or nothing when it reports that it failed. Another exception escapes.
template <typename Call>
auto unless_it_fails(Call call) -> std::optional<decltype(call())> {
    try {
        return call();
    } catch (const RuntimeFailure&) {
        return std::nullopt;
    }
}

// Lets a decomposition report a retry without printing it.
struct Quiet {
    Quiet() { set_warning_handler([](const std::string&) {}); }
    ~Quiet() { set_warning_handler({}); }
};

// Everything a verified factorisation promises, for a matrix of size about 2^e.
template <typename Scalar, typename Result>
void expect_verified_svd(const std::vector<Scalar>& a, int rows, int cols, const Result& f,
                         int e = 0) {
    ASSERT_EQ(f.k, std::min(rows, cols));
    ASSERT_EQ(f.S.size(), static_cast<std::size_t>(f.k));
    ASSERT_TRUE(all_finite(f.S) && all_finite(f.U) && all_finite(f.V));
    const Residual r = residual(a, rows, cols, f.U, f.S, f.V, e);
    EXPECT_LE(r.error, bound(rows, cols) * r.norm);
    EXPECT_LE(overlap_error(f.U, rows, f.k), bound(rows, cols));
    EXPECT_LE(overlap_error(f.V, cols, f.k), bound(rows, cols));
    EXPECT_TRUE(std::is_sorted(f.S.rbegin(), f.S.rend()));
    EXPECT_GE(f.S.back(), 0.0);
}

// The factorisation under SvdRejection::Fix, or nothing when it fails, after a check of
// all three settings. Ignore shows what the kernel itself made of the matrix, and the
// other two have to follow from that.
//   e = the entries are about 2^e in size
template <typename Scalar>
auto checked_svd(const std::vector<Scalar>& a, int rows, int cols, SVDMethod method, int e) {
    const auto with = [&](SVDMethod kernel, SvdRejection rejection) {
        return unless_it_fails([&] { return linalg::svd(a, rows, cols, kernel, {rejection}); });
    };
    const auto own = with(method, SvdRejection::Ignore);
    const bool good = own && own->method == method && own->verified;
    if (own && !own->verified) {
        const Residual r = residual(a, rows, cols, own->U, own->S, own->V, e);
        EXPECT_FALSE(r.error <= bound(rows, cols) * r.norm) << "refused a good factorisation";
    }

    const auto thrown = with(method, SvdRejection::Throw);
    EXPECT_EQ(thrown.has_value(), good);
    if (thrown && own) {
        EXPECT_TRUE(same_factors(*thrown, *own));
    }

    const auto fixed = with(method, SvdRejection::Fix);
    if (fixed) {
        EXPECT_TRUE(fixed->verified);
        EXPECT_EQ(fixed->method, good ? method : SVDMethod::Jacobi);
        const auto direct = with(fixed->method, SvdRejection::Ignore);
        EXPECT_TRUE(direct && same_factors(*fixed, *direct));
        expect_verified_svd(a, rows, cols, *fixed, e);
    } else {
        EXPECT_FALSE(good);
    }
    return fixed;
}

// =============================================================================
// Scales
// =============================================================================

// Exponents from subnormal entries to ones near the largest double.
constexpr int kLowest = -1060, kHighest = 1020, kStep = 40;
// Between these every entry, norm and value is a normal number, so no kernel has a
// reason to fail.
constexpr int kNormal = 1000;
// The exponent of a matrix whose entries are half the largest double.
constexpr int kHalfMax = 1023;

template <typename Scalar>
class V11331LinalgSweeps : public ::testing::Test {};
using Scalars = ::testing::Types<double, Complex128>;
TYPED_TEST_SUITE(V11331LinalgSweeps, Scalars);

}  // namespace

// =============================================================================
// svd
// =============================================================================

TYPED_TEST(V11331LinalgSweeps, SvdOnHardMatrices) {
    const Quiet quiet;
    constexpr std::pair<int, int> kShapes[] = {{1, 1}, {1, 7},   {7, 1},   {1, 64}, {64, 1},
                                               {5, 3}, {33, 20}, {20, 33}, {8, 8},  {64, 64}};
    for (int seed = 0; seed < sweep_seeds(2); ++seed) {
        std::mt19937_64 rng(kSeed + seed);
        for (const auto& [rows, cols] : kShapes) {
            for (const auto& m : hard_matrices<TypeParam>(rows, cols, rng)) {
                for (const SVDMethod method : kMethods) {
                    SCOPED_TRACE(m.name + " " + shape(rows, cols) + ", " + to_string(method) +
                                 ", seed " + std::to_string(seed));
                    const auto fixed = checked_svd(m.a, rows, cols, method, 0);
                    // Every entry is of ordinary size, so the rescue has to succeed.
                    ASSERT_TRUE(fixed.has_value());

                    // Nothing is stated for the values of EigenBDC on a rank-deficient matrix.
                    if (!m.values || (method == SVDMethod::EigenBDC && !m.full_rank)) continue;
                    // The entries of the matrix are rounded, which moves a value by their
                    // error: at most eps/2 of the norm, itself at most √N·s_max.
                    const double allowed =
                        (bound(rows, cols) + std::max(rows, cols) * kEps) * m.values->front();
                    for (int i = 0; i < fixed->k; ++i)
                        EXPECT_NEAR(fixed->S[i], (*m.values)[i], allowed) << "value " << i;
                }
            }
        }
    }
}

TYPED_TEST(V11331LinalgSweeps, SvdAtEveryScale) {
    const Quiet quiet;
    std::mt19937_64 rng(kSeed + 100);
    for (const auto& [rows, cols] : {std::pair{12, 9}, {9, 12}, {1, 5}}) {
        const auto a = random_matrix<TypeParam>(rows, cols, rng);
        for (const SVDMethod method : kMethods) {
            const auto base = linalg::svd(a, rows, cols, method);
            for (int e = kLowest; e <= kHighest; e += kStep) {
                SCOPED_TRACE(shape(rows, cols) + ", " + to_string(method) + ", 2^" +
                             std::to_string(e));
                const auto f = checked_svd(scaled(a, e), rows, cols, method, e);
                if (std::abs(e) <= kNormal) {
                    EXPECT_TRUE(f.has_value());
                }
                if (!f) continue;
                // Both spectra within their bound, and every scaled entry rounded by
                // one denorm_min at most.
                const double allowed = 2.0 * bound(rows, cols) * base.S[0] +
                                       rows * cols * std::ldexp(kDenorm, -e);
                for (int i = 0; i < base.k; ++i)
                    EXPECT_NEAR(std::ldexp(f->S[i], -e), base.S[i], allowed) << "value " << i;
            }
        }
    }

    // Half the largest double in every entry, with signs. From three rows on the
    // largest singular value can be past the range, and then the call has to fail.
    for (const auto& [rows, cols] : {std::pair{1, 1}, {2, 1}, {2, 2}, {5, 4}, {12, 12}}) {
        std::vector<TypeParam> b(rows * cols);
        for (TypeParam& x : b)
            x = TypeParam((rng() & 1 ? 0.5 : -0.5) * std::numeric_limits<double>::max());
        for (const SVDMethod method : kMethods) {
            SCOPED_TRACE("half the largest double, " + shape(rows, cols) + ", " +
                         to_string(method));
            checked_svd(b, rows, cols, method, kHalfMax);
        }
    }
}

// Columns, or rows, that are orthonormal up to a factor each: the factors are the
// singular values. Rounding the entries moves each value by a relative rounding only.
TYPED_TEST(V11331LinalgSweeps, JacobiKeepsSmallValues) {
    constexpr double kDecades = 30.0;
    for (int seed = 0; seed < sweep_seeds(3); ++seed) {
        std::mt19937_64 rng(kSeed + 200 + seed);
        for (const auto& [n, k] : {std::pair{7, 7}, {20, 12}, {32, 32}, {64, 40}}) {
            const std::vector<Cx> q = orthonormal<TypeParam>(n, k, rng);
            std::vector<double> d(k);
            for (double& x : d) x = std::pow(10.0, -kDecades * next_unit(rng));
            d[rng() % k] = 1.0;
            std::vector<double> sorted = d;
            std::sort(sorted.rbegin(), sorted.rend());
            for (const bool columns : {true, false}) {
                SCOPED_TRACE(shape(n, k) + (columns ? ", columns" : ", rows") + " scaled, seed " +
                             std::to_string(seed));
                std::vector<TypeParam> a(static_cast<std::size_t>(n) * k);
                for (int i = 0; i < n; ++i)
                    for (int l = 0; l < k; ++l)
                        a[columns ? i * k + l : l * n + i] =
                            narrow<TypeParam>(Cx{d[l], 0} * q[i * k + l]);
                const auto f =
                    linalg::svd(a, columns ? n : k, columns ? k : n, SVDMethod::Jacobi);
                for (int i = 0; i < k; ++i)
                    EXPECT_NEAR(f.S[i], sorted[i], bound(n, k) * sorted[i]) << "value " << i;
            }
        }
    }
}

// =============================================================================
// qr
// =============================================================================

// What qr promises, for a matrix of size about 2^e.
template <typename Scalar>
void check_qr(const std::vector<Scalar>& a, int rows, int cols, int e) {
    const auto f = unless_it_fails([&] { return linalg::qr(a, rows, cols); });
    if (std::abs(e) <= kNormal) {
        EXPECT_TRUE(f.has_value());
    }
    if (!f) return;
    ASSERT_TRUE(all_finite(f->Q) && all_finite(f->R));
    const std::vector<Cx> want = at_unit_scale(a, e), q = widened(f->Q),
                          r = at_unit_scale(f->R, e);
    std::vector<Cx> got(want.size());
    for (int i = 0; i < rows; ++i)
        for (int l = 0; l < f->k; ++l)
            for (int j = 0; j < cols; ++j)
                got[i * cols + j] = got[i * cols + j] + q[i * f->k + l] * r[l * cols + j];
    // An R of subnormal numbers is off by one denorm_min an operation.
    const double tiny = std::ldexp(kDenorm, -e) * rows * cols * f->k;
    EXPECT_LE(distance(want, got), bound(rows, cols) * frobenius(want) + tiny);
    EXPECT_LE(overlap_error(f->Q, rows, f->k), bound(rows, cols));
    for (int i = 0; i < f->k; ++i)
        for (int j = 0; j < i; ++j) EXPECT_EQ(size(r[i * cols + j]), 0);
}

TYPED_TEST(V11331LinalgSweeps, QrAtEveryScale) {
    std::mt19937_64 rng(kSeed + 300);
    for (const auto& [rows, cols] : {std::pair{12, 9}, {9, 12}, {1, 5}, {5, 1}}) {
        const auto a = random_matrix<TypeParam>(rows, cols, rng);
        for (int e = kLowest; e <= kHighest; e += kStep) {
            SCOPED_TRACE(shape(rows, cols) + ", 2^" + std::to_string(e));
            check_qr(scaled(a, e), rows, cols, e);
        }
        SCOPED_TRACE(shape(rows, cols) + ", half the largest double");
        std::vector<TypeParam> b(a.size());
        for (TypeParam& x : b)
            x = TypeParam((rng() & 1 ? 0.5 : -0.5) * std::numeric_limits<double>::max());
        check_qr(b, rows, cols, kHalfMax);
    }
}

// =============================================================================
// eigh
// =============================================================================

// Three clusters of n/3 values, each spread over `width`.
TYPED_TEST(V11331LinalgSweeps, EighOnRepeatedValues) {
    constexpr double kCentres[] = {-1.0, 0.5, 1.0};
    for (int seed = 0; seed < sweep_seeds(3); ++seed) {
        std::mt19937_64 rng(kSeed + 400 + seed);
        for (const int n : {2, 5, 16, 33, 64}) {
            for (const double width : {0.0, 1e-15, 1e-8}) {
                SCOPED_TRACE("n " + std::to_string(n) + ", width " +
                             ::testing::PrintToString(width) + ", seed " + std::to_string(seed));
                std::vector<double> d(n);
                for (int i = 0; i < n; ++i) d[i] = kCentres[i % 3] + width * next_unit(rng);
                const auto a = with_eigenvalues<TypeParam>(d, rng);
                std::sort(d.begin(), d.end());
                const auto f = linalg::eigh(a, n);
                const Residual r = residual(a, n, n, f.vectors, f.values, f.vectors);
                EXPECT_LE(r.error, bound(n, n) * r.norm);
                EXPECT_LE(overlap_error(f.vectors, n, n), bound(n, n));
                EXPECT_TRUE(std::is_sorted(f.values.begin(), f.values.end()));
                // Rounding the entries of the matrix moves a value by eps of the norm
                // at most.
                for (int i = 0; i < n; ++i)
                    EXPECT_NEAR(f.values[i], d[i], (bound(n, n) + kEps) * r.norm) << i;
            }
        }
    }
}

TYPED_TEST(V11331LinalgSweeps, EighAtEveryScale) {
    std::mt19937_64 rng(kSeed + 500);
    for (const int n : {1, 2, 5, 12}) {
        std::vector<double> d(n);
        for (double& x : d) x = next_symmetric(rng);
        const auto a = with_eigenvalues<TypeParam>(d, rng);
        const std::vector<double> base = linalg::eigh(a, n).values;
        for (int e = kLowest; e <= kHighest; e += kStep) {
            SCOPED_TRACE("n " + std::to_string(n) + ", 2^" + std::to_string(e));
            const auto b = scaled(a, e);
            const auto f = unless_it_fails([&] { return linalg::eigh(b, n); });
            if (std::abs(e) <= kNormal) {
                EXPECT_TRUE(f.has_value());
            }
            if (!f) continue;
            ASSERT_TRUE(all_finite(f->values) && all_finite(f->vectors));
            const Residual r = residual(b, n, n, f->vectors, f->values, f->vectors, e);
            // Subnormal values are off by one denorm_min an operation.
            const double tiny = std::ldexp(kDenorm, -e) * n * n * n;
            EXPECT_LE(r.error, bound(n, n) * r.norm + tiny);
            EXPECT_LE(overlap_error(f->vectors, n, n), bound(n, n));
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(std::ldexp(f->values[i], -e), base[i],
                            2.0 * bound(n, n) * r.norm + tiny)
                    << "value " << i;
        }
    }
}

// Half the largest double in every entry: the largest eigenvalue is n times that, which
// from n = 3 on no double holds.
TYPED_TEST(V11331LinalgSweeps, EighFailsWhenAValueIsPastTheRange) {
    for (const int n : {1, 2, 3, 5, 12}) {
        SCOPED_TRACE(n);
        const std::vector<TypeParam> a(static_cast<std::size_t>(n) * n,
                                       TypeParam(0.5 * std::numeric_limits<double>::max()));
        const auto f = unless_it_fails([&] { return linalg::eigh(a, n); });
        if (n > 2) {
            EXPECT_FALSE(f.has_value()) << "returned " << ::testing::PrintToString(f->values);
        } else if (f) {
            const Residual r = residual(a, n, n, f->vectors, f->values, f->vectors, kHalfMax);
            EXPECT_LE(r.error, bound(n, n) * r.norm);
        }
    }
}

// Entries (m, ±m) off a zero diagonal: the eigenvalues are ±√2·m, past the range for the
// largest double. The arithmetic can meet ∞ - ∞ on the way, so the value may be a NaN.
TEST(V11331LinalgOverloads, EighFailsWhenAnEntryHasNoModulus) {
    const double m = std::numeric_limits<double>::max();
    const std::vector<Complex128> a = {{0.0, 0.0}, {m, -m}, {m, m}, {0.0, 0.0}};
    const auto f = unless_it_fails([&] { return linalg::eigh(a, 2); });
    EXPECT_FALSE(f.has_value()) << "returned " << ::testing::PrintToString(f->values);
}

TYPED_TEST(V11331LinalgSweeps, AShapeWithoutEntriesIsRefused) {
    const std::vector<TypeParam> none;
    const auto expect_refused = [](const std::string& reason, const auto& call) {
        try {
            (void)call();
            ADD_FAILURE() << "accepted; expected: " << reason;
        } catch (const InvalidArgument& e) {
            EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
        }
    };
    for (const auto& [rows, cols] : {std::pair{0, 0}, {0, 3}, {3, 0}, {-1, 3}, {3, -1}, {-2, -2}}) {
        const int m = rows, n = cols;
        const std::string reason =
            "at least 1 x 1, got " + std::to_string(m) + " x " + std::to_string(n);
        for (const SVDMethod method : kMethods)
            expect_refused(reason, [&] { return linalg::svd(none, m, n, method); });
        expect_refused(reason, [&] { return linalg::qr(none, m, n); });
        if (m == n) expect_refused(reason, [&] { return linalg::eigh(none, n); });
    }
}

// =============================================================================
// The backends, called directly
// =============================================================================

// linalg refuses these shapes first. The MPS layers call the backends themselves.
TYPED_TEST(V11331LinalgSweeps, TheBackendsReportAnEmptyShape) {
    using Entry = std::conditional_t<kIsReal<TypeParam>, double, std::complex<double>>;
    using detail::MatrixOrder;
    Entry x{};
    double s = 0.0;
    for (const auto& [rows, cols] : {std::pair{0, 0}, {0, 1}, {1, 0}, {-1, 1}, {1, -1}}) {
        SCOPED_TRACE(shape(rows, cols));
        for (const SVDMethod method : kMethods)
            EXPECT_FALSE(detail::svd_thin(&x, rows, cols, MatrixOrder::RowMajor, method, &x, &s, &x));
        for (const SVDMethod method : {SVDMethod::Jacobi, SVDMethod::BDC})
            EXPECT_FALSE(detail::autonne_svd_thin(&x, rows, cols, MatrixOrder::RowMajor, method, &x,
                                                  &s, &x));
        EXPECT_FALSE(detail::qr_thin(&x, rows, cols, MatrixOrder::RowMajor, &x, &x));
    }
    for (const int n : {0, -1})
        EXPECT_FALSE(detail::eigh(&x, n, MatrixOrder::RowMajor, &s, &x));
}

// =============================================================================
// The real and the complex overload
// =============================================================================

TEST(V11331LinalgOverloads, RealAndComplexAgree) {
    const Quiet quiet;
    const auto widen = [](const std::vector<double>& a) {
        return std::vector<Complex128>(a.begin(), a.end());
    };
    for (int seed = 0; seed < sweep_seeds(3); ++seed) {
        std::mt19937_64 rng(kSeed + 600 + seed);
        for (const auto& [rows, cols] : {std::pair{1, 7}, {8, 8}, {33, 20}, {20, 33}, {64, 64}}) {
            const auto a = random_matrix<double>(rows, cols, rng);
            for (const SVDMethod method : kMethods) {
                SCOPED_TRACE(shape(rows, cols) + ", " + to_string(method));
                const auto real = linalg::svd(a, rows, cols, method);
                const auto complex = linalg::svd(widen(a), rows, cols, method);
                ASSERT_EQ(real.S.size(), complex.S.size());
                for (std::size_t i = 0; i < real.S.size(); ++i)
                    EXPECT_NEAR(real.S[i], complex.S[i], 2.0 * bound(rows, cols) * real.S[0]) << i;
            }
        }
        for (const int n : {1, 5, 16, 64}) {
            SCOPED_TRACE("eigh, n " + std::to_string(n));
            std::vector<double> d(n);
            for (double& x : d) x = next_symmetric(rng);
            const auto a = with_eigenvalues<double>(d, rng);
            const auto real = linalg::eigh(a, n).values;
            const auto complex = linalg::eigh(widen(a), n).values;
            const double allowed = 2.0 * bound(n, n) * frobenius(widened(a));
            for (int i = 0; i < n; ++i) EXPECT_NEAR(real[i], complex[i], allowed) << i;
        }
    }
}

// A matrix with no real part, so that its size shows in the imaginary parts alone.
TEST(V11331LinalgOverloads, AnImaginaryMatrixAtEveryScale) {
    const Quiet quiet;
    std::mt19937_64 rng(kSeed + 700);
    for (const auto& [rows, cols] : {std::pair{12, 9}, {9, 12}}) {
        std::vector<Complex128> a;
        for (const double x : random_matrix<double>(rows, cols, rng)) a.emplace_back(0.0, x);
        for (int e = -kNormal; e <= kNormal; e += kStep) {
            SCOPED_TRACE(shape(rows, cols) + ", 2^" + std::to_string(e));
            const auto b = scaled(a, e);
            check_qr(b, rows, cols, e);
            for (const SVDMethod method : kMethods) {
                SCOPED_TRACE(to_string(method));
                EXPECT_TRUE(checked_svd(b, rows, cols, method, e).has_value());
            }
        }
    }
}
