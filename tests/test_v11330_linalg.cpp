// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.0 - decompositions of real and complex matrices: the real overloads of
// the backend, in both storage orders, and the public lindblad::linalg functions
// against the bounds their header states.

#include <gtest/gtest.h>

#include "lindblad/detail/eigen_backend.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"
#include "lindblad/linalg.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace lindblad;
using detail::MatrixOrder;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr std::uint64_t kSeed = 0x5EED1330ULL;
const SVDMethod kMethods[] = {SVDMethod::Jacobi, SVDMethod::BDC,
                              SVDMethod::EigenJacobi, SVDMethod::EigenBDC};

// Uniform in [-1, 1), from the engine's exactly specified output.
double next_symmetric(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * kEps - 1.0;
}

std::size_t at(int i, int j, int rows, int cols, MatrixOrder order) {
    return order == MatrixOrder::RowMajor ? static_cast<std::size_t>(i) * cols + j
                                          : static_cast<std::size_t>(j) * rows + i;
}

}  // namespace

// =============================================================================
// The real overloads of detail::eigen_backend
// =============================================================================

// A matrix read in the wrong order is its transpose, which factorises without
// an error, so each factorisation is multiplied out against the entries it was
// given. The factors themselves are column-major for either input order.
TEST(V11330RealBackend, FactorsRebuildAMatrixInEitherStorageOrder) {
    std::mt19937_64 rng(kSeed);
    const int shapes[][2] = {{3, 5}, {5, 3}, {4, 4}};
    for (const auto& shape : shapes) {
        const int m = shape[0], n = shape[1], k = std::min(m, n);
        const double bound = 64.0 * std::max(m, n) * kEps * std::sqrt(1.0 * m * n);
        for (const MatrixOrder order : {MatrixOrder::RowMajor, MatrixOrder::ColMajor}) {
            SCOPED_TRACE(std::to_string(m) + "x" + std::to_string(n) +
                         (order == MatrixOrder::RowMajor ? " row-major" : " column-major"));
            std::vector<double> a(static_cast<std::size_t>(m) * n);
            for (double& x : a) x = next_symmetric(rng);

            for (const SVDMethod method : kMethods) {
                std::vector<double> U(m * k), S(k), V(n * k);
                ASSERT_TRUE(detail::svd_thin(a.data(), m, n, order, method, U.data(),
                                             S.data(), V.data()));
                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j < n; ++j) {
                        double sum = 0.0;
                        for (int l = 0; l < k; ++l) sum += U[l * m + i] * S[l] * V[l * n + j];
                        EXPECT_NEAR(sum, a[at(i, j, m, n, order)], bound)
                            << "svd " << to_string(method) << " (" << i << ", " << j << ")";
                    }
                }
            }

            std::vector<double> Q(m * k), R(k * n);
            ASSERT_TRUE(detail::qr_thin(a.data(), m, n, order, Q.data(), R.data()));
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    double sum = 0.0;
                    for (int l = 0; l < k; ++l) sum += Q[l * m + i] * R[j * k + l];
                    EXPECT_NEAR(sum, a[at(i, j, m, n, order)], bound)
                        << "qr (" << i << ", " << j << ")";
                }
            }
        }
    }
}

TEST(V11330RealBackend, EighRebuildsASymmetricMatrix) {
    constexpr int n = 5;
    std::mt19937_64 rng(kSeed);
    std::vector<double> a(n * n);
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) a[i * n + j] = a[j * n + i] = next_symmetric(rng);

    for (const MatrixOrder order : {MatrixOrder::RowMajor, MatrixOrder::ColMajor}) {
        std::vector<double> w(n), v(n * n), only(n);
        ASSERT_TRUE(detail::eigh(a.data(), n, order, w.data(), v.data()));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double sum = 0.0;
                for (int l = 0; l < n; ++l) sum += v[l * n + i] * w[l] * v[l * n + j];
                EXPECT_NEAR(sum, a[i * n + j], 64.0 * n * kEps * n);
            }
        }
        EXPECT_TRUE(std::is_sorted(w.begin(), w.end()));

        // A null eigenvector buffer asks for the spectrum alone.
        ASSERT_TRUE(detail::eigh(a.data(), n, order, only.data(), nullptr));
        for (int l = 0; l < n; ++l) EXPECT_NEAR(only[l], w[l], 64.0 * n * kEps * n);
    }
}

TEST(V11330RealBackend, AnEmptyShapeIsReported) {
    double x = 0.0;
    for (const SVDMethod method : kMethods)
        EXPECT_FALSE(detail::svd_thin(&x, 0, 1, MatrixOrder::RowMajor, method, &x, &x, &x));
    EXPECT_FALSE(detail::qr_thin(&x, 1, 0, MatrixOrder::RowMajor, &x, &x));
    EXPECT_FALSE(detail::eigh(&x, 0, MatrixOrder::RowMajor, &x, &x));
}

// =============================================================================
// lindblad::linalg
// =============================================================================

namespace {

using Cplx = std::complex<double>;

Cplx value(const Complex128& z) { return {z.real, z.imag}; }
Cplx value(double x) { return {x, 0.0}; }

// A phase of modulus 1 whose products are exact: 1, i, -1, -i for a complex
// matrix and 1, -1 for a real one.
template <typename Scalar>
Scalar unit(int n) {
    if constexpr (std::is_same_v<Scalar, double>) {
        return n % 2 ? -1.0 : 1.0;
    } else {
        constexpr double re[] = {1, 0, -1, 0}, im[] = {0, 1, 0, -1};
        return {re[n % 4], im[n % 4]};
    }
}

template <typename Scalar>
std::vector<Scalar> random_matrix(int rows, int cols, std::mt19937_64& rng) {
    std::vector<Scalar> a(static_cast<std::size_t>(rows) * cols);
    for (Scalar& x : a) {
        if constexpr (std::is_same_v<Scalar, double>) {
            x = next_symmetric(rng);
        } else {
            const double re = next_symmetric(rng);
            const double im = next_symmetric(rng);
            x = {re, im};
        }
    }
    return a;
}

template <typename Scalar>
std::vector<Scalar> random_hermitian(int n, std::mt19937_64& rng) {
    std::vector<Scalar> a = random_matrix<Scalar>(n, n, rng);
    for (int i = 0; i < n; ++i) {
        if constexpr (!std::is_same_v<Scalar, double>) a[i * n + i].imag = 0.0;
        for (int j = i + 1; j < n; ++j) {
            if constexpr (std::is_same_v<Scalar, double>)
                a[j * n + i] = a[i * n + j];
            else
                a[j * n + i] = a[i * n + j].conj();
        }
    }
    return a;
}

template <typename Scalar>
double frobenius(const std::vector<Scalar>& a) {
    double sum = 0.0;
    for (const Scalar& x : a) sum += std::norm(value(x));
    return std::sqrt(sum);
}

// ‖A - X·diag(d)·Y†‖, all row-major: X is rows x k and Y is cols x k.
template <typename Scalar>
double residual(const std::vector<Scalar>& a, int rows, int cols,
                const std::vector<Scalar>& x, const std::vector<double>& d,
                const std::vector<Scalar>& y) {
    const int k = static_cast<int>(d.size());
    double sum = 0.0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            Cplx e = value(a[i * cols + j]);
            for (int l = 0; l < k; ++l)
                e -= value(x[i * k + l]) * d[l] * std::conj(value(y[j * k + l]));
            sum += std::norm(e);
        }
    }
    return std::sqrt(sum);
}

// max |X†X - I| of an n x k row-major X.
template <typename Scalar>
double overlap_error(const std::vector<Scalar>& x, int n, int k) {
    double worst = 0.0;
    for (int p = 0; p < k; ++p) {
        for (int q = 0; q < k; ++q) {
            Cplx sum = (p == q) ? -1.0 : 0.0;
            for (int i = 0; i < n; ++i)
                sum += std::conj(value(x[i * k + p])) * value(x[i * k + q]);
            worst = std::max(worst, std::abs(sum));
        }
    }
    return worst;
}

const int kShapes[][2] = {{1, 1}, {4, 4}, {9, 27}, {27, 9}, {64, 64}};

double bound(int rows, int cols) { return 64.0 * std::max(rows, cols) * kEps; }

// 4 x 4 with orthonormal columns, every entry ±1/2: sums and products with it
// are exact, so a matrix built from it has the spectrum it was given exactly.
constexpr double kHalf[4][4] = {{0.5, 0.5, 0.5, 0.5},
                                {0.5, -0.5, 0.5, -0.5},
                                {0.5, 0.5, -0.5, -0.5},
                                {0.5, -0.5, -0.5, 0.5}};

// L·diag(d)·R†, with L and R the matrix above, their rows multiplied by exact
// phases. With `same`, R = L and the result is Hermitian.
template <typename Scalar>
std::vector<Scalar> with_spectrum(const std::array<double, 4>& d, bool same) {
    std::vector<Scalar> a(16);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double sum = 0.0;
            for (int l = 0; l < 4; ++l) sum += kHalf[i][l] * d[l] * kHalf[j][l];
            // The phase of row i of L times the conjugate of that of row j of R.
            a[i * 4 + j] = unit<Scalar>(same ? i + 3 * j : i + 2 * j) * sum;
        }
    }
    return a;
}

// Counts the warnings that contain a text, while it is in scope.
class WarningCount {
public:
    explicit WarningCount(std::string text) : text_(std::move(text)) {
        set_warning_handler(nullptr);
        flush_warnings();
        set_warning_handler([this](const std::string& m) {
            if (m.find(text_) != std::string::npos) ++count_;
        });
    }
    ~WarningCount() {
        set_warning_handler(nullptr);
        flush_warnings();
    }
    WarningCount(const WarningCount&) = delete;
    WarningCount& operator=(const WarningCount&) = delete;
    int count() const { return count_; }

private:
    std::string text_;
    int count_ = 0;
};

template <typename Scalar>
class V11330Linalg : public ::testing::Test {};
using Scalars = ::testing::Types<double, Complex128>;
TYPED_TEST_SUITE(V11330Linalg, Scalars);

// `call` throws InvalidArgument, and the message starts with `entry_point` and
// contains `reason`.
void expect_refused(const std::string& entry_point, const std::string& reason,
                    const std::function<void()>& call) {
    try {
        call();
        ADD_FAILURE() << entry_point << " accepted the operand";
    } catch (const InvalidArgument& e) {
        const std::string what = e.what();
        EXPECT_EQ(what.rfind(entry_point, 0), 0u) << what;
        EXPECT_NE(what.find(reason), std::string::npos) << what;
    } catch (const std::exception& e) {
        ADD_FAILURE() << entry_point << " threw another type: " << e.what();
    }
}

}  // namespace

TYPED_TEST(V11330Linalg, SvdHoldsItsBounds) {
    std::mt19937_64 rng(kSeed);
    for (const auto& [m, n] : kShapes) {
        const auto a = random_matrix<TypeParam>(m, n, rng);
        for (const SVDMethod method : kMethods) {
            SCOPED_TRACE(std::string(to_string(method)) + " " + std::to_string(m) + "x" +
                         std::to_string(n));
            const auto f = linalg::svd(a, m, n, method);
            const std::size_t k = std::min(m, n);
            ASSERT_EQ(f.k, std::min(m, n));
            ASSERT_EQ(f.U.size(), m * k);
            ASSERT_EQ(f.S.size(), k);
            ASSERT_EQ(f.V.size(), n * k);
            EXPECT_LE(residual(a, m, n, f.U, f.S, f.V), bound(m, n) * frobenius(a));
            EXPECT_LE(overlap_error(f.U, m, f.k), bound(m, n));
            EXPECT_LE(overlap_error(f.V, n, f.k), bound(m, n));
            EXPECT_TRUE(std::is_sorted(f.S.rbegin(), f.S.rend()));
            EXPECT_GE(f.S.back(), 0.0);
        }
    }
}

TYPED_TEST(V11330Linalg, QrHoldsItsBounds) {
    std::mt19937_64 rng(kSeed);
    for (const auto& [m, n] : kShapes) {
        SCOPED_TRACE(std::to_string(m) + "x" + std::to_string(n));
        const auto a = random_matrix<TypeParam>(m, n, rng);
        const auto f = linalg::qr(a, m, n);
        const int k = std::min(m, n);
        ASSERT_EQ(f.k, k);
        ASSERT_EQ(f.Q.size(), static_cast<std::size_t>(m) * k);
        ASSERT_EQ(f.R.size(), static_cast<std::size_t>(k) * n);
        double sum = 0.0;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                Cplx e = value(a[i * n + j]);
                for (int l = 0; l < k; ++l) e -= value(f.Q[i * k + l]) * value(f.R[l * n + j]);
                sum += std::norm(e);
            }
        }
        EXPECT_LE(std::sqrt(sum), bound(m, n) * frobenius(a));
        EXPECT_LE(overlap_error(f.Q, m, k), bound(m, n));
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < i; ++j)
                EXPECT_EQ(value(f.R[i * n + j]), Cplx(0.0)) << "R(" << i << ", " << j << ")";
    }
}

TYPED_TEST(V11330Linalg, SvdUsesBdcUnlessAskedOtherwise) {
    std::mt19937_64 rng(kSeed);
    const auto a = random_matrix<TypeParam>(9, 6, rng);
    const auto f = linalg::svd(a, 9, 6);
    const auto bdc = linalg::svd(a, 9, 6, SVDMethod::BDC);
    EXPECT_EQ(f.method, SVDMethod::BDC);
    EXPECT_TRUE(f.verified);
    EXPECT_EQ(f.S, bdc.S);
    for (std::size_t i = 0; i < f.U.size(); ++i) ASSERT_EQ(value(f.U[i]), value(bdc.U[i]));
    for (const SVDMethod method : kMethods)
        EXPECT_EQ(linalg::svd(a, 9, 6, method).method, method) << to_string(method);
}

// The check scales with the matrix: a good factorisation is accepted at any size
// of entry, and no rescue is needed.
TYPED_TEST(V11330Linalg, SvdIsAcceptedAtEveryScale) {
    std::mt19937_64 rng(kSeed);
    const auto a = random_matrix<TypeParam>(7, 5, rng);
    for (const double scale : {1e-300, 1e-160, 1e160, 1e300}) {
        auto scaled = a;
        for (auto& x : scaled) x = x * scale;
        for (const SVDMethod method : kMethods) {
            const auto f = linalg::svd(scaled, 7, 5, method, {SvdRejection::Throw});
            EXPECT_EQ(f.method, method) << scale;
            EXPECT_TRUE(f.verified) << scale;
        }
    }
    EXPECT_TRUE(linalg::svd(std::vector<TypeParam>(6), 3, 2).verified);
}

// Every entry is the largest double, so the largest singular value is twice that:
// the autonne kernels decline, and the Eigen ones return an infinity.
TYPED_TEST(V11330Linalg, SvdAppliesItsRejectionOptions) {
    const std::vector<TypeParam> huge(4, TypeParam(std::numeric_limits<double>::max()));
    const auto attempt = [&huge](SVDMethod method, const linalg::SvdOptions& options,
                                 int* reports) {
        // Every report starts like this; the one-time notes do not.
        const WarningCount seen("linalg::svd: the ");
        std::string message;
        try {
            const auto f = linalg::svd(huge, 2, 2, method, options);
            message = f.verified ? "verified" : "unverified";
            EXPECT_EQ(f.method, method);
        } catch (const RuntimeFailure& e) {
            message = e.what();
        }
        *reports = seen.count();
        return message;
    };
    for (const SVDMethod method : kMethods) {
        SCOPED_TRACE(to_string(method));
        const bool eigen = method == SVDMethod::EigenJacobi || method == SVDMethod::EigenBDC;
        const bool jacobi = method == SVDMethod::Jacobi;
        int reported = 0;

        const std::string fix = attempt(method, {}, &reported);
        EXPECT_NE(fix.find("no kernel is left to try"), std::string::npos) << fix;
        EXPECT_EQ(fix.find("the Jacobi rescue") == std::string::npos, jacobi) << fix;
        EXPECT_EQ(reported, jacobi ? 0 : 1);

        const std::string thrown = attempt(method, {SvdRejection::Throw}, &reported);
        EXPECT_NE(thrown.find("svd_rejection is SvdRejection::Throw"), std::string::npos) << thrown;
        EXPECT_EQ(thrown.find("rescue"), std::string::npos) << thrown;
        EXPECT_EQ(reported, 0);

        const std::string ignored = attempt(method, {SvdRejection::Ignore}, &reported);
        EXPECT_EQ(ignored == "unverified", eigen) << ignored;
        EXPECT_EQ(reported, 0) << "Ignore reports nothing";

        attempt(method, {SvdRejection::Fix, SvdReport::Silent}, &reported);
        EXPECT_EQ(reported, 0);
        attempt(method, {SvdRejection::Ignore, SvdReport::Silent}, &reported);
        EXPECT_EQ(reported, 0);
    }
}

// Scaling by a power of two is exact, so Q keeps its bits and R is scaled.
TYPED_TEST(V11330Linalg, QrDoesNotDependOnTheScale) {
    const auto times = [](const TypeParam& x, int e) {
        if constexpr (std::is_same_v<TypeParam, double>) return std::ldexp(x, e);
        else return Complex128(std::ldexp(x.real, e), std::ldexp(x.imag, e));
    };
    std::mt19937_64 rng(kSeed);
    for (const auto& [m, n] : {std::pair{5, 4}, {4, 5}, {64, 64}}) {
        const auto a = random_matrix<TypeParam>(m, n, rng);
        const auto f = linalg::qr(a, m, n);
        for (const int e : {-1000, -530, 530, 1000}) {
            SCOPED_TRACE(std::to_string(m) + "x" + std::to_string(n) + ", 2^" + std::to_string(e));
            auto scaled = a;
            for (auto& x : scaled) x = times(x, e);
            const auto g = linalg::qr(scaled, m, n);
            for (std::size_t i = 0; i < f.Q.size(); ++i) ASSERT_EQ(value(g.Q[i]), value(f.Q[i]));
            for (std::size_t i = 0; i < f.R.size(); ++i)
                ASSERT_EQ(value(g.R[i]), value(times(f.R[i], e)));
        }
    }
    // Columns of very different size: Q stays orthonormal.
    auto graded = random_matrix<TypeParam>(5, 4, rng);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 4; ++j) graded[i * 4 + j] = times(graded[i * 4 + j], -260 * j);
    EXPECT_LE(overlap_error(linalg::qr(graded, 5, 4).Q, 5, 4), bound(5, 4));

    for (const auto& x : linalg::qr(std::vector<TypeParam>(6), 3, 2).R)
        EXPECT_EQ(value(x), Cplx(0.0));
    // The norm of a column of two such entries is past the largest double.
    const std::vector<TypeParam> huge(4, TypeParam(std::numeric_limits<double>::max()));
    EXPECT_THROW((void)linalg::qr(huge, 2, 2), RuntimeFailure);
}

TYPED_TEST(V11330Linalg, EighHoldsItsBounds) {
    std::mt19937_64 rng(kSeed);
    for (const int n : {1, 4, 27, 64}) {
        SCOPED_TRACE(n);
        const auto a = random_hermitian<TypeParam>(n, rng);
        const auto f = linalg::eigh(a, n);
        ASSERT_EQ(f.values.size(), static_cast<std::size_t>(n));
        ASSERT_EQ(f.vectors.size(), static_cast<std::size_t>(n) * n);
        EXPECT_LE(residual(a, n, n, f.vectors, f.values, f.vectors), bound(n, n) * frobenius(a));
        EXPECT_LE(overlap_error(f.vectors, n, n), bound(n, n));
        EXPECT_TRUE(std::is_sorted(f.values.begin(), f.values.end()));
    }
}

// Two values that differ in the fourteenth digit, a zero, and a repeated value.
TYPED_TEST(V11330Linalg, KnownSpectraComeBack) {
    const double close = 1.0 - std::ldexp(1.0, -40);
    for (const std::array<double, 4>& d : {std::array<double, 4>{1.0, close, 0.5, 0.0},
                                           std::array<double, 4>{1.0, 1.0, 0.5, 0.5},
                                           std::array<double, 4>{1.0, 1.0, 1.0, 1.0}}) {
        const auto general = with_spectrum<TypeParam>(d, false);
        for (const SVDMethod method : kMethods) {
            const auto f = linalg::svd(general, 4, 4, method);
            for (int i = 0; i < 4; ++i)
                EXPECT_NEAR(f.S[i], d[i], bound(4, 4) * d[0]) << to_string(method) << " " << i;
            EXPECT_LE(overlap_error(f.U, 4, 4), bound(4, 4)) << to_string(method);
            EXPECT_LE(overlap_error(f.V, 4, 4), bound(4, 4)) << to_string(method);
        }

        // One negative value, so that the order is by value and not by size.
        std::array<double, 4> signed_d = d;
        signed_d[0] = -d[0];
        const auto hermitian = with_spectrum<TypeParam>(signed_d, true);
        const auto e = linalg::eigh(hermitian, 4);
        std::sort(signed_d.begin(), signed_d.end());
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(e.values[i], signed_d[i], bound(4, 4) * frobenius(hermitian)) << i;
        EXPECT_LE(overlap_error(e.vectors, 4, 4), bound(4, 4));
    }
}

// Orthonormal columns scaled by d have the singular values d, and rounding the
// product moves each by a relative rounding only. Only SVDMethod::Jacobi
// promises to return them that well. The scales are out of order because a
// bidiagonalisation started on a small column mixes the large ones into it: with
// them sorted, every method passes.
TYPED_TEST(V11330Linalg, JacobiResolvesAGradedSpectrum) {
    constexpr int n = 7;
    const std::array<double, n> d = {1e-20, 1.0, 1e-30, 1e-5, 1e-25, 1e-10, 1e-15};
    std::array<double, n> sorted = d;
    std::sort(sorted.rbegin(), sorted.rend());

    // Orthonormal to rounding, by Gram-Schmidt run twice in long double.
    std::mt19937_64 rng(kSeed);
    std::array<std::array<long double, n>, n> q;
    for (auto& row : q)
        for (auto& x : row) x = next_symmetric(rng);
    for (int j = 0; j < n; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                long double dot = 0;
                for (int i = 0; i < n; ++i) dot += q[i][p] * q[i][j];
                for (int i = 0; i < n; ++i) q[i][j] -= dot * q[i][p];
            }
        }
        long double norm = 0;
        for (int i = 0; i < n; ++i) norm += q[i][j] * q[i][j];
        for (int i = 0; i < n; ++i) q[i][j] /= std::sqrt(norm);
    }

    for (const bool columns : {true, false}) {
        std::vector<TypeParam> a(n * n);
        for (int i = 0; i < n; ++i)
            for (int l = 0; l < n; ++l)
                a[columns ? i * n + l : l * n + i] =
                    unit<TypeParam>(i) * static_cast<double>(q[i][l] * d[l]);
        const auto f = linalg::svd(a, n, n, SVDMethod::Jacobi);
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(f.S[i], sorted[i], bound(n, n) * sorted[i])
                << (columns ? "columns" : "rows") << " scaled, value " << i;
    }
}

TYPED_TEST(V11330Linalg, AMatrixThatIsNotItsShapeIsRefused) {
    const std::vector<TypeParam> six(6, TypeParam(1.0));
    struct Shape { int rows, cols; const char* reason; };
    for (const Shape& s : {Shape{2, 2, "4 entries"}, Shape{3, 3, "9 entries"},
                           Shape{0, 6, "at least 1 x 1"}, Shape{-2, -3, "at least 1 x 1"}}) {
        for (const SVDMethod method : kMethods)
            expect_refused("linalg::svd", s.reason,
                           [&] { (void)linalg::svd(six, s.rows, s.cols, method); });
        expect_refused("linalg::qr", s.reason, [&] { (void)linalg::qr(six, s.rows, s.cols); });
        if (s.rows == s.cols)
            expect_refused("linalg::eigh", s.reason, [&] { (void)linalg::eigh(six, s.rows); });
    }
    expect_refused("linalg::eigh", "at least 1 x 1",
                   [] { (void)linalg::eigh(std::vector<TypeParam>{}, 0); });
}

// Refused by position and before the validation options are read.
TYPED_TEST(V11330Linalg, ANonFiniteEntryIsRefused) {
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()}) {
        std::vector<std::function<void(TypeParam&)>> places;
        if constexpr (std::is_same_v<TypeParam, double>) {
            places = {[bad](double& x) { x = bad; }};
        } else {
            places = {[bad](Complex128& z) { z.real = bad; }, [bad](Complex128& z) { z.imag = bad; }};
        }
        for (const auto& place : places) {
            std::vector<TypeParam> a(9, TypeParam(1.0));
            place(a[5]);
            for (const SVDMethod method : kMethods)
                expect_refused("linalg::svd", "(1, 2)", [&] { (void)linalg::svd(a, 3, 3, method); });
            expect_refused("linalg::qr", "(1, 2)", [&] { (void)linalg::qr(a, 3, 3); });
            for (const Validation policy : {Validation::Throw, Validation::Warn, Validation::Ignore})
                expect_refused("linalg::eigh", "(1, 2)",
                               [&] { (void)linalg::eigh(a, 3, {policy}); });
        }
    }
}

TYPED_TEST(V11330Linalg, EighAppliesTheValidationOptions) {
    // Hermitian except for one entry above the diagonal.
    std::mt19937_64 rng(kSeed);
    const auto good = random_hermitian<TypeParam>(3, rng);
    auto bad = good;
    bad[1] = bad[1] + TypeParam(1e-6);

    expect_refused("linalg::eigh", "not Hermitian", [&] { (void)linalg::eigh(bad, 3); });
    for (const Validation policy : {Validation::Throw, Validation::Warn, Validation::Ignore})
        expect_refused("linalg::eigh", "no repair", [&] {
            (void)linalg::eigh(bad, 3, {policy, DEFAULT_PHYSICAL_ATOL, Repair::Attempt});
        });

    // What was accepted is the lower triangle, which is that of `good`.
    const auto expected = linalg::eigh(good, 3);
    EXPECT_EQ(linalg::eigh(bad, 3, {Validation::Throw, 1e-5}).values, expected.values);
    EXPECT_EQ(linalg::eigh(bad, 3, {Validation::Ignore}).values, expected.values);

    std::vector<std::string> warnings;
    set_warning_handler([&](const std::string& m) { warnings.push_back(m); });
    const auto warned = linalg::eigh(bad, 3, {Validation::Warn});
    set_warning_handler({});
    EXPECT_EQ(warned.values, expected.values);
    ASSERT_EQ(warnings.size(), 1u);
    EXPECT_NE(warnings[0].find("not Hermitian"), std::string::npos) << warnings[0];
}

// The same rule on the diagonal, which only a complex matrix can break.
TEST(V11330LinalgComplex, EighRefusesAnImaginaryDiagonal) {
    std::mt19937_64 rng(kSeed);
    const auto good = random_hermitian<Complex128>(3, rng);
    auto bad = good;
    bad[4].imag = 0.25;
    expect_refused("linalg::eigh", "not Hermitian", [&] { (void)linalg::eigh(bad, 3); });
    const auto f = linalg::eigh(bad, 3, {Validation::Ignore});
    const auto expected = linalg::eigh(good, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(f.values[i], expected.values[i], bound(3, 3) * frobenius(good));
}

// Half the singular values are 1 and half are 0. EigenBDC misses its bound on a few
// such matrices, which ones depending on the build, and the other kernels on none.
// Whether or not one fails here, the three settings have to agree about it.
TEST(V11330LinalgComplex, ARankDeficientMatrixIsFactorisedOrRepaired) {
    constexpr int n = 64;
    int repaired = 0;
    for (std::uint64_t seed = 1; seed <= 100; ++seed) {
        const auto left = QuantumInfo::random_unitary(6, seed).data;
        const auto right = QuantumInfo::random_unitary(6, seed + 999).data;
        std::vector<Complex128> a(n * n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                Cplx sum = 0.0;
                for (int k = 0; k < n / 2; ++k)
                    sum += value(left[i * n + k]) * value(right[k * n + j]);
                a[i * n + j] = Complex128(sum.real(), sum.imag());
            }
        const double allowed = bound(n, n) * frobenius(a);
        for (const SVDMethod method : {SVDMethod::BDC, SVDMethod::EigenBDC}) {
            const WarningCount retries("retrying with SVDMethod::Jacobi");
            const auto fixed = linalg::svd(a, n, n, method);
            const bool failed = fixed.method != method;
            repaired += failed;
            EXPECT_TRUE(fixed.verified);
            EXPECT_LE(residual(a, n, n, fixed.U, fixed.S, fixed.V), allowed) << seed;
            EXPECT_EQ(retries.count(), failed ? 1 : 0) << seed;
            EXPECT_TRUE(!failed || (method == SVDMethod::EigenBDC &&
                                    fixed.method == SVDMethod::Jacobi)) << seed;

            const auto kept = linalg::svd(a, n, n, method, {SvdRejection::Ignore});
            EXPECT_EQ(kept.method, method);
            EXPECT_EQ(kept.verified, !failed) << seed;
            EXPECT_EQ(residual(a, n, n, kept.U, kept.S, kept.V) > allowed, failed) << seed;
            if (failed) {
                EXPECT_THROW((void)linalg::svd(a, n, n, method, {SvdRejection::Throw}),
                             RuntimeFailure);
                // The squares of these entries overflow. A check that let them would
                // compare infinities and accept anything.
                auto large = a;
                for (auto& z : large)
                    z = Complex128(std::ldexp(z.real, 600), std::ldexp(z.imag, 600));
                EXPECT_FALSE(linalg::svd(large, n, n, method, {SvdRejection::Ignore}).verified);
            }
        }
    }
    RecordProperty("repaired", repaired);
}

namespace {

// Factorises twice with `method` and `options` and exits with the number of notes.
[[noreturn]] void exit_with_notes(SVDMethod method, const linalg::SvdOptions& options) {
    int notes = 0;
    set_warning_handler([&notes](const std::string& m) {
        if (m.rfind("note: ", 0) == 0 && m.find("linalg::svd") != std::string::npos &&
            m.find("[repeated ") == std::string::npos)
            ++notes;
    });
    for (int i = 0; i < 2; ++i) (void)linalg::svd(std::vector<double>{1, 2, 3, 4}, 2, 2, method, options);
    flush_warnings();
    set_warning_handler(nullptr);
    std::exit(10 + notes);
}

}  // namespace

// As the MPS layers do: once per process, for a kernel or a setting that is not the
// default.
TEST(V11330LinalgNotes, WhatIsNotTheDefaultIsNotedOnce) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(exit_with_notes(SVDMethod::BDC, {}), ::testing::ExitedWithCode(10), "");
    EXPECT_EXIT(exit_with_notes(SVDMethod::Jacobi, {}), ::testing::ExitedWithCode(11), "");
    EXPECT_EXIT(exit_with_notes(SVDMethod::EigenBDC, {}), ::testing::ExitedWithCode(11), "");
    EXPECT_EXIT(exit_with_notes(SVDMethod::BDC, {SvdRejection::Throw}),
                ::testing::ExitedWithCode(11), "");
    // Ignore has no note of its own; Silent keeps its one.
    EXPECT_EXIT(exit_with_notes(SVDMethod::BDC, {SvdRejection::Ignore}),
                ::testing::ExitedWithCode(10), "");
    EXPECT_EXIT(exit_with_notes(SVDMethod::BDC, {SvdRejection::Ignore, SvdReport::Silent}),
                ::testing::ExitedWithCode(11), "");
}
