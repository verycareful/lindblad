// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.0 - decompositions of real and complex matrices: the real overloads of
// the backend, in both storage orders.

#include <gtest/gtest.h>

#include "lindblad/detail/eigen_backend.hpp"
#include "lindblad/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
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
