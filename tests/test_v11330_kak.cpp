// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.0 - the joint diagonalisation under the KAK decomposition, on the
// spectra where a method that groups nearly equal eigenvalues loses accuracy.

#include <gtest/gtest.h>

#include "../src/quantum_info/joint_diagonalise.hpp"
#include "lindblad/constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>

using namespace lindblad;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr std::uint64_t kSeed = 0x5EED1330ULL;
constexpr int kTrials = 50;

// The operands and the checks are computed in long double, so that what is
// measured is the rounding of the function and not that of the test.
using Real = long double;
using Mat4 = std::array<std::array<Real, 4>, 4>;

// Uniform in [-1, 1), from the engine's exactly specified output.
double next_symmetric(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * kEps - 1.0;
}

// A random orthogonal matrix, by Gram-Schmidt run twice.
Mat4 random_orthogonal(std::mt19937_64& rng) {
    Mat4 q;
    for (auto& row : q)
        for (auto& x : row) x = next_symmetric(rng);
    for (int j = 0; j < 4; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                Real dot = 0;
                for (int i = 0; i < 4; ++i) dot += q[i][p] * q[i][j];
                for (int i = 0; i < 4; ++i) q[i][j] -= dot * q[i][p];
            }
        }
        Real norm = 0;
        for (int i = 0; i < 4; ++i) norm += q[i][j] * q[i][j];
        for (int i = 0; i < 4; ++i) q[i][j] /= std::sqrt(norm);
    }
    return q;
}

struct Pair {
    std::array<double, 16> A, B;  // Re S and Im S, row-major
};

// S = Q diag(e^(it)) Qᵀ.
Pair symmetric_unitary(const Mat4& q, const std::array<double, 4>& t) {
    Pair s;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            Real re = 0, im = 0;
            for (int k = 0; k < 4; ++k) {
                re += q[i][k] * std::cos(static_cast<Real>(t[k])) * q[j][k];
                im += q[i][k] * std::sin(static_cast<Real>(t[k])) * q[j][k];
            }
            s.A[i * 4 + j] = static_cast<double>(re);
            s.B[i * 4 + j] = static_cast<double>(im);
        }
    }
    return s;
}

struct Outcome {
    Real worst_off_diagonal = 0;  // of OᵀAO and OᵀBO
    Real worst_overlap = 0;       // of OᵀO - I
    std::array<double, 4> phases{};  // ascending
};

Outcome diagonalise(const Pair& s) {
    std::array<double, 16> O;
    detail::joint_diagonalise_4x4(s.A.data(), s.B.data(), O.data());

    Outcome out;
    for (int p = 0; p < 4; ++p) {
        for (int q = 0; q < 4; ++q) {
            Real a = 0, b = 0, overlap = (p == q) ? -1 : 0;
            for (int i = 0; i < 4; ++i) {
                overlap += static_cast<Real>(O[i * 4 + p]) * O[i * 4 + q];
                for (int j = 0; j < 4; ++j) {
                    const Real w = static_cast<Real>(O[i * 4 + p]) * O[j * 4 + q];
                    a += w * s.A[i * 4 + j];
                    b += w * s.B[i * 4 + j];
                }
            }
            out.worst_overlap = std::max(out.worst_overlap, std::abs(overlap));
            if (p == q) {
                out.phases[p] = static_cast<double>(std::atan2(b, a));
            } else {
                out.worst_off_diagonal =
                    std::max({out.worst_off_diagonal, std::abs(a), std::abs(b)});
            }
        }
    }
    std::sort(out.phases.begin(), out.phases.end());
    return out;
}

// Two phases `gap` apart at `centre`, and two that are far from everything.
std::array<double, 4> phases_with_a_close_pair(double centre, double gap) {
    return {centre, centre - gap, -1.1, 2.3};
}

// ±π/2 is where Re S cannot separate the close pair: the cosine's slope is 1
// there and the sine's is 0, and at 0 the two trade places.
const double kCentres[] = {0.0, 0.7, PI_2, -PI_2};
const double kGaps[] = {0.0, 1e-15, 1e-12, 8e-10, 1e-8, 1e-5};

std::string label(double centre, double gap, int trial) {
    return "centre " + std::to_string(centre) + ", gap " +
           ::testing::PrintToString(gap) + ", trial " + std::to_string(trial);
}

}  // namespace

TEST(V11330JointDiagonalise, NearlyEqualPhasesNearHalfPi) {
    constexpr double kBound = 64.0 * kEps;
    std::mt19937_64 rng(kSeed);
    for (const double centre : kCentres) {
        for (const double gap : kGaps) {
            auto expected = phases_with_a_close_pair(centre, gap);
            for (int trial = 0; trial < kTrials; ++trial) {
                const Outcome got =
                    diagonalise(symmetric_unitary(random_orthogonal(rng), expected));
                auto sorted = expected;
                std::sort(sorted.begin(), sorted.end());
                Real worst_phase = 0;
                for (int k = 0; k < 4; ++k)
                    worst_phase = std::max(
                        worst_phase, std::abs(static_cast<Real>(got.phases[k]) - sorted[k]));
                ASSERT_LE(worst_phase, kBound) << label(centre, gap, trial);
                ASSERT_LE(got.worst_off_diagonal, kBound) << label(centre, gap, trial);
                ASSERT_LE(got.worst_overlap, kBound) << label(centre, gap, trial);
            }
        }
    }
}

// In this basis every diagonal entry of S is the same number, so no pair (p, q)
// has a difference to choose its rotation by: each needs the full π/4. CX, CRX
// and RZX give such an S; a random basis never does.
TEST(V11330JointDiagonalise, EqualDiagonalEntriesAreRotated) {
    constexpr double kBound = 64.0 * kEps;
    constexpr Real h = 0.5L;
    const Mat4 q = {{{h, h, h, h}, {h, -h, h, -h}, {h, h, -h, -h}, {h, -h, -h, h}}};
    for (const auto& phases : {std::array<double, 4>{-0.4, 0.3, 1.1, 2.3},
                               std::array<double, 4>{-PI_2, -PI_2, PI_2, PI_2},
                               std::array<double, 4>{0.0, 0.0, 0.7, 0.7}}) {
        const Outcome got = diagonalise(symmetric_unitary(q, phases));
        for (int k = 0; k < 4; ++k)
            EXPECT_NEAR(got.phases[k], phases[k], kBound) << "phase " << k;
        EXPECT_LE(got.worst_off_diagonal, kBound);
        EXPECT_LE(got.worst_overlap, kBound);
    }
}

// Re S and Im S that commute only to 1e-12 have no exact common basis, so the
// rotations never reach rounding: the call still ends, with an off-diagonal
// part of the size of the noise and an O that is orthogonal to rounding.
TEST(V11330JointDiagonalise, NoiseAtTheToleranceStillEnds) {
    constexpr double kNoise = 1e-12;
    constexpr double kBound = 1e-11;
    std::mt19937_64 rng(kSeed);
    for (const double centre : kCentres) {
        for (const double gap : kGaps) {
            for (int trial = 0; trial < kTrials; ++trial) {
                Pair s = symmetric_unitary(random_orthogonal(rng),
                                           phases_with_a_close_pair(centre, gap));
                for (auto* m : {&s.A, &s.B}) {
                    for (int i = 0; i < 4; ++i) {
                        for (int j = i; j < 4; ++j) {
                            const double e = kNoise * next_symmetric(rng);
                            (*m)[i * 4 + j] += e;
                            if (i != j) (*m)[j * 4 + i] += e;
                        }
                    }
                }
                const Outcome got = diagonalise(s);
                ASSERT_LE(got.worst_off_diagonal, kBound) << label(centre, gap, trial);
                ASSERT_LE(got.worst_overlap, 64.0 * kEps) << label(centre, gap, trial);
            }
        }
    }
}
