// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - the joint diagonalisation of two commuting matrices of any size: real
// symmetric ones, and Hermitian ones that are self-dual.

#include <gtest/gtest.h>

#include "../src/quantum_info/joint_diagonalise.hpp"
#include "lindblad/constants.hpp"
#include "v11331_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using v11331::Cx;
using v11331::kEps;
using v11331::Matrix;
using v11331::Real;

namespace {

constexpr std::uint64_t kSeed = 0x5EED1340ULL;

// =============================================================================
// Matrices with a known spectrum
// =============================================================================

// n x n with orthonormal real columns, by Gram-Schmidt run twice.
Matrix random_orthogonal(int n, std::mt19937_64& rng) {
    Matrix q(static_cast<std::size_t>(n) * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) q[i * n + j].re = 2.0 * v11331::next_unit(rng) - 1.0;
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                Real dot = 0;
                for (int i = 0; i < n; ++i) dot += q[i * n + p].re * q[i * n + j].re;
                for (int i = 0; i < n; ++i) q[i * n + j].re -= dot * q[i * n + p].re;
            }
        }
        Real norm = 0;
        for (int i = 0; i < n; ++i) norm += q[i * n + j].re * q[i * n + j].re;
        for (int i = 0; i < n; ++i) q[i * n + j].re /= std::sqrt(norm);
    }
    return q;
}

// Column j + m of a symplectic matrix is J times the conjugate of column j.
void set_partner(Matrix& q, int m, int j) {
    const int n = 2 * m;
    for (int i = 0; i < m; ++i) {
        const Cx low = conj(q[(i + m) * n + j]);
        q[i * n + j + m] = {-low.re, -low.im};
        q[(i + m) * n + j + m] = conj(q[i * n + j]);
    }
}

// 2m x 2m, unitary and symplectic.
Matrix random_symplectic(int m, std::mt19937_64& rng) {
    const int n = 2 * m;
    Matrix q(static_cast<std::size_t>(n) * n);
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n; ++i)
            q[i * n + j] = {2.0 * v11331::next_unit(rng) - 1.0,
                            2.0 * v11331::next_unit(rng) - 1.0};
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < n; ++p) {
                if (p % m >= j) continue;
                Cx dot;
                for (int i = 0; i < n; ++i) dot = dot + conj(q[i * n + p]) * q[i * n + j];
                for (int i = 0; i < n; ++i) q[i * n + j] = q[i * n + j] - dot * q[i * n + p];
            }
        }
        Real norm = 0;
        for (int i = 0; i < n; ++i) {
            const Real s = v11331::size(q[i * n + j]);
            norm += s * s;
        }
        for (int i = 0; i < n; ++i) {
            q[i * n + j].re /= std::sqrt(norm);
            q[i * n + j].im /= std::sqrt(norm);
        }
        set_partner(q, m, j);
    }
    return q;
}

// The two Hermitian parts of Q·diag(e^(i·phase))·Q†.
struct Parts {
    Matrix cosine, sine;
};
Parts parts_of(const Matrix& q, const std::vector<double>& phases) {
    const int n = v11331::side(q);
    Parts out{Matrix(q.size()), Matrix(q.size())};
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                const Cx w = q[i * n + k] * conj(q[j * n + k]);
                const Real t = phases[static_cast<std::size_t>(k) % phases.size()];
                out.cosine[i * n + j] = out.cosine[i * n + j] + Cx{std::cos(t), 0} * w;
                out.sine[i * n + j] = out.sine[i * n + j] + Cx{std::sin(t), 0} * w;
            }
        }
    }
    return out;
}

struct Spectrum {
    std::string name;
    std::vector<double> phases;
};

// Random phases; one phase for all; three phases, each repeated and then spread by a
// gap from below rounding to well above it.
std::vector<Spectrum> spectra(int count, std::mt19937_64& rng) {
    const auto draw = [&] { return TWO_PI * v11331::next_unit(rng) - PI; };
    std::vector<Spectrum> out(2);
    out[0].name = "random";
    out[1].name = "one phase";
    const double common = draw();
    for (int k = 0; k < count; ++k) {
        out[0].phases.push_back(draw());
        out[1].phases.push_back(common);
    }
    const double centres[] = {draw(), draw(), PI_2};
    for (const double gap : {0.0, 1e-15, 1e-13, 1e-11, 1e-9, 1e-7, 1e-5}) {
        Spectrum s{"three phases, gap " + ::testing::PrintToString(gap), {}};
        for (int k = 0; k < count; ++k)
            s.phases.push_back(centres[k % 3] + gap * (2.0 * v11331::next_unit(rng) - 1.0));
        out.push_back(s);
    }
    return out;
}

// =============================================================================
// The two functions, on long double matrices
// =============================================================================

Matrix diagonalise_real(const Parts& s) {
    const int n = v11331::side(s.cosine);
    std::vector<double> a, b, o(s.cosine.size());
    for (const Cx& z : s.cosine) a.push_back(static_cast<double>(z.re));
    for (const Cx& z : s.sine) b.push_back(static_cast<double>(z.re));
    detail::joint_diagonalise(a.data(), b.data(), n, o.data());
    Matrix out;
    for (const double x : o) out.push_back({x, 0});
    return out;
}

Matrix diagonalise_selfdual(const Parts& s) {
    const int n = v11331::side(s.cosine);
    const auto narrow = [](const Matrix& m) {
        std::vector<Complex128> out;
        for (const Cx& z : m)
            out.emplace_back(static_cast<double>(z.re), static_cast<double>(z.im));
        return out;
    };
    const auto a = narrow(s.cosine), b = narrow(s.sine);
    std::vector<Complex128> q(a.size());
    detail::joint_diagonalise_selfdual(a.data(), b.data(), n / 2, q.data());
    return v11331::to_matrix(q);
}

Matrix adjoint(const Matrix& m) {
    const int n = v11331::side(m);
    Matrix out(m.size());
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) out[i * n + j] = conj(m[j * n + i]);
    return out;
}

double worst_off_diagonal(const Matrix& m) {
    const int n = v11331::side(m);
    Real worst = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (i != j) worst = std::max(worst, v11331::size(m[i * n + j]));
    return static_cast<double>(worst);
}

// Both parts are diagonal in the columns of q, q is unitary, and the diagonals hold
// the phases that were put in.
void expect_diagonal(const Parts& s, const Matrix& q, const std::vector<double>& phases,
                     const std::string& label) {
    const int n = v11331::side(q);
    const double bound = 64.0 * n * kEps;
    EXPECT_LE(v11331::deviation(q), bound) << label;
    const Matrix a = v11331::mul(adjoint(q), v11331::mul(s.cosine, q));
    const Matrix b = v11331::mul(adjoint(q), v11331::mul(s.sine, q));
    EXPECT_LE(worst_off_diagonal(a), bound) << label;
    EXPECT_LE(worst_off_diagonal(b), bound) << label;
    // Each phase that was put in is on the diagonal: as many entries near it as there
    // are phases near it.
    for (const double t : phases) {
        constexpr double kNear = 1e-4;
        int want = 0, got = 0;
        for (int k = 0; k < n; ++k) {
            const Real p = phases[static_cast<std::size_t>(k) % phases.size()];
            want += std::hypot(std::cos(p) - std::cos(Real(t)),
                               std::sin(p) - std::sin(Real(t))) < kNear;
            got += std::hypot(a[k * n + k].re - std::cos(Real(t)),
                              b[k * n + k].re - std::sin(Real(t))) < kNear;
        }
        EXPECT_EQ(got, want) << label << ", phase " << t;
    }
}

// max |QᵀJQ - J|
double symplectic_error(const Matrix& q) {
    const int n = v11331::side(q), m = n / 2;
    Real worst = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            Cx sum{(i == j + m ? Real(-1) : Real(0)) + (j == i + m ? Real(1) : Real(0)), 0};
            for (int k = 0; k < m; ++k)
                sum = sum + q[(k + m) * n + i] * q[k * n + j] - q[k * n + i] * q[(k + m) * n + j];
            worst = std::max(worst, v11331::size(sum));
        }
    }
    return static_cast<double>(worst);
}

// The blocks are [[P, R], [-conj(R), conj(P)]], to the bit.
bool has_exact_blocks(const Matrix& q) {
    Matrix partnered = q;
    const int n = v11331::side(q);
    for (int j = 0; j < n / 2; ++j) set_partner(partnered, n / 2, j);
    for (std::size_t i = 0; i < q.size(); ++i)
        if (q[i].re != partnered[i].re || q[i].im != partnered[i].im) return false;
    return true;
}

}  // namespace

TEST(V11340JointDiagonalise, RealSymmetricOfAnySize) {
    std::mt19937_64 rng(kSeed);
    for (const int n : {1, 2, 3, 4, 5, 8, 16, 32}) {
        const int trials = n < 16 ? 10 : 2;
        for (int trial = 0; trial < trials; ++trial) {
            for (const Spectrum& t : spectra(n, rng)) {
                const Parts s = parts_of(random_orthogonal(n, rng), t.phases);
                expect_diagonal(s, diagonalise_real(s), t.phases,
                                t.name + ", n = " + std::to_string(n));
            }
        }
    }
}

TEST(V11340JointDiagonalise, SelfDualOfAnySize) {
    std::mt19937_64 rng(kSeed);
    for (const int m : {1, 2, 3, 4, 8, 16}) {
        const int trials = m < 8 ? 10 : 2;
        for (int trial = 0; trial < trials; ++trial) {
            for (const Spectrum& t : spectra(m, rng)) {
                const std::string label = t.name + ", m = " + std::to_string(m);
                const Parts s = parts_of(random_symplectic(m, rng), t.phases);
                const Matrix q = diagonalise_selfdual(s);
                expect_diagonal(s, q, t.phases, label);
                EXPECT_LE(symplectic_error(q), 128.0 * m * kEps) << label;
                EXPECT_TRUE(has_exact_blocks(q)) << label;
            }
        }
    }
}

// Every diagonal entry is the same number, so no pair has a difference to choose its
// rotation by, and in the self-dual case the first quaternion parts are not real.
TEST(V11340JointDiagonalise, EqualDiagonalEntriesAreRotated) {
    constexpr int kSide = 8;
    // The Walsh basis: every entry has the same size.
    Matrix walsh(kSide * kSide);
    for (unsigned i = 0; i < kSide; ++i)
        for (unsigned j = 0; j < kSide; ++j)
            walsh[i * kSide + j].re = (std::popcount(i & j) % 2 ? -1 : 1) / std::sqrt(Real(kSide));
    const std::vector<double> phases = {-0.4, 0.3, 1.1, 2.3, -0.4, -2.9, 1.7, 0.9};
    const Parts real = parts_of(walsh, phases);
    expect_diagonal(real, diagonalise_real(real), phases, "real");

    // Row i of a symplectic matrix may be multiplied by a unit quaternion.
    Matrix q(4 * kSide * kSide);
    for (int i = 0; i < kSide; ++i) {
        const Cx u = Cx{std::cos(Real(0.7) * i), 0} * v11331::unit(Real(1.3) * i);
        const Cx w = Cx{std::sin(Real(0.7) * i), 0} * v11331::unit(Real(0.4) * i);
        for (int j = 0; j < kSide; ++j) {
            q[i * 2 * kSide + j] = u * walsh[i * kSide + j];
            q[(i + kSide) * 2 * kSide + j] = w * walsh[i * kSide + j];
        }
    }
    for (int j = 0; j < kSide; ++j) set_partner(q, kSide, j);
    const Parts dual = parts_of(q, phases);
    expect_diagonal(dual, diagonalise_selfdual(dual), phases, "self-dual");
}

// Matrices that commute only to 1e-12 have no exact common basis. The call still ends,
// with an off-diagonal part of the size of the noise and a basis that is unitary to
// rounding.
TEST(V11340JointDiagonalise, NoiseStillEnds) {
    constexpr double kNoise = 1e-12;
    constexpr int kSide = 8;
    std::mt19937_64 rng(kSeed);
    for (int trial = 0; trial < 20; ++trial) {
        for (const Spectrum& t : spectra(kSide, rng)) {
            Parts real = parts_of(random_orthogonal(kSide, rng), t.phases);
            Parts dual = parts_of(random_symplectic(kSide, rng), t.phases);
            for (Matrix* m : {&real.cosine, &real.sine, &dual.cosine, &dual.sine})
                for (Cx& z : *m) z.re += kNoise * (2.0 * v11331::next_unit(rng) - 1.0);
            for (const auto& [s, q] : {std::pair{real, diagonalise_real(real)},
                                       std::pair{dual, diagonalise_selfdual(dual)}}) {
                const int n = v11331::side(q);
                EXPECT_LE(v11331::deviation(q), 64.0 * n * kEps) << t.name;
                for (const Matrix& m : {s.cosine, s.sine})
                    EXPECT_LE(worst_off_diagonal(v11331::mul(adjoint(q), v11331::mul(m, q))),
                              10.0 * n * kNoise)
                        << t.name;
            }
        }
    }
}

// A part that breaks the symmetry is dropped, however large: what is diagonalised is
// the matrix without it.
TEST(V11340JointDiagonalise, ThePartWithoutTheSymmetryIsAveragedAway) {
    constexpr int kSide = 4;
    constexpr double kPart = 0.25;
    std::mt19937_64 rng(kSeed);
    const std::vector<double> phases = {-2.0, -0.4, 0.9, 2.3};

    const Parts real = parts_of(random_orthogonal(kSide, rng), phases);
    Parts skewed = real;
    for (Matrix* m : {&skewed.cosine, &skewed.sine})
        for (int i = 0; i < kSide; ++i)
            for (int j = 0; j < i; ++j) {
                (*m)[i * kSide + j].re += kPart;
                (*m)[j * kSide + i].re -= kPart;
            }
    expect_diagonal(real, diagonalise_real(skewed), phases, "real");

    // For a real diagonal D, diag(D, -D) is Hermitian and not self-dual, and
    // i·diag(D, -D) belongs to a quaternion matrix that is not Hermitian. A multiple of the identity would leave the
    // eigenvectors alone, so the entries of D differ.
    const Parts dual = parts_of(random_symplectic(kSide, rng), phases);
    for (const Cx& part : {Cx{kPart, 0}, Cx{0, kPart}}) {
        Parts broken = dual;
        for (Matrix* m : {&broken.cosine, &broken.sine})
            for (int i = 0; i < 2 * kSide; ++i) {
                const Real sign = i >= kSide ? -1 : 1;
                Cx& z = (*m)[i * 2 * kSide + i];
                z = z + Cx{sign * (i % kSide), 0} * part;
            }
        expect_diagonal(dual, diagonalise_selfdual(broken), phases, "self-dual");
    }
}
