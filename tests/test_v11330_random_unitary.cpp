// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.0 - random gates: Haar on the register, and Haar on each qubit.

#include <gtest/gtest.h>

#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace lindblad;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kCoordinateBound = 1024.0 * kEps;  // of weyl_coordinates
using Real = long double;

// max |U†U - I|
double deviation(const Operator& op) {
    const std::size_t rows = std::size_t{1} << op.n_qubits;
    Real worst = 0;
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < rows; ++j) {
            Real re = i == j ? -1 : 0, im = 0;
            for (std::size_t k = 0; k < rows; ++k) {
                const Complex128 a = op.data[k * rows + i], b = op.data[k * rows + j];
                re += static_cast<Real>(a.real) * b.real + static_cast<Real>(a.imag) * b.imag;
                im += static_cast<Real>(a.real) * b.imag - static_cast<Real>(a.imag) * b.real;
            }
            worst = std::max(worst, std::sqrt(re * re + im * im));
        }
    }
    return static_cast<double>(worst);
}

bool same_bits(const Operator& a, const Operator& b) {
    return a.data.size() == b.data.size() &&
           std::memcmp(a.data.data(), b.data.data(), a.data.size() * sizeof(Complex128)) == 0;
}

using Draw = Operator (*)(int, std::uint64_t);
constexpr Draw kDraws[] = {&QuantumInfo::random_unitary, &QuantumInfo::random_local_unitary};

struct Mean {
    double sum = 0.0, squares = 0.0;
    int count = 0;
    void add(double x) {
        sum += x;
        squares += x * x;
        ++count;
    }
    double value() const { return sum / count; }
    double standard_error() const {
        return std::sqrt((squares / count - value() * value()) / count);
    }
};

// Within five standard errors, taken from the sample itself.
void expect_mean(const Mean& mean, double want, const std::string& what) {
    EXPECT_LE(std::abs(mean.value() - want), 5.0 * mean.standard_error())
        << what << ": " << mean.value() << ", expected " << want;
}

}  // namespace

TEST(V11330RandomUnitary, IsUnitaryAndFollowsItsSeed) {
    for (const Draw draw : kDraws) {
        for (int n = 1; n <= 6; ++n) {
            const Operator one = draw(n, 1);
            EXPECT_EQ(one.n_qubits, n);
            ASSERT_EQ(one.data.size(), std::size_t{1} << (2 * n));
            EXPECT_LE(deviation(one), 64.0 * std::ldexp(kEps, n)) << n;
            EXPECT_TRUE(one.is_unitary()) << n;
            EXPECT_TRUE(same_bits(one, draw(n, 1))) << n;
            EXPECT_FALSE(same_bits(one, draw(n, 2))) << n;
            EXPECT_FALSE(same_bits(draw(n, 0), draw(n, 0))) << n;
        }
    }
}

// For a Haar unitary of side d: E U_ij = 0, E |U_ij|² = 1/d and
// E |U_ij|⁴ = 2/(d(d + 1)), for every entry. The mean of a diagonal entry is what
// a QR without the phase of R gets wrong.
TEST(V11330RandomUnitary, LowMomentsAreHaar) {
    constexpr std::uint64_t kSamples = 20000;
    for (int n = 1; n <= 2; ++n) {
        const std::size_t d = std::size_t{1} << n;
        std::vector<Mean> re(d * d), im(d * d), second(d * d), fourth(d * d);
        for (std::uint64_t seed = 1; seed <= kSamples; ++seed) {
            const Operator u = QuantumInfo::random_unitary(n, seed);
            for (std::size_t i = 0; i < d * d; ++i) {
                const double p = u.data[i].real * u.data[i].real + u.data[i].imag * u.data[i].imag;
                re[i].add(u.data[i].real);
                im[i].add(u.data[i].imag);
                second[i].add(p);
                fourth[i].add(p * p);
            }
        }
        const double side = static_cast<double>(d);
        for (std::size_t i = 0; i < d * d; ++i) {
            const std::string at = std::to_string(n) + " qubits, entry " + std::to_string(i);
            expect_mean(re[i], 0.0, at + ", real part");
            expect_mean(im[i], 0.0, at + ", imaginary part");
            expect_mean(second[i], 1.0 / side, at + ", square");
            expect_mean(fourth[i], 2.0 / (side * (side + 1.0)), at + ", fourth power");
        }
    }
}

// Every one-qubit Pauli stays on its qubit, and the qubits get different gates.
// E U_a·U_b = 0 and E U_a·conj(U_b) = δ_ab/d for any two entries a and b: no entry
// says anything about the phase of another.
TEST(V11330RandomUnitary, EntriesAreUncorrelated) {
    constexpr std::uint64_t kSamples = 20000;
    constexpr std::size_t kEntries = 16;
    std::vector<Mean> plain_re(kEntries * kEntries), plain_im(plain_re), mixed_re(plain_re),
        mixed_im(plain_re);
    for (std::uint64_t seed = 1; seed <= kSamples; ++seed) {
        const Operator u = QuantumInfo::random_unitary(2, seed);
        for (std::size_t a = 0; a < kEntries; ++a) {
            for (std::size_t b = a; b < kEntries; ++b) {
                const Complex128 x = u.data[a], y = u.data[b];
                const std::size_t at = a * kEntries + b;
                plain_re[at].add(x.real * y.real - x.imag * y.imag);
                plain_im[at].add(x.real * y.imag + x.imag * y.real);
                mixed_re[at].add(x.real * y.real + x.imag * y.imag);
                mixed_im[at].add(x.imag * y.real - x.real * y.imag);
            }
        }
    }
    for (std::size_t a = 0; a < kEntries; ++a) {
        for (std::size_t b = a; b < kEntries; ++b) {
            const std::size_t at = a * kEntries + b;
            const std::string pair = std::to_string(a) + " and " + std::to_string(b);
            expect_mean(plain_re[at], 0.0, pair + ", product, real part");
            expect_mean(plain_im[at], 0.0, pair + ", product, imaginary part");
            expect_mean(mixed_re[at], a == b ? 0.25 : 0.0, pair + ", conjugated, real part");
            expect_mean(mixed_im[at], 0.0, pair + ", conjugated, imaginary part");
        }
    }
}

TEST(V11330RandomUnitary, ALocalDrawEntanglesNothing) {
    for (std::uint64_t seed = 1; seed <= 50; ++seed) {
        const auto k = QuantumInfo::weyl_coordinates(QuantumInfo::random_local_unitary(2, seed));
        EXPECT_NEAR(k.kx, 0.0, kCoordinateBound) << seed;
        EXPECT_NEAR(k.ky, 0.0, kCoordinateBound) << seed;
        EXPECT_NEAR(k.kz, 0.0, kCoordinateBound) << seed;
    }
    const int n = 3;
    const auto r = QuantumInfo::pauli_transfer_matrix(QuantumInfo::random_local_unitary(n, 7));
    const std::size_t strings = std::size_t{1} << (2 * n);
    std::vector<double> blocks[3];
    for (int q = 0; q < n; ++q) {
        const std::size_t weight = std::size_t{1} << (2 * q);
        for (std::size_t digit = 1; digit < 4; ++digit) {
            double kept = 0.0;
            for (std::size_t to = 1; to < 4; ++to) {
                const double x = r.data[to * weight * strings + digit * weight];
                blocks[q].push_back(x);
                kept += x * x;
            }
            EXPECT_NEAR(kept, 1.0, 1024.0 * kEps) << "qubit " << q << ", Pauli " << digit;
        }
    }
    // Far more than rounding: equal gates would differ by a few eps.
    const auto distance = [&blocks](int a, int b) {
        double worst = 0.0;
        for (std::size_t i = 0; i < blocks[a].size(); ++i)
            worst = std::max(worst, std::abs(blocks[a][i] - blocks[b][i]));
        return worst;
    };
    EXPECT_GT(distance(0, 1), 0.01);
    EXPECT_GT(distance(1, 2), 0.01);
    EXPECT_GT(distance(0, 2), 0.01);
}

TEST(V11330RandomUnitary, RefusesARegisterItCannotHold) {
    for (const Draw draw : kDraws) {
        for (const int n : {-1, 0, 28, 31, 32}) {
            EXPECT_THROW((void)draw(n, 1), InvalidArgument) << n;
        }
    }
}
