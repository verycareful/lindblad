// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.1 - what the V11331 suites share: matrices in long double, and the number
// of seeds a sweep runs.

#pragma once

#include "lindblad/constants.hpp"
#include "lindblad/gate_analysis.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace v11331 {

inline constexpr double kEps = std::numeric_limits<double>::epsilon();

// =============================================================================
// Sweeps
// =============================================================================

inline constexpr const char* kSweepSeeds = "LINDBLAD_SWEEP_SEEDS";

// The number of seeds a sweep runs: `regular`, unless the environment asks for
// another number. A value that is not a positive integer throws, since a sweep of
// no seeds would pass without testing anything.
inline int sweep_seeds(int regular) {
    const char* const set = std::getenv(kSweepSeeds);
    if (set == nullptr) return regular;
    const std::string text = set;
    int seeds = 0;
    const char* const end = text.data() + text.size();
    const auto [stop, error] = std::from_chars(text.data(), end, seeds);
    if (error != std::errc{} || stop != end || seeds < 1)
        throw std::invalid_argument(std::string(kSweepSeeds) +
                                    " must be a positive integer, got '" + text + "'");
    return seeds;
}

// =============================================================================
// Gates in long double
// =============================================================================

// The gates are built and the results checked in long double, so that what is
// measured is the rounding of the library and not that of the test.
using Real = long double;
struct Cx {
    Real re = 0, im = 0;
};
inline Cx operator+(Cx a, Cx b) { return {a.re + b.re, a.im + b.im}; }
inline Cx operator-(Cx a, Cx b) { return {a.re - b.re, a.im - b.im}; }
inline Cx operator*(Cx a, Cx b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
inline Cx conj(Cx a) { return {a.re, -a.im}; }
inline Real size(Cx a) { return std::sqrt(a.re * a.re + a.im * a.im); }
inline Cx unit(Real t) { return {std::cos(t), std::sin(t)}; }

using Matrix = std::vector<Cx>;  // n x n, row-major

inline int side(const Matrix& m) {
    return static_cast<int>(std::lround(std::sqrt(static_cast<double>(m.size()))));
}

inline Matrix mul(const Matrix& x, const Matrix& y) {
    const int n = side(x);
    Matrix out(x.size());
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k)
                out[i * n + j] = out[i * n + j] + x[i * n + k] * y[k * n + j];
    return out;
}

// high on qubit 1, low on qubit 0
inline Matrix kron(const Matrix& high, const Matrix& low) {
    Matrix out(16);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out[i * 4 + j] = high[(i / 2) * 2 + j / 2] * low[(i % 2) * 2 + j % 2];
    return out;
}

inline const Matrix kI = {{1}, {0}, {0}, {1}};
inline const Matrix kX = {{0}, {1}, {1}, {0}};
inline const Matrix kY = {{0}, {0, -1}, {0, 1}, {0}};
inline const Matrix kZ = {{1}, {0}, {0}, {-1}};

// exp(-i(kx·XX + ky·YY + kz·ZZ)), as the product of its three commuting factors.
inline Matrix interaction(const std::array<double, 3>& k) {
    const Matrix paulis[] = {kX, kY, kZ};
    Matrix out = kron(kI, kI);
    for (int p = 0; p < 3; ++p) {
        Matrix factor = kron(paulis[p], paulis[p]);
        const Real c = std::cos(static_cast<Real>(k[p]));
        const Real s = std::sin(static_cast<Real>(k[p]));
        for (Cx& z : factor) z = Cx{0, -s} * z;
        for (int i = 0; i < 4; ++i) factor[i * 5] = factor[i * 5] + Cx{c, 0};
        out = mul(out, factor);
    }
    return out;
}

inline double next_unit(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * (kEps / 2.0);
}

// Haar, by Gram-Schmidt run twice on Gaussian columns.
inline Matrix haar(int n, std::mt19937_64& rng) {
    Matrix m(static_cast<std::size_t>(n) * n);
    for (Cx& z : m) {
        const Real r = std::sqrt(-2.0 * std::log(1.0 - next_unit(rng)));
        const Cx direction = unit(lindblad::TWO_PI * next_unit(rng));
        z = {r * direction.re, r * direction.im};
    }
    for (int j = 0; j < n; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                Cx dot;
                for (int i = 0; i < n; ++i) dot = dot + conj(m[i * n + p]) * m[i * n + j];
                for (int i = 0; i < n; ++i)
                    m[i * n + j] = m[i * n + j] - dot * m[i * n + p];
            }
        }
        Real norm = 0;
        for (int i = 0; i < n; ++i) {
            const Real s = size(m[i * n + j]);
            norm += s * s;
        }
        for (int i = 0; i < n; ++i) {
            m[i * n + j].re /= std::sqrt(norm);
            m[i * n + j].im /= std::sqrt(norm);
        }
    }
    return m;
}

inline Matrix random_local(std::mt19937_64& rng) {
    const Matrix high = haar(2, rng);
    return kron(high, haar(2, rng));
}

inline lindblad::Operator to_operator(const Matrix& m) {
    std::vector<lindblad::Complex128> data;
    for (const Cx& z : m)
        data.emplace_back(static_cast<double>(z.re), static_cast<double>(z.im));
    const auto rows = static_cast<unsigned>(side(m));
    return lindblad::Operator(std::move(data), std::countr_zero(rows));
}

template <typename Entries>
inline Matrix to_matrix(const Entries& data) {
    Matrix m;
    for (const lindblad::Complex128& z : data) m.push_back({z.real, z.imag});
    return m;
}

inline Matrix rebuild(const lindblad::KakDecomposition& d) {
    Matrix out = mul(kron(to_matrix(d.V1), to_matrix(d.V0)),
                     mul(interaction({d.k.kx, d.k.ky, d.k.kz}),
                         kron(to_matrix(d.W1), to_matrix(d.W0))));
    for (Cx& z : out) z = unit(d.phase) * z;
    return out;
}

inline double worst_difference(const Matrix& x, const Matrix& y) {
    Real worst = 0;
    for (std::size_t i = 0; i < x.size(); ++i) worst = std::max(worst, size(x[i] - y[i]));
    return static_cast<double>(worst);
}

// max |M†M - I|
inline double deviation(const Matrix& m) {
    const int n = side(m);
    Real worst = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            Cx sum{i == j ? Real(-1) : Real(0), 0};
            for (int k = 0; k < n; ++k) sum = sum + conj(m[k * n + i]) * m[k * n + j];
            worst = std::max(worst, size(sum));
        }
    }
    return static_cast<double>(worst);
}

// =============================================================================
// Points of the Weyl chamber
// =============================================================================

// The chamber is the tetrahedron on these four points. A point of the face,
// edge or vertex spanned by a subset is their mean by unequal weights.
inline constexpr std::array<std::array<double, 3>, 4> kVertices = {{
    {0.0, 0.0, 0.0},
    {lindblad::PI_4, 0.0, 0.0},
    {lindblad::PI_4, lindblad::PI_4, lindblad::PI_4},
    {lindblad::PI_4, lindblad::PI_4, -lindblad::PI_4}}};
inline constexpr std::array<double, 4> kWeights = {5.0, 4.0, 3.0, 2.0};
inline constexpr int kInterior = 0b1111;  // the subset of all four

inline std::array<double, 3> chamber_point(int subset) {
    std::array<double, 3> sum{};
    double total = 0.0;
    for (int v = 0; v < 4; ++v) {
        if (!((subset >> v) & 1)) continue;
        total += kWeights[v];
        for (int i = 0; i < 3; ++i) sum[i] += kWeights[v] * kVertices[v][i];
    }
    for (double& x : sum) x /= total;
    return sum;
}

struct WallGate {
    std::array<double, 3> point;  // may lie just outside the chamber
    lindblad::Operator op;
    std::string name;
};

// For every subset of the vertices, a gate at each distance 1e-16, 1e-15, ..., 1e-6
// from its point, in a random direction, between random local gates and with a
// random phase.
inline std::vector<WallGate> gates_near_the_walls(std::uint64_t seed) {
    constexpr int kNearest = -16, kFarthest = -6;  // powers of ten
    std::mt19937_64 rng(seed);
    std::vector<WallGate> out;
    for (int subset = 1; subset <= kInterior; ++subset) {
        for (int power = kNearest; power <= kFarthest; ++power) {
            std::array<double, 3> direction;
            double norm = 0.0;
            for (double& x : direction) {
                x = 2.0 * next_unit(rng) - 1.0;
                norm = std::hypot(norm, x);
            }
            std::array<double, 3> k = chamber_point(subset);
            for (int i = 0; i < 3; ++i)
                k[i] += std::pow(10.0, power) * direction[i] / norm;
            const Matrix before = random_local(rng), after = random_local(rng);
            Matrix gate = mul(after, mul(interaction(k), before));
            const Cx phase = unit(lindblad::TWO_PI * next_unit(rng));
            for (Cx& z : gate) z = phase * z;
            out.push_back({k, to_operator(gate),
                           "seed " + std::to_string(seed) + ", vertices " +
                               std::to_string(subset) + ", distance 1e" +
                               std::to_string(power)});
        }
    }
    return out;
}

}  // namespace v11331
