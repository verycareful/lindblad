// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - integer combinations of angles modulo 2π.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "../src/quantum_info/phase_system.hpp"
#include "../src/quantum_info/turns.hpp"
#include "v11331_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

using lindblad::PI;
using lindblad::TWO_PI;
using lindblad::detail::PhaseSystem;
using Row = PhaseSystem::Row;

namespace {

constexpr const char* kName = "the caller";

double value(const Row& c, const std::vector<double>& y) {
    double sum = 0.0;
    for (std::size_t j = 0; j < c.size(); ++j) sum += static_cast<double>(c[j]) * y[j];
    return sum;
}

double off_by(double x, double y) { return std::abs(std::remainder(x - y, TWO_PI)); }

// The rows (bits of x, 1) of the amplitudes of n qubits, shuffled.
std::vector<Row> amplitude_rows(int n, std::mt19937_64& rng) {
    std::vector<Row> out;
    for (std::size_t x = 0; x < (std::size_t{1} << n); ++x) {
        Row row(static_cast<std::size_t>(n) + 1, 1);
        for (int q = 0; q < n; ++q) row[q] = static_cast<std::int64_t>(x >> q & 1U);
        out.push_back(row);
    }
    for (std::size_t i = out.size(); i > 1; --i) std::swap(out[i - 1], out[rng() % i]);
    return out;
}

}  // namespace

TEST(V11340PhaseSystem, APlantedSolutionIsFound) {
    std::mt19937_64 rng(0x57A71341ULL);
    for (int n = 1; n <= 8; ++n) {
        std::vector<double> planted;
        for (int j = 0; j <= n; ++j)
            planted.push_back(TWO_PI * static_cast<double>(v11331::next_unit(rng)) - PI);
        PhaseSystem system(n + 1, kName);
        const std::vector<Row> rows = amplitude_rows(n, rng);
        for (const Row& row : rows)
            ASSERT_TRUE(system.add(row, value(row, planted), 1e-13)) << "n = " << n;
        EXPECT_TRUE(system.complete());
        const std::vector<double> y = system.solve();
        for (std::size_t j = 0; j < y.size(); ++j) EXPECT_LE(off_by(y[j], planted[j]), 1e-12);
        for (const Row& row : rows) EXPECT_EQ(system.divisor(row), 1);
    }
}

TEST(V11340PhaseSystem, OneWrongPhaseContradicts) {
    std::mt19937_64 rng(0x57A71342ULL);
    for (int n = 2; n <= 8; ++n) {
        const std::vector<Row> rows = amplitude_rows(n, rng);
        for (const double wrong : {PI, 0.1, 1e-9}) {
            PhaseSystem system(n + 1, kName);
            bool consistent = true;
            for (std::size_t i = 0; i < rows.size(); ++i)
                consistent = system.add(rows[i], i == 2 ? wrong : 0.0, 1e-13) && consistent;
            EXPECT_FALSE(consistent) << "n = " << n << ", off by " << wrong;
        }
    }
}

// The three sums of two of three angles fix them up to π on all three.
TEST(V11340PhaseSystem, ATurnByHalfIsKeptAsAChoice) {
    PhaseSystem system(3, kName);
    EXPECT_EQ(system.divisor({1, 1, 0}), 0);
    EXPECT_TRUE(system.add({1, 1, 0}, 0.3, 0.0));
    EXPECT_TRUE(system.add({1, 0, 1}, 0.4, 0.0));
    EXPECT_EQ(system.divisor({0, 1, 1}), 0);
    EXPECT_TRUE(system.add({0, 1, 1}, 0.5, 0.0));
    EXPECT_FALSE(system.complete());
    EXPECT_EQ(system.divisor({1, 1, 1}), 2);
    EXPECT_EQ(system.divisor({2, 0, 0}), 1);

    // y0 is 0.1 or 0.1 + π, and nothing else.
    PhaseSystem half = system;
    EXPECT_TRUE(half.add({1, 0, 0}, 0.1 + PI, 1e-14));
    EXPECT_LE(off_by(half.solve()[2], 0.3 + PI), 1e-14);
    PhaseSystem quarter = system;
    EXPECT_FALSE(quarter.add({1, 0, 0}, 0.1 + PI / 2, 1e-14));
}

// Each bound counts as often as its equation is used.
TEST(V11340PhaseSystem, BoundsAddUp) {
    const auto accepts = [](double off) {
        PhaseSystem system(1, kName);
        EXPECT_TRUE(system.add({1}, 0.0, 0.01));
        return system.add({3}, off, 0.001);
    };
    EXPECT_TRUE(accepts(0.030));
    EXPECT_TRUE(accepts(-0.030));
    EXPECT_FALSE(accepts(0.032));
    EXPECT_FALSE(accepts(-0.032));
}

// Random rows of 0 and 1 leave a choice among many values, in lattices whose bases have large
// entries. Turning the unknowns first turns the solution with them and changes nothing else.
TEST(V11340PhaseSystem, WideSystemsKeepTheirPhases) {
    std::mt19937_64 rng(0x57A7134AULL);
    const auto angle = [&rng] {
        return TWO_PI * static_cast<double>(v11331::next_unit(rng)) - PI;
    };
    // The angles are rounded, and a few of these systems are close to singular: some rows are
    // the sum of others times numbers in the thousands.
    constexpr double kBound = 1e-11;
    std::int64_t most = 0;
    for (const int n : {12, 16, 20, 24, 28, 30}) {
        for (int draw = 0; draw < 30; ++draw) {
            std::vector<double> turn;
            for (int j = 0; j <= n; ++j) turn.push_back(angle());
            PhaseSystem system(n + 1, kName), turned(n + 1, kName);
            std::vector<Row> rows;
            std::vector<double> phases;
            for (int i = 0; i < n + 4; ++i) {
                Row row(static_cast<std::size_t>(n) + 1, 1);
                // One half, one quarter or one eighth of the entries are 1.
                for (int q = 0; q < n; ++q) row[q] = rng() >> (61 + draw % 3) == 0 ? 1 : 0;
                rows.push_back(row);
                phases.push_back(angle());
                most = std::max(most, system.divisor(row));
                system.choose(row, phases.back(), 1e-12);
                turned.choose(row, phases.back() + value(row, turn), 1e-12);
                EXPECT_EQ(system.divisor(row), 1);
            }
            const std::vector<double> y = system.solve(), z = turned.solve();
            for (std::size_t i = 0; i < rows.size(); ++i)
                EXPECT_LE(off_by(phases[i] + value(rows[i], y),
                                 phases[i] + value(rows[i], turn) + value(rows[i], z)),
                          kBound)
                    << "n = " << n << ", draw " << draw << ", row " << i;
        }
    }
    EXPECT_GT(most, 100000);
}

TEST(V11340PhaseSystem, TheChosenPhaseIsInItsRange) {
    constexpr double kAtol = 1e-8;
    // y0 + y1, y0 + y2 and y1 + y2 fix the sum of all three at -0.6 or π - 0.6.
    const auto chosen = [](double phase) {
        PhaseSystem system(3, kName);
        system.choose({1, 1, 0}, 0.3, kAtol);
        system.choose({1, 0, 1}, 0.4, kAtol);
        system.choose({0, 1, 1}, 0.5, kAtol);
        system.choose({1, 1, 1}, phase + 0.6, kAtol);
        const std::vector<double> y = system.solve();
        // A phase that is already fixed stays as it is.
        system.choose({1, 1, 1}, 0.123, kAtol);
        EXPECT_EQ(system.solve(), y);
        return std::remainder(phase + 0.6 + value({1, 1, 1}, y), TWO_PI);
    };
    for (const double phase : {0.0, 1.0, -1.0, PI / 2 - 1e-3, -PI / 2 + 1.2 * kAtol})
        for (const double same : {phase, phase + PI})
            EXPECT_NEAR(chosen(same), phase, 1e-14) << same;
    // Within atol of the open end, and at it.
    for (const double above : {0.0, 1e-9, 0.8 * kAtol})
        for (const double same : {-PI / 2 + above, PI / 2 + above})
            EXPECT_NEAR(chosen(same), PI / 2 + above, 1e-14) << above;
}

TEST(V11340Turns, IntegersActExactly) {
    using namespace lindblad::detail;
    std::mt19937_64 rng(0x57A7134BULL);
    const auto same = [](Turns a, Turns b) { return a.high == b.high && a.low == b.low; };
    for (int k = 0; k < 1000; ++k) {
        const Turns a = {rng(), rng()}, b = {rng(), rng()};
        const std::int64_t m = static_cast<std::int64_t>(rng() >> 34) - (1 << 29);
        const std::int64_t l = static_cast<std::int64_t>(rng() >> 34) - (1 << 29);
        EXPECT_TRUE(same(m * (l * a), (m * l) * a));
        EXPECT_TRUE(same(m * (a + b), m * a + m * b));
        EXPECT_TRUE(same(m * a - l * a, (m - l) * a));
        EXPECT_TRUE(same(a - a, Turns{}));
        // a = d·q + r with 0 <= r < d
        const std::int64_t d = static_cast<std::int64_t>(rng() >> (1 + k % 62)) + 1;
        const Turns left = a - d * divided(a, d);
        EXPECT_EQ(left.high, 0U);
        EXPECT_LT(left.low, static_cast<std::uint64_t>(d));
        const double angle = TWO_PI * static_cast<double>(v11331::next_unit(rng)) - PI;
        EXPECT_NEAR(to_radians(to_turns(angle)), angle, 1e-15);
    }
}

TEST(V11340PhaseSystem, TheDivisorCountsTheValuesLeft) {
    PhaseSystem system(2, kName);
    EXPECT_TRUE(system.add({4, 0}, 0.0, 0.0));
    EXPECT_TRUE(system.add({0, 3}, 0.0, 0.0));
    EXPECT_EQ(system.divisor({1, 0}), 4);
    EXPECT_EQ(system.divisor({2, 0}), 2);
    EXPECT_EQ(system.divisor({2, 1}), 6);
    EXPECT_EQ(system.divisor({8, 3}), 1);
}

// Large on the way and small at the end.
TEST(V11340PhaseSystem, LargeCoefficientsThatCancelAreAccepted) {
    constexpr std::int64_t kLarge = std::int64_t{1} << 45, kMany = std::int64_t{1} << 20;
    PhaseSystem sums(3, kName);
    EXPECT_TRUE(sums.add({1, 0, kLarge}, 0.0, 0.0));
    EXPECT_TRUE(sums.add({0, 1, kLarge}, 0.0, 0.0));
    EXPECT_TRUE(sums.add({kMany, -kMany, 0}, 0.0, 0.0));
    EXPECT_FALSE(sums.add({kMany, -kMany, 0}, 0.1, 0.0));
    // A new row is reduced by those below it before it is used.
    PhaseSystem tail(2, kName);
    EXPECT_TRUE(tail.add({0, 1}, 0.0, 0.0));
    EXPECT_TRUE(tail.add({1, std::int64_t{1} << 59}, 0.0, 0.0));
    EXPECT_TRUE(tail.add({8, 0}, 0.0, 0.0));
}

TEST(V11340PhaseSystem, CoefficientsThatOverflowAreRefused) {
    constexpr std::int64_t kLarge = std::int64_t{1} << 40;
    PhaseSystem system(2, kName);
    EXPECT_TRUE(system.add({1, kLarge}, 0.0, 0.0));
    EXPECT_THROW(system.add({kLarge, 0}, 0.0, 0.0), lindblad::RuntimeFailure);
}

TEST(V11340PhaseSystem, AFreeUnknownIsZero) {
    PhaseSystem system(3, kName);
    EXPECT_TRUE(system.add({1, 0, 1}, 1.0, 0.0));
    const std::vector<double> y = system.solve();
    EXPECT_EQ(y[1], 0.0);
    EXPECT_EQ(y[2], 0.0);
    EXPECT_NEAR(y[0], 1.0, 1e-15);
}
