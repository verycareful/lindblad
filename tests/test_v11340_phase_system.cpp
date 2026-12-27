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
#include "../src/quantum_info/phase_system.hpp"
#include "v11331_helpers.hpp"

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
        PhaseSystem system(n + 1);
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
            PhaseSystem system(n + 1);
            bool consistent = true;
            for (std::size_t i = 0; i < rows.size(); ++i)
                consistent = system.add(rows[i], i == 2 ? wrong : 0.0, 1e-13) && consistent;
            EXPECT_FALSE(consistent) << "n = " << n << ", off by " << wrong;
        }
    }
}

// The three sums of two of three angles fix them up to π on all three.
TEST(V11340PhaseSystem, ATurnByHalfIsKeptAsAChoice) {
    PhaseSystem system(3);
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
        PhaseSystem system(1);
        EXPECT_TRUE(system.add({1}, 0.0, 0.01));
        return system.add({3}, off, 0.001);
    };
    EXPECT_TRUE(accepts(0.030));
    EXPECT_TRUE(accepts(-0.030));
    EXPECT_FALSE(accepts(0.032));
    EXPECT_FALSE(accepts(-0.032));
}

TEST(V11340PhaseSystem, AFreeUnknownIsZero) {
    PhaseSystem system(3);
    EXPECT_TRUE(system.add({1, 0, 1}, 1.0, 0.0));
    const std::vector<double> y = system.solve();
    EXPECT_EQ(y[1], 0.0);
    EXPECT_EQ(y[2], 0.0);
    EXPECT_NEAR(y[0], 1.0, 1e-15);
}
