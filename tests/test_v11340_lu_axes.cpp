// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - the axes that two correlation tensors must share.

#include <gtest/gtest.h>

#include "../src/quantum_info/lu_axes.hpp"
#include "v11331_helpers.hpp"
#include "v11340_helpers.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

using namespace v11331;
using namespace v11340;
using lindblad::detail::Frame;
using lindblad::detail::Known;
using lindblad::detail::SharedAxes;
using lindblad::detail::TensorBounds;
using lindblad::detail::strict::Amplitudes;
using Tensor = std::vector<double>;

namespace {

enum Pauli { I, X, Y, Z };

const Matrix& pauli_matrix(int p) {
    static const std::array<Matrix, 4> all = {kI, kX, kY, kZ};
    return all[static_cast<std::size_t>(p)];
}

// The rotation R with U·(r·σ)·U† = (R·r)·σ.
Frame rotation_of(const Matrix& U) {
    Frame out{};
    const Matrix adj = {conj(U[0]), conj(U[2]), conj(U[1]), conj(U[3])};
    for (int j = 0; j < 3; ++j) {
        const Matrix m = mul(mul(U, pauli_matrix(j + 1)), adj);
        for (int i = 0; i < 3; ++i) {
            const Matrix t = mul(pauli_matrix(i + 1), m);
            out[i][j] = static_cast<double>((t[0].re + t[3].re) / 2);
        }
    }
    return out;
}

Tensor turned(Tensor T, int q, const Frame& R) {
    const std::size_t step = std::size_t{1} << 2 * q;
    for (std::size_t i = 0; i < T.size(); ++i) {
        if (i / step % 4 != 0) continue;
        const double t[] = {T[i + step], T[i + 2 * step], T[i + 3 * step]};
        for (int k = 0; k < 3; ++k)
            T[i + (k + 1) * step] = R[k][0] * t[0] + R[k][1] * t[1] + R[k][2] * t[2];
    }
    return T;
}

struct Entry {
    std::vector<int> string;  // the Pauli matrix on qubit 0, 1, ...
    double value;
};
Tensor tensor(int n, const std::vector<Entry>& entries) {
    Tensor out(std::size_t{1} << 2 * n);
    out[0] = 1.0;
    for (const Entry& e : entries) {
        std::size_t at = 0;
        for (std::size_t q = 0; q < e.string.size(); ++q)
            at += static_cast<std::size_t>(e.string[q]) << 2 * q;
        out[at] = e.value;
    }
    return out;
}

constexpr TensorBounds kTight = {1e-12, 1e-12, 4.0};

// The axes shared by T and a randomly turned copy. What is known of each qubit is checked
// against the rotation that was used.
std::vector<Known> known_axes(const Tensor& T, int n, std::mt19937_64& rng) {
    Tensor copy = T;
    std::vector<Frame> used;
    for (int q = 0; q < n; ++q) {
        used.push_back(rotation_of(haar(2, rng)));
        copy = turned(copy, q, used.back());
    }
    const SharedAxes axes = lindblad::detail::shared_axes(copy, T, n, kTight);
    EXPECT_FALSE(axes.differs) << axes.difference;
    std::vector<Known> out;
    for (int q = 0; q < n; ++q) {
        const auto& found = axes.qubits[q];
        out.push_back(found.known);
        // D = psi·R·phiᵀ
        Frame D{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    for (int l = 0; l < 3; ++l)
                        D[i][j] += found.psi[i][k] * used[q][k][l] * found.phi[j][l];
        const double off = found.error + 1e-14;
        if (found.known != Known::Nothing) {
            EXPECT_NEAR(std::abs(D[2][2]), 1.0, off) << q;
        }
        if (found.known == Known::Frame) {
            EXPECT_NEAR(std::abs(D[0][0]), 1.0, off) << q;
            EXPECT_NEAR(std::abs(D[1][1]), 1.0, off) << q;
        }
        EXPECT_LE(found.error, 1e-8) << q;
    }
    return out;
}

Amplitudes amplitudes(const Vector& v) {
    Amplitudes out;
    for (const Cx& z : v) out.push_back({static_cast<double>(z.re), static_cast<double>(z.im)});
    return out;
}

}  // namespace

TEST(V11340LuAxes, TheTensorHoldsTheExpectationOfEachString) {
    std::mt19937_64 rng(0x57A71345ULL);
    const int n = 3;
    const Vector v = random_state(n, rng);
    const Tensor T = lindblad::detail::correlation_tensor(amplitudes(v), n);
    ASSERT_EQ(T.size(), 64U);
    for (std::size_t s = 0; s < T.size(); ++s) {
        Vector turned_state = v;
        for (int q = 0; q < n; ++q)
            turned_state = on_qubit(turned_state, pauli_matrix(static_cast<int>(s >> 2 * q & 3U)), q);
        Real expectation = 0;
        for (std::size_t i = 0; i < v.size(); ++i)
            expectation += (conj(v[i]) * turned_state[i]).re;
        EXPECT_NEAR(T[s], static_cast<double>(expectation), 32 * kEps) << s;
    }
}

TEST(V11340LuAxes, AFrameAndItsUnitaryTurnAlike) {
    std::mt19937_64 rng(0x57A71346ULL);
    std::vector<Matrix> gates = {kI, kX, kY, kZ};
    for (int k = 0; k < 50; ++k) gates.push_back(haar(2, rng));
    for (const Matrix& U : gates) {
        const Frame F = rotation_of(U);
        const Frame again = rotation_of(to_matrix(
            lindblad::detail::strict::store(lindblad::detail::frame_unitary(F))));
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) EXPECT_NEAR(again[i][j], F[i][j], 16 * kEps);
    }
}

// Qubit 0 has a Bloch vector. The correlations of qubit 1 with it are the same along every
// axis until those with the axis of qubit 0 are taken alone.
TEST(V11340LuAxes, AnAxisShowsTheNextOne) {
    std::mt19937_64 rng(0x57A71347ULL);
    const Tensor alone = tensor(2, {{{Z, X}, 0.5}, {{X, Y}, 0.5}, {{Y, Z}, 0.5}});
    EXPECT_EQ(known_axes(alone, 2, rng), (std::vector<Known>{Known::Nothing, Known::Nothing}));
    const Tensor with =
        tensor(2, {{{Z, I}, 0.3}, {{Z, X}, 0.5}, {{X, Y}, 0.5}, {{Y, Z}, 0.5}});
    const std::vector<Known> found = known_axes(with, 2, rng);
    EXPECT_NE(found[0], Known::Nothing);
    EXPECT_NE(found[1], Known::Nothing);
}

// Qubit 0 has three axes of its own. Those of the other two show only in the strings with X on
// qubit 0: with X and Y taken together, as around its first axis, there are three alike.
TEST(V11340LuAxes, AFrameShowsWhatAnAxisDoesNot) {
    std::mt19937_64 rng(0x57A71348ULL);
    const Tensor T = tensor(
        3, {{{Z, I, I}, 0.9}, {{X, X, X}, 0.5}, {{Y, Y, Y}, 0.5}, {{Y, Z, Z}, 0.5}});
    const std::vector<Known> found = known_axes(T, 3, rng);
    EXPECT_EQ(found[0], Known::Frame);
    EXPECT_NE(found[1], Known::Nothing);
    EXPECT_NE(found[2], Known::Nothing);
}

// Across a known axis, a direction from the block of M there, and one from the part of M
// that joins it to the axis when the block has none.
TEST(V11340LuAxes, BothWaysToFindTheOtherTwoAxes) {
    std::mt19937_64 rng(0x57A71349ULL);
    const Tensor block = tensor(2, {{{Z, I}, 0.5}, {{X, Z}, 0.4}});
    EXPECT_EQ(known_axes(block, 2, rng)[0], Known::Frame);
    // Each column (X, Y, Z of qubit 0) is there three times, so that qubits 1 and 2 show no
    // axis: (0.4, 0, 0.4) and (0, 0.4, 0).
    std::vector<Entry> columns = {{{Z, I, I}, 0.5}};
    for (int s = X; s <= Z; ++s) {
        columns.push_back({{X, s, s}, 0.4});
        columns.push_back({{Z, s, s}, 0.4});
        columns.push_back({{Y, s, s % 3 + 1}, 0.4});
    }
    const std::vector<Known> joint = known_axes(tensor(3, columns), 3, rng);
    EXPECT_EQ(joint, (std::vector<Known>{Known::Frame, Known::Nothing, Known::Nothing}));
    const Tensor neither =
        tensor(2, {{{Z, I}, 0.5}, {{X, X}, 0.4}, {{Y, Y}, 0.4}, {{Z, Z}, 0.4}});
    EXPECT_EQ(known_axes(neither, 2, rng)[0], Known::Axis);
}

// The second tensor differs only in which axis of qubit 0 goes with which of qubit 1, which
// shows once the axis of qubit 0 is known.
TEST(V11340LuAxes, ADifferenceThatNeedsAnAxisIsFound) {
    const Tensor a = tensor(2, {{{Z, I}, 0.3}, {{Z, X}, 0.5}, {{X, Y}, 0.4}});
    const Tensor b = tensor(2, {{{Z, I}, 0.3}, {{Z, X}, 0.4}, {{X, Y}, 0.5}});
    const SharedAxes axes = lindblad::detail::shared_axes(a, b, 2, kTight);
    EXPECT_TRUE(axes.differs);
    EXPECT_NE(axes.difference.find("qubit "), std::string::npos) << axes.difference;
}
