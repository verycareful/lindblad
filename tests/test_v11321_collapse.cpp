// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - the collapse behind MEASURE and RESET: the state it leaves is the
// projection onto the outcome, normalised, and neither the outcome nor the
// state depends on how many threads swept the pairs.
//
// The projection is worked out here from the state the same circuit reaches
// without the last instruction. Fusion is off throughout, so both runs apply
// the same gates.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/statevector.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace lindblad;
using v11321::same_bits;
using v11321::teams;

namespace {

constexpr std::size_t bit(int q) { return std::size_t{1} << q; }

// Complex amplitudes that differ from one another, and no qubit certain.
void prepare(QuantumCircuit& qc) {
    const int n = qc.n_qubits;
    for (int q = 0; q < n; ++q) qc.ry(PI * (q + 2) / (2 * n + 3), q);
    for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
    for (int q = 0; q < n; ++q) qc.rz(0.3 * (q + 1), q);
    for (int q = 0; q < n; ++q) qc.rx(PI * (q + 1) / (3 * n + 1), q);
}

StatevectorSimulator simulator(int threads) {
    StatevectorSimulator sim;
    sim.options.fusion_enable = false;
    sim.options.min_amplitudes_per_thread = 1;
    sim.options.max_parallel_threads = threads;
    sim.options.max_parallel_shots = 1;
    return sim;
}

// The part of `state` where `qubit` reads `outcome`, normalised.
Statevector projection(const Statevector& state, int qubit, int outcome) {
    Statevector out = state.clone();
    double kept = 0.0;
    for (std::size_t i = 0; i < out.dim; ++i) {
        if (static_cast<int>((i >> qubit) & 1) != outcome) {
            out.real_parts[i] = 0.0;
            out.imag_parts[i] = 0.0;
        }
        kept += out.real_parts[i] * out.real_parts[i] + out.imag_parts[i] * out.imag_parts[i];
    }
    for (std::size_t i = 0; i < out.dim; ++i) {
        out.real_parts[i] /= std::sqrt(kept);
        out.imag_parts[i] /= std::sqrt(kept);
    }
    return out;
}

// A projection with its qubit put back to 0.
Statevector lowered(const Statevector& state, int qubit) {
    Statevector out = state.clone();
    for (std::size_t i = 0; i < out.dim; ++i) {
        const bool low = (i & bit(qubit)) == 0;
        out.real_parts[i] = low ? state.real_parts[i | bit(qubit)] : 0.0;
        out.imag_parts[i] = low ? state.imag_parts[i | bit(qubit)] : 0.0;
    }
    return out;
}

// Two sums over the state, a square root and a division, each side rounding
// its own; no amplitude is above one.
double tolerance(const Statevector& state) {
    return static_cast<double>(state.dim + 4) * std::numeric_limits<double>::epsilon();
}

bool close(const Statevector& a, const Statevector& b) {
    for (std::size_t i = 0; i < a.dim; ++i)
        if (!(std::abs(a.real_parts[i] - b.real_parts[i]) <= tolerance(a) &&
              std::abs(a.imag_parts[i] - b.imag_parts[i]) <= tolerance(a)))
            return false;
    return true;
}

// Runs `last` after prepare() under seeds 1, 2, ... until both outcomes have
// come up; the state each run leaves is one of `want`, by outcome.
void expect_each_outcome(int n, const QuantumCircuit& qc, const std::array<Statevector, 2>& want) {
    ASSERT_FALSE(close(want[0], want[1])) << "the outcomes cannot be told apart";
    constexpr std::uint64_t kSeeds = 200;
    std::array<bool, 2> seen{false, false};
    for (std::uint64_t seed = 1; seed <= kSeeds && !(seen[0] && seen[1]); ++seed) {
        // No shots: the one trajectory, its state as the instruction left it.
        const Statevector got = simulator(teams().back()).run(qc, 0, seed).final_state.clone();
        const bool zero = close(got, want[0]);
        const bool one = close(got, want[1]);
        ASSERT_TRUE(zero || one) << n << " qubits, seed " << seed << ": neither projection";
        seen[zero ? 0 : 1] = true;
    }
    EXPECT_TRUE(seen[0]) << "0 never came up";
    EXPECT_TRUE(seen[1]) << "1 never came up";
}

}  // namespace

TEST(V11321Collapse, AMeasureLeavesTheNormalisedProjection) {
    for (const int n : {1, 5, 11}) {
        QuantumCircuit bare(n, 1);
        prepare(bare);
        const Statevector before = simulator(1).run(bare, 0, 1).final_state.clone();
        for (int qubit = 0; qubit < n; ++qubit) {
            SCOPED_TRACE("qubit " + std::to_string(qubit) + " of " + std::to_string(n));
            QuantumCircuit qc(n, 1);
            prepare(qc);
            qc.measure(qubit, 0);
            expect_each_outcome(n, qc, {projection(before, qubit, 0), projection(before, qubit, 1)});
            if (HasFatalFailure()) return;
        }
    }
}

TEST(V11321Collapse, AResetLeavesTheProjectionWithItsQubitAtZero) {
    for (const int n : {2, 5, 11}) {
        QuantumCircuit bare(n, 1);
        prepare(bare);
        const Statevector before = simulator(1).run(bare, 0, 1).final_state.clone();
        for (int qubit = 0; qubit < n; ++qubit) {
            SCOPED_TRACE("qubit " + std::to_string(qubit) + " of " + std::to_string(n));
            QuantumCircuit qc(n, 1);
            prepare(qc);
            qc.reset(qubit);
            expect_each_outcome(
                n, qc, {projection(before, qubit, 0), lowered(projection(before, qubit, 1), qubit)});
            if (HasFatalFailure()) return;
        }
    }
}

// On one qubit both outcomes of a reset leave |0⟩, up to a phase.
TEST(V11321Collapse, AResetOfTheOnlyQubitLeavesZero) {
    QuantumCircuit qc(1, 1);
    prepare(qc);
    qc.reset(0);
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        const auto result = simulator(teams().back()).run(qc, 0, seed);
        EXPECT_NEAR(result.final_state.probability(0), 1.0, tolerance(result.final_state));
        EXPECT_EQ(result.final_state.probability(1), 0.0);
    }
}

TEST(V11321Collapse, OutcomesAndStatesHaveTheSameBitsOnEveryTeam) {
    for (const int n : {1, 5, 11}) {
        QuantumCircuit qc(n, 2 * n);
        prepare(qc);
        for (int q = 0; q < n; ++q) {
            qc.measure(q, q);
            qc.ry(0.4 + 0.1 * q, q);
        }
        prepare(qc);
        for (int q = 0; q < n; ++q) {
            qc.reset(q);
            qc.rx(0.9 - 0.05 * q, q);
        }
        for (int q = 0; q < n; ++q) qc.measure(q, n + q);
        for (const int shots : {0, 1, 40}) {
            for (const std::uint64_t seed : {std::uint64_t{3}, std::uint64_t{0xDEADBEEF}}) {
                const auto serial = simulator(1).run(qc, shots, seed);
                for (const int team : teams()) {
                    SCOPED_TRACE(testing::Message() << n << " qubits, " << shots << " shots, seed " << seed
                                                    << ", " << team << " threads");
                    const auto got = simulator(team).run(qc, shots, seed);
                    EXPECT_EQ(got.counts, serial.counts);
                    EXPECT_TRUE(same_bits(got.final_state, serial.final_state));
                }
            }
        }
    }
}

// The library's own choice of team, wide enough for one to form.
TEST(V11321Collapse, ASeedRepeatsItsOutcomeOnAWideRegister) {
    constexpr int kQubits = 20;
    QuantumCircuit qc(kQubits, 2);
    prepare(qc);
    qc.measure(kQubits - 1, 0);
    qc.ry(1.1, kQubits - 1);
    qc.measure(kQubits - 1, 1);
    StatevectorSimulator sim;
    sim.options.fusion_enable = false;
    std::optional<Statevector> first;
    for (int run = 0; run < 20; ++run) {
        auto result = sim.run(qc, 0, 0xDEADBEEF);
        if (!first) first = std::move(result.final_state);
        else ASSERT_TRUE(same_bits(result.final_state, *first)) << "run " << run;
    }
}
