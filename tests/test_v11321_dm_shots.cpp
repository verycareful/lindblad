// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the density-matrix simulator's two shot loops, trajectories and the
// sampling of a terminal circuit: a seeded run gives the same counts, final
// matrix and failure record on every shot team.

#include <gtest/gtest.h>

#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <cstdint>

using namespace lindblad;
using v11321::Dm;
using v11321::Shots;

namespace {

// Gate errors and, on every qubit, a readout error of its own whose two flips
// differ.
Dm noisy(int n) {
    Dm sim;
    sim.noise.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.02), "ry");
    sim.noise.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.02), "h");
    sim.noise.add_all_qubit_quantum_error(NoiseChannels::amplitude_damping(0.03), "x");
    sim.noise.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.03, 2), "cx");
    for (int q = 0; q < n; ++q)
        sim.noise.add_readout_error(ReadoutError{0.02 + 0.01 * q, 0.03 + 0.005 * q}, q);
    return sim;
}

// Terminal measurements, qubit q into clbit n - 1 - q.
QuantumCircuit sampled(int n, bool measured) {
    QuantumCircuit qc(n, n);
    v11321::rotations(qc, 6);
    if (measured)
        for (int q = 0; q < n; ++q) qc.measure(q, n - 1 - q);
    return qc;
}

std::uint64_t matrix_bytes(int n) {
    return detail::complex_bytes(detail::pow2_saturating(2 * n));
}

}  // namespace

TEST(V11321DmShots, EveryTeamGivesTheTrajectoriesOfOneThread) {
    v11321::expect_same_on_every_team(noisy(4), v11321::measured_midway(4));
    v11321::expect_same_on_every_team(noisy(3), v11321::feedforward());
    v11321::expect_same_on_every_team(noisy(4), v11321::with_resets(true));
    v11321::expect_same_on_every_team(noisy(4), v11321::trajectory(4, 7));
    v11321::expect_same_on_every_team(Dm{}, v11321::measured_midway(4));
    Shots s;
    s.prefix = PrefixReuse::Off;
    v11321::expect_same_on_every_team(noisy(3), v11321::feedforward(), s);
}

TEST(V11321DmShots, EveryTeamDrawsTheSamplesOfOneThread) {
    v11321::expect_same_on_every_team(noisy(5), sampled(5, true));
    v11321::expect_same_on_every_team(noisy(4), sampled(4, false));
    v11321::expect_same_on_every_team(Dm{}, sampled(5, true));
    v11321::expect_same_on_every_team(noisy(4), v11321::with_resets(false));
}

TEST(V11321DmShots, AFailingShotLeavesTheRecordOfOneThread) {
    v11321::expect_same_failure_on_every_team(Dm{});
}

TEST(V11321DmShots, AFinalStateRefusedNamesTheLastShot) {
    v11321::expect_the_final_check_names_the_last_shot(Dm{});
}

TEST(V11321DmShots, ASamplingFailureNamesNoShot) {
    v11321::expect_a_sampling_failure_names_no_shot(Dm{}, v11321::poisoned_before_sampling(4));
}

TEST(V11321DmShots, AFailureAfterTheSamplingKeepsTheShotsDrawn) {
    v11321::expect_a_failure_after_sampling_keeps_the_shots(noisy(4), sampled(4, true));
    v11321::expect_a_failure_after_sampling_keeps_the_shots(noisy(4), sampled(4, false));
}

TEST(V11321DmShots, AFailureOfARunOfNoShotsRecordsNone) {
    v11321::expect_a_failure_without_shots_records_none(noisy(4), v11321::trajectory(4, 4));
    v11321::expect_a_failure_without_shots_records_none(noisy(4), v11321::terminal(4));
}

TEST(V11321DmShots, ATeamThatCannotBeIsRefusedBeforeTheFirstGate) {
    v11321::expect_a_negative_team_refused(Dm{}, v11321::trajectory(3, 3));
    v11321::expect_a_negative_team_refused(Dm{}, sampled(3, true));
    v11321::expect_exact_without_a_team_refused(Dm{}, v11321::trajectory(3, 3), {0, 1300});
}

// The options alone say it, so it is known before the first gate (InvalidArgument
// in errors.hpp).
TEST(V11321DmShots, ExactWithoutATeamIsRefusedBeforeATerminalCircuitRuns) {
    v11321::expect_exact_without_a_team_refused(Dm{}, sampled(3, true));
}

TEST(V11321DmShots, ACapTooShortForTwoMatrices) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kQubits = 9;
    const std::uint64_t matrix = matrix_bytes(kQubits);
    v11321::expect_a_short_cap_answered(Dm{}, v11321::two_coins(kQubits, true), 2,
                                        (matrix + matrix / 4) >> 20, matrix, matrix);
    v11321::expect_an_uncloned_observer_needs_no_room(Dm{}, v11321::two_coins(kQubits, true),
                                                      (matrix + matrix / 4) >> 20);
}

// A thread that draws from the final matrix holds none of its own.
TEST(V11321DmShots, SamplingUnderACapOfOneMatrixKeepsItsTeam) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kQubits = 9;
    Shots s;
    s.team = 2;
    s.cap_mb = matrix_bytes(kQubits) >> 20;
    for (const ShotMemory memory : {ShotMemory::Shrink, ShotMemory::FixedShare,
                                    ShotMemory::SerialIfShort, ShotMemory::Exact}) {
        SCOPED_TRACE(to_string(memory));
        s.memory = memory;
        const auto got = Dm{}.run(v11321::two_coins(kQubits, false), 1300, 5, s);
        EXPECT_EQ(got.execution.sampling_threads, 2);
        EXPECT_EQ(v11321::total(got.counts), 1300);
    }
}
