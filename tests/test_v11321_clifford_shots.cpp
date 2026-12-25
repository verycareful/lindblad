// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the Clifford simulator's shot loops, trajectories and both ways of
// sampling a terminal circuit: a seeded run gives the same counts and the same
// final tableau on every shot team.

#include <gtest/gtest.h>

#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/simulators/clifford_sim.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <cstdint>

using namespace lindblad;
using v11321::Clifford;
using v11321::Shots;
using Sampling = CliffordSimulator::Options::Sampling;

namespace {

Clifford sampling(Sampling how) {
    Clifford sim;
    sim.options.sampling = how;
    return sim;
}

// v11321::terminal without its measurements.
QuantumCircuit unmeasured(int n) {
    QuantumCircuit qc(n, 0);
    qc.x(0);
    for (int q = 1; q < n; q += 2) qc.h(q);
    for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
    return qc;
}

// The same with a reset of an entangled qubit, which makes every shot a
// trajectory of its own.
QuantumCircuit unmeasured_reset(int n) {
    QuantumCircuit qc = unmeasured(n);
    qc.reset(1);
    qc.h(1);
    qc.cx(1, 2);
    return qc;
}

std::uint64_t tableau_bytes(int n) { return detail::form_bytes(StateForm::Stabilizer, n); }

// The narrowest register, to the next 64 qubits, whose tableau takes a MiB.
int qubits_of_a_mebibyte() {
    int n = 64;
    while (tableau_bytes(n) < (std::uint64_t{1} << 20)) n += 64;
    return n;
}

}  // namespace

TEST(V11321CliffordShots, EveryTeamGivesTheTrajectoriesOfOneThread) {
    for (const PrefixReuse prefix : {PrefixReuse::Hardware, PrefixReuse::Off}) {
        Shots s;
        s.prefix = prefix;
        v11321::expect_same_on_every_team(Clifford{}, v11321::trajectory(6, 6), s);
        v11321::expect_same_on_every_team(Clifford{}, v11321::trajectory(5, 9), s);
        v11321::expect_same_on_every_team(Clifford{}, v11321::teleportation(), s);
        v11321::expect_same_on_every_team(Clifford{}, unmeasured_reset(5), s);
    }
}

TEST(V11321CliffordShots, EveryTeamDrawsTheSamplesOfOneThread) {
    for (const Sampling how : {Sampling::Auto, Sampling::Slab, Sampling::PerShot}) {
        SCOPED_TRACE("sampling " + std::to_string(static_cast<int>(how)));
        v11321::expect_same_on_every_team(sampling(how), v11321::terminal(6));
        // Two words to a row of the tableau.
        v11321::expect_same_on_every_team(sampling(how), v11321::terminal(70));
        v11321::expect_same_on_every_team(sampling(how), unmeasured(6));
    }
}

TEST(V11321CliffordShots, TheSnapshotChangesNothing) {
    for (const std::uint64_t seed : v11321::seeds()) {
        Shots s;
        const auto with = Clifford{}.run(v11321::trajectory(6, 6), 1300, seed, s);
        s.prefix = PrefixReuse::Off;
        v11321::expect_same_run(Clifford{}.run(v11321::trajectory(6, 6), 1300, seed, s), with);
    }
}

TEST(V11321CliffordShots, TeleportationNeverErrs) {
    v11321::expect_teleportation_never_errs(Clifford{});
}

TEST(V11321CliffordShots, EveryRunSaysHowLongItTook) {
    EXPECT_GT(Clifford{}.run(v11321::trajectory(6, 6), 1300, 5, {}).simulation_time_seconds, 0.0);
    EXPECT_GT(Clifford{}.run(v11321::trajectory(6, 6), 0, 5, {}).simulation_time_seconds, 0.0);
    for (const Sampling how : {Sampling::Slab, Sampling::PerShot}) {
        for (const int shots : {0, 1300}) {
            EXPECT_GT(sampling(how).run(v11321::terminal(6), shots, 5, {}).simulation_time_seconds,
                      0.0)
                << shots << " shots";
        }
    }
}

TEST(V11321CliffordShots, AFailureAfterTheSamplingKeepsTheShotsDrawn) {
    for (const Sampling how : {Sampling::Slab, Sampling::PerShot}) {
        v11321::expect_a_failure_after_sampling_keeps_the_shots(sampling(how), v11321::terminal(4));
        v11321::expect_a_failure_after_sampling_keeps_the_shots(sampling(how), unmeasured(4));
    }
}

TEST(V11321CliffordShots, AFailureOfARunOfNoShotsRecordsNone) {
    v11321::expect_a_failure_without_shots_records_none(Clifford{}, v11321::trajectory(4, 4));
    v11321::expect_a_failure_without_shots_records_none(Clifford{}, v11321::terminal(4));
}

TEST(V11321CliffordShots, ATeamThatCannotBeIsRefusedBeforeTheFirstGate) {
    v11321::expect_a_negative_team_refused(Clifford{}, v11321::trajectory(3, 3));
    v11321::expect_exact_without_a_team_refused(Clifford{}, v11321::trajectory(3, 3), {0, 1300});
    for (const Sampling how : {Sampling::Slab, Sampling::PerShot}) {
        v11321::expect_a_negative_team_refused(sampling(how), v11321::terminal(3), {1300});
        v11321::expect_exact_without_a_team_refused(sampling(how), v11321::terminal(3));
    }
}

TEST(V11321CliffordShots, ANegativeTeamIsRefusedForNoShotsOfATerminalCircuit) {
    v11321::expect_a_negative_team_refused(Clifford{}, v11321::terminal(3), {0});
}

// A run holds three tableaux, and a thread that walks trajectories or replays
// measurements one more.
TEST(V11321CliffordShots, ACapTooShortForTwoTableaux) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    const int n = qubits_of_a_mebibyte();
    const std::uint64_t tableau = tableau_bytes(n);
    const std::uint64_t held = 3 * tableau;
    const std::uint64_t mebibyte = std::uint64_t{1} << 20;
    const std::uint64_t cap_mb = (held + mebibyte - 1) / mebibyte;
    v11321::expect_a_short_cap_answered(Clifford{}, v11321::two_coins(n, true), 2, cap_mb, held,
                                        tableau);
    v11321::expect_a_short_cap_answered(sampling(Sampling::PerShot), v11321::two_coins(n, false), 2,
                                        cap_mb, held, tableau);
}
