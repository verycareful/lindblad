// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the MPS simulator's shot loops, trajectories and the sequential
// sampling of a terminal circuit: a seeded run gives the same counts, the same
// chain and the same totals of its splits on every shot team.

#include <gtest/gtest.h>

#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/simulators/mps_sim.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

using namespace lindblad;
using v11321::Mps;
using v11321::Shots;

namespace {

// Wider than the register the simulator may expand into a dense array, so the
// chain is sampled site by site.
constexpr int kWide = ENFORCED_MPS_DENSE_MAX_QUBITS + 5;

Mps bonds(int max_bond_dim) {
    Mps sim;
    sim.max_bond_dim = max_bond_dim;
    return sim;
}

std::vector<int> named_teams() {
    std::vector<int> out = v11321::teams();
    std::erase(out, 1);
    return out;
}

QuantumCircuit sampled(bool measured) {
    QuantumCircuit qc(kWide, kWide);
    v11321::rotations(qc, 0);
    v11321::rotations(qc, 1);
    if (measured)
        for (int q = 0; q < kWide; ++q) qc.measure(q, q);
    return qc;
}

// Qubits 0 and 1 measured into clbit 0 and qubits 2 and 3 into clbit 1. Qubit
// 0 is 1 and qubit 1 is 0; qubit 2 is 0 and qubit 3 a coin.
QuantumCircuit shared_clbits() {
    QuantumCircuit qc(kWide, 2);
    qc.x(0);
    qc.h(3);
    qc.measure(0, 0);
    qc.measure(1, 0);
    qc.measure(3, 1);
    qc.measure(2, 1);
    return qc;
}

// What one shot thread is sized for, in bytes. The widest chain: site i holds
// two bl x br matrices, a bond with i qubits on one side of it being at most
// 2^i, 2^(n-i) and the cap. Beside it, one two-site update between bonds at the
// cap: the contracted and the gated block (2 chi x 2 chi each); U and V at rank
// chi, a copy of each and the two new sites (2 chi x chi each, so six); and the
// chi singular values twice.
std::uint64_t thread_bound(int n, int chi) {
    const auto bond = [&](int left) -> std::uint64_t {
        const int side = std::min(left, n - left);
        return side >= 20 ? static_cast<std::uint64_t>(chi)
                          : std::min<std::uint64_t>(chi, std::uint64_t{1} << side);
    };
    std::uint64_t entries = 0;
    for (int i = 0; i < n; ++i) entries += 2 * bond(i) * bond(i + 1);
    const std::uint64_t c = static_cast<std::uint64_t>(chi);
    entries += 2 * (2 * c * 2 * c) + 6 * (2 * c * c);
    return entries * sizeof(Complex128) + 2 * c * sizeof(double);
}

// The product chain a run holds for its result: two entries to a site.
std::uint64_t product_chain_bytes(int n) {
    return 2 * static_cast<std::uint64_t>(n) * sizeof(Complex128);
}

}  // namespace

TEST(V11321MpsShots, EveryTeamGivesTheTrajectoriesOfOneThread) {
    for (const ShotMemory memory : {ShotMemory::Shrink, ShotMemory::FixedShare,
                                    ShotMemory::SerialIfShort, ShotMemory::Exact}) {
        Shots s;
        s.memory = memory;
        const std::vector<int> teams =
            memory == ShotMemory::Exact ? named_teams() : v11321::teams_beside_serial();
        v11321::expect_same_on_every_team(Mps{}, v11321::measured_midway(6), s, teams);
        v11321::expect_same_on_every_team(Mps{}, v11321::trajectory(5, 9), s, teams);
    }
    v11321::expect_same_on_every_team(Mps{}, v11321::with_resets(true));
    v11321::expect_same_on_every_team(Mps{}, v11321::reset_without_measure(5));
    Shots s;
    s.prefix = PrefixReuse::Off;
    v11321::expect_same_on_every_team(Mps{}, v11321::with_resets(true), s);
}

// A bond cap every shot runs into: the discarded weight is a sum of unlike
// terms, equal only when they are added in one order.
TEST(V11321MpsShots, EveryTeamAddsUpTheSameDiscardedWeight) {
    const Mps narrow = bonds(2);
    Shots one;
    one.team = 1;
    ASSERT_GT(narrow.run(v11321::measured_midway(8), 1300, 1, one).final_state.truncation_error(),
              0.0);
    v11321::expect_same_on_every_team(narrow, v11321::measured_midway(8));
}

TEST(V11321MpsShots, EveryTeamDrawsTheSamplesOfOneThread) {
    for (const ShotMemory memory : {ShotMemory::Shrink, ShotMemory::FixedShare,
                                    ShotMemory::SerialIfShort, ShotMemory::Exact}) {
        Shots s;
        s.memory = memory;
        v11321::expect_same_on_every_team(
            bonds(16), sampled(true), s,
            memory == ShotMemory::Exact ? named_teams() : v11321::teams_beside_serial());
    }
    v11321::expect_same_on_every_team(bonds(16), sampled(false));
    v11321::expect_same_on_every_team(bonds(16), shared_clbits());
}

TEST(V11321MpsShots, AClbitTwoMeasurementsWriteReadsOneWhenEitherDoes) {
    const auto counts = v11321::sorted(Mps{}.run(shared_clbits(), 1300, 5, {}).counts);
    // Clbit 1 follows the coin on qubit 3, clbit 0 the 1 on qubit 0.
    ASSERT_EQ(counts.size(), 2u);
    EXPECT_EQ(counts.begin()->first, "01");
    EXPECT_EQ(counts.rbegin()->first, "11");
}

TEST(V11321MpsShots, TheSnapshotChangesNoCount) {
    for (const std::uint64_t seed : v11321::seeds()) {
        Shots s;
        const auto with = Mps{}.run(v11321::measured_midway(6), 1300, seed, s);
        s.prefix = PrefixReuse::Off;
        const auto without = Mps{}.run(v11321::measured_midway(6), 1300, seed, s);
        EXPECT_EQ(v11321::sorted(without.counts), v11321::sorted(with.counts));
        EXPECT_TRUE(v11321::same_bits(without.final_state, with.final_state));
    }
}

TEST(V11321MpsShots, TeleportationNeverErrs) {
    v11321::expect_teleportation_never_errs(Mps{});
}

TEST(V11321MpsShots, AFailingShotLeavesTheRecordOfOneThread) {
    v11321::expect_same_failure_on_every_team(Mps{});
}

TEST(V11321MpsShots, AFinalStateRefusedNamesTheLastShot) {
    v11321::expect_the_final_check_names_the_last_shot(Mps{});
}

TEST(V11321MpsShots, ASamplingFailureNamesNoShot) {
    v11321::expect_a_sampling_failure_names_no_shot(Mps{}, v11321::poisoned_before_sampling(4));
    v11321::expect_a_sampling_failure_names_no_shot(Mps{}, v11321::poisoned_before_sampling(kWide));
}

// Drawn from the amplitudes of a narrow chain, and along a wide one by a team.
TEST(V11321MpsShots, AFailureAfterTheSamplingKeepsTheShotsDrawn) {
    const QuantumCircuit narrow = v11321::terminal(4);
    const QuantumCircuit wide = v11321::terminal(kWide);
    ASSERT_EQ(Mps{}.run(narrow, 1300, 7, {}).execution.sampling_threads, 0);
    ASSERT_GT(Mps{}.run(wide, 1300, 7, {}).execution.sampling_threads, 0);
    v11321::expect_a_failure_after_sampling_keeps_the_shots(Mps{}, narrow);
    v11321::expect_a_failure_after_sampling_keeps_the_shots(Mps{}, wide);
}

TEST(V11321MpsShots, AFailureOfARunOfNoShotsRecordsNone) {
    v11321::expect_a_failure_without_shots_records_none(Mps{}, v11321::trajectory(4, 4));
    v11321::expect_a_failure_without_shots_records_none(Mps{}, v11321::terminal(4));
}

TEST(V11321MpsShots, ATeamThatCannotBeIsRefusedBeforeTheFirstGate) {
    for (const QuantumCircuit& qc : {v11321::trajectory(3, 3), v11321::terminal(3)}) {
        v11321::expect_a_negative_team_refused(Mps{}, qc);
        v11321::expect_exact_without_a_team_refused(Mps{}, qc, {0, 1300});
    }
}

// Without a snapshot the run holds its result's chain and one thread's bound.
namespace {

// Gates of three and more qubits on both sides of a measurement.
QuantumCircuit wide_gates() {
    QuantumCircuit qc(5, 5);
    v11321::rotations(qc, 0);
    qc.measure(0, 0);
    v11321::rotations(qc, 1);
    qc.ccx(0, 3, 1);
    qc.mcx({0, 1, 2, 4}, 3);
    qc.mcp(PI / 5, {4, 0, 2});
    qc.permute({3, 0, 1, 2, 7, 5, 4, 6}, {1, 4, 2});
    for (int q = 0; q < 5; ++q) qc.measure(q, q);
    return qc;
}

}  // namespace

TEST(V11321MpsShots, GatesOfManyQubitsKeepTheRunOfOneThread) {
    v11321::expect_same_on_every_team(Mps{}, wide_gates());
}

TEST(V11321MpsShots, AGateThroughTheDenseStateIsPartOfAThreadsMemory) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kQubits = 16;
    constexpr int kBond = 4;
    // The fallback holds four dense states' worth at its peak, which on this
    // register is far above a two-site update at so small a bond.
    const std::uint64_t c = kBond;
    const std::uint64_t two_site =
        (2 * (2 * c * 2 * c) + 6 * (2 * c * c)) * sizeof(Complex128) + 2 * c * sizeof(double);
    const std::uint64_t dense = 4 * sizeof(Complex128) << kQubits;
    ASSERT_GT(dense, two_site);
    const std::uint64_t bound = thread_bound(kQubits, kBond) - two_site + dense;
    const std::uint64_t held = product_chain_bytes(kQubits) + bound;
    const std::uint64_t mebibyte = std::uint64_t{1} << 20;
    Shots s;
    s.prefix = PrefixReuse::Off;
    // Each on the qubit measured before it, or the run would sample one state.
    using Add = void (*)(QuantumCircuit&);
    const std::pair<const char*, Add> gates[] = {
        {"MCP", [](QuantumCircuit& qc) { qc.mcp(PI / 7, {0, 9, 15}); }},
        {"MCX", [](QuantumCircuit& qc) { qc.mcx({0, 5, 9}, 15); }},
        {"PERMUTATION", [](QuantumCircuit& qc) { qc.permute({1, 2, 3, 0}, {0, 11}); }}};
    for (const auto& [name, add] : gates) {
        SCOPED_TRACE(name);
        QuantumCircuit qc(kQubits, kQubits);
        qc.h(0).cx(0, 1);
        qc.measure(0, 0);
        add(qc);
        qc.measure(1, 1);
        v11321::expect_a_short_cap_answered(bonds(kBond), qc, 2, (held + mebibyte - 1) / mebibyte,
                                            held, bound, s);
    }
}

TEST(V11321MpsShots, ACapTooShortForTwoChains) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kQubits = 16;
    constexpr int kBond = 64;
    const std::uint64_t bound = thread_bound(kQubits, kBond);
    const std::uint64_t held = product_chain_bytes(kQubits) + bound;
    const std::uint64_t mebibyte = std::uint64_t{1} << 20;
    ASSERT_GE(bound, mebibyte) << "a cap in whole MiB has to fall short of two chains";
    Shots s;
    s.prefix = PrefixReuse::Off;
    v11321::expect_a_short_cap_answered(bonds(kBond), v11321::measured_midway(kQubits), 2,
                                        (held + mebibyte - 1) / mebibyte, held, bound, s);
}

// The default options run the gates before the first measurement once, into a
// chain the shots copy. A team that would not fit beside an empty one is refused
// before those gates, and the bytes named are those known by then.
TEST(V11321MpsShots, ACapTooShortForTwoChainsIsAnsweredBeforeTheSharedPrefix) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kQubits = 16;
    constexpr int kBond = 64;
    const std::uint64_t bound = thread_bound(kQubits, kBond);
    const std::uint64_t held = product_chain_bytes(kQubits) + bound;
    const std::uint64_t mebibyte = std::uint64_t{1} << 20;
    v11321::expect_a_short_cap_answered(bonds(kBond), v11321::measured_midway(kQubits), 2,
                                        (held + mebibyte - 1) / mebibyte, held, bound);
}

// The size the shared prefix's chain reaches is known only once it has run. The
// cap leaves less beside two threads and an empty prefix than the entangled
// prefix fills and more than the short one does. Guards the check made after the
// prefix: the entangled run is refused there, with a record, and the short one
// runs.
TEST(V11321MpsShots, OnlyAPrefixThatGrowsTooLargeIsRefusedAfterItRan) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kQubits = 16;
    constexpr int kBond = 45;
    const std::uint64_t two_threads =
        product_chain_bytes(kQubits) + 2 * thread_bound(kQubits, kBond);
    const std::uint64_t mebibyte = std::uint64_t{1} << 20;
    Shots s;
    s.team = 2;
    s.cap_mb = (two_threads + mebibyte - 1) / mebibyte;
    const std::uint64_t left = detail::mib_to_bytes(s.cap_mb) - two_threads;

    QuantumCircuit entangled(kQubits, kQubits);
    for (int salt = 0; salt < 4; ++salt) v11321::rotations(entangled, salt);
    std::uint64_t grown = 0;
    const auto prefix = bonds(kBond).run(entangled, 0, 5, {});
    for (const MPSTensor& t : prefix.final_state.tensors())
        grown += 2 * static_cast<std::uint64_t>(t.bond_left) *
                 static_cast<std::uint64_t>(t.bond_right) * sizeof(Complex128);
    ASSERT_GT(grown, left);
    ASSERT_LT(product_chain_bytes(kQubits), left);

    const auto measured_twice = [](QuantumCircuit qc) {
        qc.measure(0, 0);
        qc.h(0);
        qc.measure(0, 1);
        return qc;
    };
    QuantumCircuit product(kQubits, kQubits);
    product.h(0);
    for (const ShotMemory memory : {ShotMemory::Exact, ShotMemory::FixedShare}) {
        SCOPED_TRACE(to_string(memory));
        s.memory = memory;
        (void)take_failed_run();
        const auto error = v11311::thrown<InvalidArgument>([&] {
            (void)bonds(kBond).run(measured_twice(entangled), 2, 5, s, v11321::unsaved());
        });
        ASSERT_TRUE(error);
        EXPECT_TRUE(take_failed_run().has_value()) << "refused before the prefix ran";

        const auto got = bonds(kBond).run(measured_twice(product), 2, 5, s);
        EXPECT_EQ(v11321::total(got.counts), 2);
    }
}

// Gates of the shared prefix run on no shot thread, so a dense fallback there is
// no part of what a thread is sized for. Guards against counting the prefix's
// gates in a thread's bound, which would refuse a team that fits.
TEST(V11321MpsShots, AGateThroughTheDenseStateInTheSharedPrefixIsNoThreadsMemory) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kQubits = 16;
    constexpr int kBond = 4;
    const std::uint64_t dense = 4 * sizeof(Complex128) << kQubits;
    Shots s;
    s.team = 2;
    s.cap_mb = (dense >> 20) + 1;
    ASSERT_LT(detail::mib_to_bytes(s.cap_mb), 2 * dense);
    QuantumCircuit qc(kQubits, kQubits);
    qc.h(0).cx(0, 1);
    qc.mcp(PI / 7, {0, 9, 15});
    qc.measure(0, 0);
    qc.h(0);
    qc.measure(0, 1);
    for (const ShotMemory memory : {ShotMemory::Exact, ShotMemory::FixedShare}) {
        SCOPED_TRACE(to_string(memory));
        s.memory = memory;
        const auto got = bonds(kBond).run(qc, 2, 5, s);
        EXPECT_EQ(v11321::total(got.counts), 2);
    }
}

// A thread that samples the final chain holds vectors of its bond, not a chain.
TEST(V11321MpsShots, SamplingUnderACapOfNoChainsBoundKeepsItsTeam) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kBond = 64;
    Shots s;
    s.team = 2;
    s.memory = ShotMemory::Exact;
    s.cap_mb = 1;
    ASSERT_GT(thread_bound(kWide, kBond), detail::mib_to_bytes(s.cap_mb));
    const auto got = bonds(kBond).run(sampled(true), 1300, 5, s);
    EXPECT_EQ(got.execution.sampling_threads, 2);
    EXPECT_EQ(v11321::total(got.counts), 1300);
}
