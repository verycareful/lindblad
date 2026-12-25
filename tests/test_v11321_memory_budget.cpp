// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - a statevector run needs memory for one state: what fits under a
// cap between one state and two, and what a run gives up to stay there.
//
// The counts do not show whether a run kept a prefix snapshot, so that is read
// from a refusal: ShotMemory::Exact names the bytes the run already holds.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/sv_sampler.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

using namespace lindblad;
using detail::bytes_text;
using v11321::same_bits;

namespace {

constexpr int kQubits = 18;
constexpr int kShots = 64;
constexpr std::uint64_t kSeed = 19;
constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;

std::uint64_t state_bytes(int n) { return (std::uint64_t{1} << n) * sizeof(Complex128); }

// What a run that samples `shots` holds besides a snapshot.
std::uint64_t run_bytes(int n, int shots) {
    return state_bytes(n) + detail::StateSampler::scratch_bytes(std::size_t{1} << n,
                                                                static_cast<std::size_t>(shots));
}

// The smallest cap in MiB that covers `bytes`.
std::uint64_t covering_mib(std::uint64_t bytes) { return (bytes + kMiB - 1) / kMiB; }

// Shots walked one by one after a prefix worth keeping.
QuantumCircuit per_shot_circuit(int n) {
    QuantumCircuit qc(n, 3);
    for (int q = 0; q < n; ++q) qc.ry(PI * (q + 1) / (n + 2), q);
    qc.measure(0, 0);
    qc.ry(0.7, 0);
    qc.measure(0, 1);
    qc.measure(n - 1, 2);
    return qc;
}

StatevectorSimulator simulator(std::uint64_t cap_mb, PrefixReuse reuse = PrefixReuse::Manual) {
    StatevectorSimulator sim;
    sim.options.fusion_enable = false;
    sim.options.max_memory_mb = cap_mb;
    sim.options.prefix_reuse = reuse;
    return sim;
}

}  // namespace

TEST(V11321MemoryBudget, ARunBetweenOneStateAndTwoCountsWhatAnyRunDoes) {
    const std::uint64_t cap = covering_mib(run_bytes(kQubits, kShots));
    ASSERT_LT(cap * kMiB, 2 * state_bytes(kQubits)) << "the cap has room for two states";
    const QuantumCircuit qc = per_shot_circuit(kQubits);
    const auto free = simulator(NO_MEMORY_CAP).run(qc, kShots, kSeed);
    const auto rerun = simulator(NO_MEMORY_CAP, PrefixReuse::Off).run(qc, kShots, kSeed);
    const auto capped = simulator(cap).run(qc, kShots, kSeed);
    EXPECT_EQ(capped.counts, free.counts);
    EXPECT_EQ(capped.counts, rerun.counts);
    EXPECT_TRUE(same_bits(capped.final_state, free.final_state));
    EXPECT_TRUE(same_bits(capped.final_state, rerun.final_state));
}

// A team of two needs one more state. Below two states the run holds no
// snapshot, at two it does, and neither leaves room for the second thread's.
TEST(V11321MemoryBudget, ASnapshotIsKeptOnlyWhereItFitsBesideTheState) {
    if (hw::available_threads() < 2) GTEST_SKIP() << "a team of two needs two threads";
    const std::uint64_t alone = run_bytes(kQubits, kShots);
    const std::uint64_t state = state_bytes(kQubits);
    const QuantumCircuit qc = per_shot_circuit(kQubits);
    struct Case {
        std::uint64_t cap_mb;
        PrefixReuse reuse;
        std::uint64_t held;
    };
    for (const Case& c : {Case{covering_mib(alone), PrefixReuse::Manual, alone},
                          Case{covering_mib(alone + state), PrefixReuse::Manual, alone + state},
                          Case{covering_mib(alone), PrefixReuse::Off, alone}}) {
        SCOPED_TRACE(testing::Message() << "a cap of " << c.cap_mb << " MiB");
        ASSERT_LT(c.cap_mb * kMiB, c.held + state);
        StatevectorSimulator sim = simulator(c.cap_mb, c.reuse);
        sim.options.max_parallel_shots = 2;
        sim.options.shot_memory = ShotMemory::Exact;
        (void)take_failed_run();
        const auto refused = v11311::thrown<InvalidArgument>([&] { (void)sim.run(qc, kShots, kSeed); });
        ASSERT_TRUE(refused.has_value());
        const std::string message = refused->what();
        EXPECT_TRUE(v11311::contains(message, "need " + bytes_text(state) + " beside the " +
                                                  bytes_text(c.held) + " the run holds, over the cap of " +
                                                  bytes_text(c.cap_mb * kMiB)))
            << message;
        EXPECT_FALSE(take_failed_run().has_value()) << "refused after the run had begun";
    }
}

TEST(V11321MemoryBudget, OneMoreQubitUnderTheSameCapIsRefused) {
    const std::uint64_t cap = covering_mib(run_bytes(kQubits, kShots));
    const std::uint64_t need = run_bytes(kQubits + 1, kShots);
    ASSERT_GT(need, cap * kMiB);
    EXPECT_NO_THROW((void)simulator(cap).run(per_shot_circuit(kQubits), kShots, kSeed));
    (void)take_failed_run();
    const auto refused = v11311::thrown<InvalidArgument>(
        [&] { (void)simulator(cap).run(per_shot_circuit(kQubits + 1), kShots, kSeed); });
    ASSERT_TRUE(refused.has_value());
    const std::string message = refused->what();
    EXPECT_TRUE(v11311::contains(message, "the run needs " + bytes_text(need) +
                                              " for its state buffers, over the cap of " +
                                              bytes_text(cap * kMiB)))
        << message;
    EXPECT_FALSE(take_failed_run().has_value()) << "refused after the run had begun";
}

// The working state becomes the result's, so the next run of that width has to
// build its own: the first result keeps its amplitudes, and both are right.
TEST(V11321MemoryBudget, TheStateHandedOverIsTheCallersOwn) {
    constexpr int kWidth = 15;
    const auto circuit = [](double angle) {
        QuantumCircuit qc(kWidth, 0);
        for (int q = 0; q < kWidth; ++q) qc.ry(angle + 0.1 * q, q);
        for (int q = 0; q + 1 < kWidth; ++q) qc.cx(q, q + 1);
        return qc;
    };
    const auto evolved = [&](double angle) {
        Statevector s(kWidth);
        StatevectorSimulator().simulate_circuit(s, circuit(angle));
        return s;
    };
    const Statevector first_state = evolved(0.3);
    const Statevector second_state = evolved(1.1);
    ASSERT_FALSE(same_bits(first_state, second_state));
    for (const int shots : {0, 100}) {
        SCOPED_TRACE(testing::Message() << shots << " shots");
        const std::uint64_t cap = covering_mib(run_bytes(kWidth, shots));
        auto first = simulator(cap).run(circuit(0.3), shots, kSeed);
        const auto second = simulator(cap).run(circuit(1.1), shots, kSeed);
        EXPECT_TRUE(same_bits(first.final_state, first_state));
        EXPECT_TRUE(same_bits(second.final_state, second_state));
        EXPECT_NE(first.final_state.real_parts, second.final_state.real_parts);
        // Writing to a result reaches no later run.
        first.final_state.initialize();
        EXPECT_TRUE(same_bits(simulator(cap).run(circuit(1.1), shots, kSeed).final_state, second_state));
    }
}
