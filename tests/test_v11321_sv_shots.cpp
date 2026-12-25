// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the statevector simulator's shot loop: a seeded run gives the same
// counts, final state and failure record on every shot team, and the same
// counts whatever plan or policy it runs under.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/sv_sampler.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/observers.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using v11321::Shots;
using v11321::Sv;

namespace {

Sv merging() {
    Sv sim;
    sim.options.fusion_enable = true;
    sim.options.fusion_costs = v11321::merging_costs();
    return sim;
}

// Rotations, a measurement halfway, then a transform (gates that merge into
// diagonals) or a brickwork of two-qubit blocks.
QuantumCircuit priced_circuit(bool transform, int n) {
    QuantumCircuit qc(n, n);
    for (int q = 0; q < n; ++q) qc.ry(0.3 + 0.1 * q, q);
    qc.measure(0, 0);
    if (transform) {
        for (int q = n - 1; q >= 0; --q) {
            qc.h(q);
            for (int c = q - 1; c >= 0; --c) qc.cp(PI / std::ldexp(1.0, q - c), c, q);
        }
    } else {
        for (int d = 0; d < 6; ++d) {
            for (int q = d % 2; q + 1 < n; q += 2) {
                qc.u3(0.2 * (q + d + 1), 0.7 * d, 0.4 * q, q);
                qc.u3(0.5 * (q + 1), 0.3 * d, 0.9, q + 1);
                qc.cx(q, q + 1);
            }
        }
    }
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// Dense three-qubit passes, run once before the measurement, then a stretch of
// one-qubit gates to price for fusion. At fusion_max_qubit 2 no block is that
// wide, so only the run itself makes passes of class Dense3.
constexpr int kWidePasses = 24;
QuantumCircuit wide_passes_then_a_priced_stretch(int n) {
    // H on each of three qubits: entry (r, c) is negative where r and c share
    // an odd number of ones.
    std::vector<Complex128> hadamards;
    for (unsigned r = 0; r < 8; ++r)
        for (unsigned c = 0; c < 8; ++c)
            hadamards.emplace_back(std::popcount(r & c) % 2 != 0 ? -std::sqrt(0.125) : std::sqrt(0.125),
                                   0.0);
    QuantumCircuit qc(n, n);
    for (int i = 0; i < kWidePasses; ++i) {
        const int q = i % (n - 2);
        qc.unitary(hadamards, {q, q + 1, q + 2}, "hhh");
    }
    qc.measure(0, 0);
    for (int layer = 0; layer < 6; ++layer)
        for (int q = 0; q < n; ++q) qc.h(q);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// How many passes of a class got `team` threads.
std::uint64_t passes_on(const ExecutionReport& report, const std::string& pass_class, int team) {
    for (const KernelTeamUse& use : report.kernel_teams)
        if (use.pass_class == pass_class && static_cast<std::size_t>(team) < use.histogram.size())
            return use.histogram[static_cast<std::size_t>(team)];
    return 0;
}

}  // namespace

// =============================================================================
// V11321SvShots - one result on every shot team
// =============================================================================

TEST(V11321SvShots, EveryTeamGivesTheRunOfOneThread) {
    for (const PrefixReuse prefix : {PrefixReuse::Hardware, PrefixReuse::Off}) {
        Shots s;
        s.prefix = prefix;
        v11321::expect_same_on_every_team(Sv{}, v11321::measured_midway(8), s);
        v11321::expect_same_on_every_team(Sv{}, v11321::feedforward(), s);
        v11321::expect_same_on_every_team(Sv{}, v11321::with_resets(false), s);
        v11321::expect_same_on_every_team(Sv{}, v11321::reset_without_measure(4), s);
        v11321::expect_same_on_every_team(Sv{}, v11321::trajectory(5, 9), s);
    }
}

TEST(V11321SvShots, EveryTeamGivesTheRunOfOneThreadOnAFusedPlan) {
    v11321::expect_same_on_every_team(merging(), v11321::measured_midway(8));
    v11321::expect_same_on_every_team(merging(), v11321::with_resets(true));
}

TEST(V11321SvShots, EveryMemoryPolicyGivesTheRunOfOneThread) {
    std::vector<int> named = v11321::teams();
    std::erase(named, 1);
    for (const ShotMemory memory :
         {ShotMemory::FixedShare, ShotMemory::SerialIfShort, ShotMemory::Exact}) {
        Shots s;
        s.memory = memory;
        v11321::expect_same_on_every_team(
            Sv{}, v11321::measured_midway(5), s,
            memory == ShotMemory::Exact ? named : v11321::teams_beside_serial());
    }
}

TEST(V11321SvShots, NoPlanOrPolicyChangesTheCounts) {
    using Options = StatevectorSimulator::Options;
    constexpr std::uint64_t kSeed = 5;
    const int cores = v11321::available();
    std::vector<std::pair<std::string, Options>> variants;
    const auto add = [&](std::string name, auto&& change) {
        Options o;
        change(o);
        variants.emplace_back(std::move(name), o);
    };
    add("automatic", [](Options&) {});
    add("fusion_threshold 2", [](Options& o) { o.fusion_threshold = 2; });
    for (const int team : v11321::teams())
        add("team " + std::to_string(team), [&](Options& o) { o.max_parallel_shots = team; });
    if (cores >= 2) {
        add("Exact", [](Options& o) {
            o.max_parallel_shots = 2;
            o.shot_memory = ShotMemory::Exact;
        });
        add("FixedShare", [](Options& o) {
            o.max_parallel_shots = 2;
            o.shot_memory = ShotMemory::FixedShare;
        });
        add("two threads", [](Options& o) { o.max_parallel_threads = 2; });
    }
    add("grain rule", [](Options& o) { o.min_amplitudes_per_thread = 512; });
    for (const TeamSettling settling : {TeamSettling::Auto, TeamSettling::FirstCall,
                                        TeamSettling::Off, TeamSettling::Adaptive})
        add("settling " + std::to_string(static_cast<int>(settling)),
            [&](Options& o) { o.team_settling = settling; });
    add("no snapshot", [](Options& o) { o.prefix_reuse = PrefixReuse::Off; });

    const auto cloning = [] {
        RunPlan plan;
        plan.options.fusion = RunPlan::Options::Fusion::Keep;
        plan.observations.observe(Anchor::at_end(), std::make_shared<ProbabilityObserver>());
        return plan;
    };
    const auto not_cloning = [] {
        RunPlan plan;
        plan.options.fusion = RunPlan::Options::Fusion::Keep;
        plan.observations.observe(Anchor::at_end(), std::make_shared<StateObserver>());
        return plan;
    };

    for (const bool transform : {true, false}) {
        for (const int n : {3, 8, 12, 14}) {
            const QuantumCircuit qc = priced_circuit(transform, n);
            for (const int shots : n > 8 ? std::vector<int>{60} : std::vector<int>{2, 60, 700}) {
                StatevectorSimulator plain;
                plain.options.fusion_enable = false;
                plain.options.max_parallel_shots = 1;
                const auto want = v11321::sorted(plain.run(qc, shots, kSeed).counts);
                for (const auto& [name, options] : variants) {
                    SCOPED_TRACE(name + (transform ? ", transform" : ", brickwork") + ", n " +
                                 std::to_string(n) + ", " + std::to_string(shots) + " shots");
                    StatevectorSimulator sim;
                    sim.options = options;
                    // Twice: a circuit's second run may take a plan or a team
                    // the first one timed.
                    for (int call = 0; call < 2; ++call)
                        EXPECT_EQ(v11321::sorted(sim.run(qc, shots, kSeed).counts), want);
                    EXPECT_EQ(v11321::sorted(sim.run(qc, shots, kSeed, cloning()).counts), want);
                    if (shots <= 60) {
                        EXPECT_EQ(v11321::sorted(sim.run(qc, shots, kSeed, not_cloning()).counts),
                                  want);
                    }
                }
            }
        }
    }
}

// =============================================================================
// V11321SvShots - what pricing a plan leaves behind
// =============================================================================
// The plan of a run whose shots go one to a thread is priced on one thread, and
// everything after the pricing has the run's own teams again.

TEST(V11321SvShots, PricingAPlanOnOneThreadLeavesTheTeamsAlone) {
    const int cores = v11321::available();
    if (cores < 2) GTEST_SKIP() << "needs two threads";
    StatevectorSimulator sim;
    // Regions that cost next to nothing: every pass is cheapest on every thread.
    sim.options.threading_costs = v11321::costs_with(1e-12, 1e-9);
    sim.options.fusion_max_qubit = 2;
    sim.options.max_parallel_shots = 2;
    const auto shared = sim.run(wide_passes_then_a_priced_stretch(12), 40, 5);
    EXPECT_EQ(shared.execution.shot_threads, 2);
    EXPECT_EQ(passes_on(shared.execution, "Dense3", cores),
              static_cast<std::uint64_t>(kWidePasses));
}

// The same of the next run, on another width, whether the one before completed
// or threw: under a team model, and under the grain rule, where the pricing
// holds the threads to one instead. A guard: each run makes its own model, and
// no change of a line leaves one behind.
TEST(V11321SvShots, TheNextRunHasItsOwnTeams) {
    const int cores = v11321::available();
    if (cores < 2) GTEST_SKIP() << "needs two threads";
    for (const bool grain_rule : {false, true}) {
        for (const bool fails : {false, true}) {
            SCOPED_TRACE(std::string(grain_rule ? "grain rule" : "team model") +
                         (fails ? ", the first run throws" : ", the first run completes"));
            StatevectorSimulator sim;
            sim.options.max_parallel_shots = 2;
            if (grain_rule) sim.options.min_amplitudes_per_thread = 1;
            else sim.options.threading_costs = v11321::costs_with(1e-12, 1e-9);
            QuantumCircuit qc = priced_circuit(false, 12);
            if (fails) {
                v11321::poison(qc, 0);
                ASSERT_TRUE(v11321::record_of<RuntimeFailure>([&] {
                                (void)sim.run(qc, 40, 5, v11321::unsaved());
                            }).has_value());
            } else {
                (void)sim.run(qc, 40, 5);
            }
            const auto next = sim.run(v11321::terminal(11), 40, 5);
            EXPECT_EQ(next.execution.threads_available, static_cast<std::size_t>(cores));
            if (grain_rule) continue;
            int narrowest = cores;
            for (const KernelTeamUse& use : next.execution.kernel_teams)
                narrowest = std::min(narrowest, use.min_team);
            EXPECT_EQ(narrowest, cores);
        }
    }
}

// =============================================================================
// V11321SvShots - failures and refusals
// =============================================================================

TEST(V11321SvShots, AFailingShotLeavesTheRecordOfOneThread) {
    v11321::expect_same_failure_on_every_team(Sv{});
    Shots s;
    s.prefix = PrefixReuse::Off;
    v11321::expect_same_failure_on_every_team(Sv{}, s);
}

TEST(V11321SvShots, AFinalStateRefusedNamesTheLastShot) {
    v11321::expect_the_final_check_names_the_last_shot(Sv{});
}

TEST(V11321SvShots, AFailureAfterTheSamplingKeepsTheShotsDrawn) {
    v11321::expect_a_failure_after_sampling_keeps_the_shots(Sv{}, v11321::terminal(4));
    QuantumCircuit unmeasured(4, 0);
    v11321::rotations(unmeasured, 0);
    v11321::expect_a_failure_after_sampling_keeps_the_shots(Sv{}, unmeasured);
}

TEST(V11321SvShots, AFailureOfARunOfNoShotsRecordsNone) {
    v11321::expect_a_failure_without_shots_records_none(Sv{}, v11321::trajectory(4, 4));
    v11321::expect_a_failure_without_shots_records_none(Sv{}, v11321::terminal(4));
}

TEST(V11321SvShots, ATeamThatCannotBeIsRefusedBeforeTheFirstGate) {
    v11321::expect_a_negative_team_refused(Sv{}, v11321::trajectory(3, 3));
    v11321::expect_a_negative_team_refused(Sv{}, v11321::terminal(3));
    v11321::expect_exact_without_a_team_refused(Sv{}, v11321::trajectory(3, 3));
}

TEST(V11321SvShots, ACapTooShortForTwoStates) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    constexpr int kQubits = 17;
    constexpr int kShots = 2;
    const std::uint64_t dim = std::uint64_t{1} << kQubits;
    const std::uint64_t state = detail::complex_bytes(dim);
    const std::uint64_t held =
        state + detail::StateSampler::scratch_bytes(static_cast<std::size_t>(dim), kShots);
    // One state and a half: room for the sampler, none for a second state or
    // a snapshot.
    v11321::expect_a_short_cap_answered(Sv{}, v11321::measured_midway(kQubits), kShots,
                                        (state + state / 2) >> 20, held, state);
    v11321::expect_an_uncloned_observer_needs_no_room(Sv{}, v11321::measured_midway(kQubits),
                                                      (state + state / 2) >> 20);
}
