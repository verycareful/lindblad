// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - what a run says it was given: ExecutionReport on the four
// simulators and through LocalBackend.
//
// No team size is expected of a measured model: a report is held to the limit in
// force and to itself. Where a test needs a team decided, it sets the costs.

#include <gtest/gtest.h>

#include "lindblad/backends/local_backend.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace lindblad;
using backends::LocalBackend;
using v11321::Clifford;
using v11321::Dm;
using v11321::Mps;
using v11321::Shots;
using v11321::Sv;

namespace {

// Costs under which every pass and every shot loop takes the widest team.
ThreadingCosts free_regions() { return v11321::costs_with(1e-15, 1e-6); }

template <class Sim>
constexpr bool kThreadsGates = std::is_same_v<Sim, Sv> || std::is_same_v<Sim, Dm>;

const std::vector<std::string>& classes_of(const std::string& simulator) {
    static const std::vector<std::string> sv = {"Gate",   "Diagonal", "Dense1", "Dense2",
                                                "Dense3", "Dense4",   "Dense5", "Dense6"};
    static const std::vector<std::string> dm = {"Ket1",     "Ket2",     "Ket3",     "Bra1",
                                                "Bra2",     "Bra3",     "Superop1", "Superop2",
                                                "Superop3", "Permute",  "Phase",    "Trace"};
    return simulator == Sv::name ? sv : dm;
}

// What holds of any report: each class once and in order, its own figures
// adding up, and no team above the threads the run had.
void expect_a_report(const ExecutionReport& r, const std::string& simulator, std::size_t threads) {
    EXPECT_EQ(r.threads_available, threads);
    const std::vector<std::string>& order = classes_of(simulator);
    auto next = order.begin();
    for (const KernelTeamUse& use : r.kernel_teams) {
        SCOPED_TRACE(use.pass_class);
        const auto at = std::find(next, order.end(), use.pass_class);
        ASSERT_NE(at, order.end()) << "unknown, listed twice or out of order";
        next = at + 1;
        EXPECT_GE(use.decisions, 1u);
        EXPECT_GE(use.min_team, 1);
        EXPECT_LE(use.min_team, use.max_team);
        EXPECT_LE(static_cast<std::size_t>(use.max_team), threads);
        EXPECT_EQ(std::accumulate(use.histogram.begin(), use.histogram.end(), std::uint64_t{0}),
                  use.decisions);
        for (std::size_t t = 0; t < use.histogram.size(); ++t) {
            if (use.histogram[t] == 0) continue;
            EXPECT_GE(t, static_cast<std::size_t>(use.min_team));
            EXPECT_LE(t, static_cast<std::size_t>(use.max_team));
        }
        ASSERT_LT(static_cast<std::size_t>(use.max_team), use.histogram.size());
        EXPECT_GT(use.histogram[static_cast<std::size_t>(use.min_team)], 0u);
        EXPECT_GT(use.histogram[static_cast<std::size_t>(use.max_team)], 0u);
        EXPECT_LE(use.grain_fallbacks, use.decisions);
        EXPECT_LE(use.packed + use.spread, use.decisions);
    }
    EXPECT_LE(static_cast<std::size_t>(r.shot_threads), threads);
    EXPECT_LE(static_cast<std::size_t>(r.threads_per_shot), threads);
    EXPECT_LE(static_cast<std::size_t>(r.sampling_threads), threads);
}

bool same_costs(const ThreadingCosts& a, const ThreadingCosts& b) {
    return a.team_sizes == b.team_sizes && a.region_seconds == b.region_seconds &&
           a.in_cache.streaming == b.in_cache.streaming && a.shared.dense == b.shared.dense;
}

const KernelTeamUse* use_of(const ExecutionReport& r, const std::string& name) {
    for (const KernelTeamUse& use : r.kernel_teams)
        if (use.pass_class == name) return &use;
    return nullptr;
}

QuantumCircuit circuit_of(bool sampled_shot_by_shot) {
    return sampled_shot_by_shot ? v11321::trajectory(5, 5) : v11321::terminal(5);
}

}  // namespace

template <class Sim>
class V11321ExecutionReportOf : public ::testing::Test {};
using Simulators = ::testing::Types<Sv, Dm, Clifford, Mps>;
class SimulatorNames {
public:
    template <class Sim>
    static std::string GetName(int) {
        if (std::is_same_v<Sim, Sv>) return "Statevector";
        if (std::is_same_v<Sim, Dm>) return "DensityMatrix";
        if (std::is_same_v<Sim, Clifford>) return "Clifford";
        return "Mps";
    }
};
TYPED_TEST_SUITE(V11321ExecutionReportOf, Simulators, SimulatorNames);

// =============================================================================
// Every simulator
// =============================================================================

TYPED_TEST(V11321ExecutionReportOf, TheThreadsAvailableAreTheLimitInForce) {
    for (const bool by_shot : {false, true})
        for (const int shots : {0, 1300}) {
            const QuantumCircuit qc = circuit_of(by_shot);
            const std::size_t all = hw::available_threads();
            expect_a_report(TypeParam{}.run(qc, shots, 3, {}).execution, TypeParam::name, all);
            for (const int cap : v11321::teams()) {
                SCOPED_TRACE("cap " + std::to_string(cap) + ", " + std::to_string(shots) + " shots");
                Shots s;
                s.max_threads = cap;
                expect_a_report(TypeParam{}.run(qc, shots, 3, s).execution, TypeParam::name,
                                static_cast<std::size_t>(cap));
#ifdef _OPENMP
                // The caller's own limit, with none in the options.
                const detail::ScopedThreadCap held(cap, "V11321ExecutionReport");
                expect_a_report(TypeParam{}.run(qc, shots, 3, {}).execution, TypeParam::name,
                                static_cast<std::size_t>(cap));
#endif
            }
        }
}

TYPED_TEST(V11321ExecutionReportOf, OneThreadMeansNoTeamAnywhere) {
    Shots s;
    s.max_threads = 1;
    for (const bool by_shot : {false, true})
        for (const int team : {0, 4}) {
            s.team = team;
            const ExecutionReport r = TypeParam{}.run(circuit_of(by_shot), 1300, 3, s).execution;
            EXPECT_EQ(r.threads_available, 1u);
            for (const KernelTeamUse& use : r.kernel_teams) EXPECT_EQ(use.max_team, 1);
            EXPECT_EQ(r.shot_threads, by_shot ? 1 : 0);
            EXPECT_EQ(r.threads_per_shot, by_shot ? 1 : 0);
            EXPECT_LE(r.sampling_threads, 1);
        }
}

TYPED_TEST(V11321ExecutionReportOf, TheShotFieldsAreTheTeamThatRan) {
    const auto run = [](bool by_shot, int team) {
        Shots s;
        s.team = team;
        return TypeParam{}.run(circuit_of(by_shot), 1300, 3, s).execution;
    };
    const ExecutionReport serial = run(true, 1);
    EXPECT_EQ(serial.shot_threads, 1);
    EXPECT_EQ(static_cast<std::size_t>(serial.threads_per_shot),
              kThreadsGates<TypeParam> ? hw::available_threads() : 1);
    EXPECT_EQ(serial.sampling_threads, 0);
    EXPECT_EQ(serial.sampling_settling, TeamSettlingStatus::Unsupported);
    EXPECT_EQ(serial.sampling_candidates, 0);

    const ExecutionReport sampled = run(false, 1);
    EXPECT_EQ(sampled.shot_threads, 0) << "one state served every shot";
    EXPECT_EQ(sampled.threads_per_shot, 0);
    if (hw::available_threads() < 2) return;
    const ExecutionReport shared = run(true, 2);
    if (TypeParam::counts_idle_threads) {
        EXPECT_EQ(shared.shot_threads, 2);
    } else {
        EXPECT_LE(shared.shot_threads, 2);
        EXPECT_GE(shared.shot_threads, 1);
    }
    EXPECT_EQ(shared.threads_per_shot, 1);
}

TYPED_TEST(V11321ExecutionReportOf, ARunOfNoShotsReportsNoSampling) {
    for (const bool by_shot : {false, true}) {
        const ExecutionReport r = TypeParam{}.run(circuit_of(by_shot), 0, 3, {}).execution;
        EXPECT_EQ(r.sampling_threads, 0);
        EXPECT_EQ(r.sampling_settling, TeamSettlingStatus::Unsupported);
        EXPECT_EQ(r.sampling_candidates, 0);
    }
    const ExecutionReport terminal = TypeParam{}.run(circuit_of(false), 0, 3, {}).execution;
    EXPECT_EQ(terminal.shot_threads, 0);
    EXPECT_EQ(terminal.threads_per_shot, 0);
}

TYPED_TEST(V11321ExecutionReportOf, ARunOfNoShotsWalkedNone) {
    // It evolves its state once, whatever its circuit measures on the way, and
    // both fields are 0 for such a run (ExecutionReport in types.hpp).
    const ExecutionReport r = TypeParam{}.run(circuit_of(true), 0, 3, {}).execution;
    EXPECT_EQ(r.shot_threads, 0);
    EXPECT_EQ(r.threads_per_shot, 0);
}

TYPED_TEST(V11321ExecutionReportOf, SetCostsAreReportedWhenTheyDecided) {
    if (hw::llc_bytes() == 0) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    TypeParam sim;
    sim.options.threading_costs = free_regions();
    const QuantumCircuit qc = circuit_of(true);
    const auto run = [&](int team) {
        Shots s;
        s.team = team;
        return sim.run(qc, 1300, 3, s).execution;
    };
    const ExecutionReport automatic = run(0);
    if (hw::available_threads() > 1) {
        ASSERT_TRUE(automatic.threading_costs.has_value());
        EXPECT_TRUE(same_costs(*automatic.threading_costs, sim.options.threading_costs));
    }
    // A named shot team leaves the costs to the gates, where the gates have teams.
    EXPECT_EQ(run(1).threading_costs.has_value(), kThreadsGates<TypeParam>);
    EXPECT_FALSE(TypeParam{}.run(qc, 1300, 3, {}).execution.threading_costs.has_value())
        << "nobody set any";
    if constexpr (kThreadsGates<TypeParam>) {
        // A grain decides without them.
        sim.options.min_amplitudes_per_thread = 1;
        EXPECT_FALSE(run(0).threading_costs.has_value());
    }
}

// =============================================================================
// The two whose gates run across threads
// =============================================================================

template <class Sim>
class V11321TeamReportOf : public ::testing::Test {};
using ThreadedSimulators = ::testing::Types<Sv, Dm>;
TYPED_TEST_SUITE(V11321TeamReportOf, ThreadedSimulators, SimulatorNames);

TYPED_TEST(V11321TeamReportOf, SetCostsGiveTheTeamsReported) {
    if (hw::llc_bytes() == 0) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    QuantumCircuit qc(6, 0);
    v11321::rotations(qc, 1);
    for (const auto& [costs, wide] :
         {std::pair{free_regions(), true}, std::pair{v11321::costs_with(1e3, 1e-9), false}})
        for (const int cap : v11321::teams()) {
            SCOPED_TRACE("cap " + std::to_string(cap));
            TypeParam sim;
            sim.options.threading_costs = costs;
            Shots s;
            s.max_threads = cap;
            const ExecutionReport r = sim.run(qc, 0, 3, s).execution;
            EXPECT_EQ(r.team_rule, TeamRule::Auto);
            EXPECT_EQ(r.team_settling, TeamSettlingStatus::PinnedCosts);
            ASSERT_FALSE(r.kernel_teams.empty());
            // The team chosen: a pass with fewer units of work than that starts
            // fewer threads.
            int widest = 0;
            for (const KernelTeamUse& use : r.kernel_teams) {
                widest = std::max(widest, use.max_team);
                EXPECT_EQ(use.grain_fallbacks, 0u) << use.pass_class;
                EXPECT_EQ(use.packed + use.spread, 0u) << "costs place no team";
            }
            EXPECT_EQ(widest, wide ? cap : 1);
        }
}

TYPED_TEST(V11321TeamReportOf, AGrainIsReportedAndChangesNoBit) {
    for (const bool by_shot : {false, true}) {
        QuantumCircuit qc = v11321::measured_midway(7);
        if (!by_shot) {
            qc = QuantumCircuit(7, 7);
            v11321::rotations(qc, 2);
            for (int q = 0; q < 7; ++q) qc.measure(q, q);
        }
        const auto automatic = TypeParam{}.run(qc, 300, 3, {});
        EXPECT_EQ(automatic.execution.team_rule, TeamRule::Auto);
        EXPECT_FALSE(automatic.execution.kernel_teams.empty());
        EXPECT_EQ(automatic.execution.parallel_grain,
                  (std::is_same_v<TypeParam, Sv> ? DEFAULT_MIN_AMPLITUDES_PER_THREAD : 0u));
        for (const std::size_t grain : {std::size_t{1}, std::size_t{16}, std::size_t{1} << 40}) {
            SCOPED_TRACE("grain " + std::to_string(grain));
            TypeParam sim;
            sim.options.min_amplitudes_per_thread = grain;
            const auto got = sim.run(qc, 300, 3, {});
            EXPECT_EQ(got.execution.team_rule, TeamRule::Grain);
            EXPECT_EQ(got.execution.parallel_grain, grain);
            EXPECT_EQ(got.execution.team_settling, TeamSettlingStatus::GrainRule);
            v11321::expect_same_run(got, automatic);
        }
    }
}

// =============================================================================
// Pass classes
// =============================================================================

TEST(V11321ExecutionReport, TheDensityMatrixNamesItsPasses) {
    QuantumCircuit qc(4, 4);
    v11321::rotations(qc, 0);
    const std::vector<Complex128> eight = [] {
        // A three-qubit Hadamard, dense in every entry.
        std::vector<Complex128> m;
        for (unsigned r = 0; r < 8; ++r)
            for (unsigned c = 0; c < 8; ++c)
                m.emplace_back((std::popcount(r & c) % 2 == 0 ? 1.0 : -1.0) / std::sqrt(8.0), 0.0);
        return m;
    }();
    qc.unitary(eight, {2, 0, 3});
    qc.x(1);
    qc.mcp(0.4, {0, 1, 2});
    Dm sim;
    sim.noise.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.02, 2), "cx");
    sim.noise.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.02), "x");
    const ExecutionReport r = sim.run(qc, 0, 3, {}).execution;
    expect_a_report(r, Dm::name, hw::available_threads());
    for (const char* name : {"Ket1", "Bra1", "Superop1", "Superop2", "Ket3", "Bra3"})
        EXPECT_NE(use_of(r, name), nullptr) << name;
    EXPECT_EQ(use_of(r, "Superop3"), nullptr) << "no channel acts on three qubits";
    // One gate on three qubits: one pass on each side.
    if (const KernelTeamUse* ket = use_of(r, "Ket3")) {
        EXPECT_EQ(ket->decisions, 1u);
    }
    if (const KernelTeamUse* channel = use_of(r, "Superop2")) {
        EXPECT_EQ(channel->decisions, 3u) << "one for each cx";
    }
}

TEST(V11321ExecutionReport, AFusedRunNamesItsBlocks) {
    QuantumCircuit qc(8, 0);
    for (int layer = 0; layer < 3; ++layer) v11321::rotations(qc, layer);
    qc.cp(0.3, 0, 7);
    StatevectorSimulator sim;
    sim.options.fusion_enable = false;
    const ExecutionReport plain = sim.run(qc, 0, 3).execution;
    expect_a_report(plain, Sv::name, hw::available_threads());
    EXPECT_NE(use_of(plain, "Gate"), nullptr);
    EXPECT_NE(use_of(plain, "Diagonal"), nullptr) << "the controlled phase";

    sim.options.fusion_enable = true;
    sim.options.fusion_costs = v11321::merging_costs();
    const ExecutionReport fused = sim.run(qc, 0, 3).execution;
    expect_a_report(fused, Sv::name, hw::available_threads());
    const auto blocks = [](const ExecutionReport& r) {
        std::uint64_t n = 0;
        for (const char* name : {"Dense3", "Dense4", "Dense5"})
            if (const KernelTeamUse* use = use_of(r, name)) n += use->decisions;
        return n;
    };
    EXPECT_GT(blocks(fused), blocks(plain));
}

// =============================================================================
// Simulators whose gates run on one thread
// =============================================================================

TEST(V11321ExecutionReport, WhereNoGateIsThreadedTheReportSaysSo) {
    const auto check = [](const auto& sim) {
        SCOPED_TRACE(sim.name);
        for (const bool by_shot : {false, true})
            for (const int shots : {0, 300}) {
                const ExecutionReport r = sim.run(circuit_of(by_shot), shots, 3, {}).execution;
                EXPECT_EQ(r.team_rule, TeamRule::None);
                EXPECT_EQ(r.placement, PlacementStatus::Unsupported);
                EXPECT_EQ(r.team_settling, TeamSettlingStatus::Unsupported);
                EXPECT_EQ(r.settling_candidates, 0);
                EXPECT_TRUE(r.kernel_teams.empty());
                EXPECT_EQ(r.placement_moves + r.placement_releases + r.placement_failures, 0u);
                EXPECT_FALSE(r.placement_per_core);
            }
    };
    check(Clifford{});
    check(Mps{});
}

// =============================================================================
// Through LocalBackend
// =============================================================================

TEST(V11321ExecutionReport, TheBackendHandsOnTheReport) {
    struct Reached {
        LocalBackend::SimType type;
        const char* name;
        TeamRule rule;
    };
    const QuantumCircuit qc = circuit_of(true);
    for (const Reached& to : {Reached{LocalBackend::SimType::STATEVECTOR, Sv::name, TeamRule::Auto},
                              Reached{LocalBackend::SimType::DENSITY_MATRIX, Dm::name, TeamRule::Auto},
                              Reached{LocalBackend::SimType::CLIFFORD, Clifford::name, TeamRule::None},
                              Reached{LocalBackend::SimType::MPS, Mps::name, TeamRule::None},
                              // A Clifford circuit without noise.
                              Reached{LocalBackend::SimType::AUTO, Clifford::name, TeamRule::None}})
        for (const int cap : v11321::teams()) {
            SCOPED_TRACE(std::string(to.name) + ", cap " + std::to_string(cap));
            LocalBackend::Config config;
            config.simulator = to.type;
            config.max_parallel_threads = cap;
            config.max_parallel_shots = 1;
            const ExecutionReport r = LocalBackend(config).run(qc, 300, 3).execution;
            expect_a_report(r, to.name, static_cast<std::size_t>(cap));
            EXPECT_EQ(r.team_rule, to.rule);
            EXPECT_EQ(r.shot_threads, 1);
            EXPECT_EQ(r.kernel_teams.empty(), to.rule == TeamRule::None);
        }
}
