// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - a circuit's team settled through the simulators
// (Options::team_settling, ExecutionReport::team_settling).
//
// What a circuit is settled on is kept for the process, so this suite is in
// lindblad_process_tests, and every test runs circuits no other runs: the shot
// count is part of what tells two circuits apart, and each has its own.
//
// Which team wins is this machine's affair and nothing here expects one. A
// clock is read only to stop waiting for a status.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lindblad;
using v11321::Clifford;
using v11321::Dm;
using v11321::Mps;
using v11321::Shots;
using v11321::Sv;
using S = TeamSettlingStatus;

namespace {

using Clock = std::chrono::steady_clock;

// The longest a test waits for a status. Settling takes seconds at most, and
// an Adaptive circuit twenty times what its settling took.
constexpr std::chrono::seconds kPatience(240);

constexpr std::uint64_t kSeed = 17;

// Threads as OpenMP gives them, not as the library counts them.
int openmp_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// A circuit of `n` qubits measured at the end. `turn` moves every angle and
// nothing else.
QuantumCircuit measured_at_the_end(int n, double turn = 0.0) {
    QuantumCircuit qc(n, n);
    for (int layer = 0; layer < 3; ++layer) {
        for (int q = 0; q < n; ++q)
            qc.ry(PI * (q + 1 + layer) / (n + 2) + turn, q).rz(0.3 + 0.1 * q + turn, q);
        for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
    }
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

template <class Sim>
Sim simulator(TeamSettling mode) {
    Sim sim;
    sim.options.team_settling = mode;
    if constexpr (std::is_same_v<Sim, Dm>)
        sim.noise.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.02), "ry");
    return sim;
}

// The narrowest register the sweep leaves more than one team for, or 0. Two
// threads are at most about twice as fast as one, so with two there is one.
template <class Sim>
int width_to_settle() {
    static const int width = [] {
        const bool dm = std::is_same_v<Sim, Dm>;
        const Sim sim = simulator<Sim>(TeamSettling::Off);
        for (int n = dm ? 5 : 10; n <= (dm ? 9 : 18); ++n)
            if (sim.run(measured_at_the_end(n), 1, kSeed, {}).execution.settling_candidates > 1)
                return n;
        return 0;
    }();
    return width;
}

// The team of every pass over the state, or 0 when the passes had several. The
// run that settles allocates its state before it knows the winner, and clearing
// it is a pass on the sweep's team, so the settled team is read from the runs
// after it.
int team_of(const ExecutionReport& report) {
    int team = -1;
    for (const KernelTeamUse& use : report.kernel_teams) {
        if (use.min_team != use.max_team || (team >= 0 && team != use.max_team)) return 0;
        team = use.max_team;
    }
    return std::max(team, 0);
}

// How many passes the report counts, and how many of them ran on `team`.
std::uint64_t decisions_of(const ExecutionReport& report) {
    std::uint64_t n = 0;
    for (const KernelTeamUse& use : report.kernel_teams) n += use.decisions;
    return n;
}
std::uint64_t decisions_on(const ExecutionReport& report, int team) {
    std::uint64_t n = 0;
    for (const KernelTeamUse& use : report.kernel_teams)
        if (static_cast<std::size_t>(team) < use.histogram.size())
            n += use.histogram[static_cast<std::size_t>(team)];
    return n;
}

std::string name_of(S status) {
    switch (status) {
        case S::SettledNow: return "SettledNow";
        case S::Settled: return "Settled";
        case S::Kept: return "Kept";
        case S::Switched: return "Switched";
        case S::Pending: return "Pending";
        case S::Busy: return "Busy";
        case S::OneCandidate: return "OneCandidate";
        case S::ParallelShots: return "ParallelShots";
        case S::Off: return "Off";
        case S::GrainRule: return "GrainRule";
        case S::PinnedCosts: return "PinnedCosts";
        case S::InsideParallelRegion: return "InsideParallelRegion";
        case S::Unsupported: return "Unsupported";
        case S::NamedTeam: return "NamedTeam";
    }
    return "?";
}

// Whether a sweep that leaves one team at every width is expected here: in a
// coverage build the threads contend for the shared execution counters, and one
// thread can beat every team. In any other build it means that the sweep or its
// shortlist is broken.
#ifdef LINDBLAD_TEST_COVERAGE_BUILD
constexpr bool kOneTeamIsExpected = true;
#else
constexpr bool kOneTeamIsExpected = false;
#endif

#define EXPECT_STATUS(got, want) EXPECT_EQ(name_of(got), name_of(want))

}  // namespace

template <class Sim>
class V11321SettleRuns : public ::testing::Test {
protected:
    void SetUp() override {
        if (openmp_threads() < 2) GTEST_SKIP() << "one thread leaves no team to settle";
        width_ = width_to_settle<Sim>();
        if (kOneTeamIsExpected && width_ == 0)
            GTEST_SKIP() << "a coverage build, and the sweep left one team at every width";
        ASSERT_GT(width_, 0) << "the sweep left one team at every width";
    }
    int width_ = 0;
};
class SettlingNames {
public:
    template <class Sim>
    static std::string GetName(int) {
        return std::is_same_v<Sim, Sv> ? "Statevector" : "DensityMatrix";
    }
};
using Settling = ::testing::Types<Sv, Dm>;
TYPED_TEST_SUITE(V11321SettleRuns, Settling, SettlingNames);

// =============================================================================
// Auto, FirstCall and Off
// =============================================================================

TYPED_TEST(V11321SettleRuns, AutoIsPendingThenSettlesOnceAndKeepsItsTeam) {
    constexpr int kShots = 101;
    constexpr int kSettledRuns = 5;
    EXPECT_EQ(TypeParam{}.options.team_settling, TeamSettling::Auto) << "the default";
    const QuantumCircuit qc = measured_at_the_end(this->width_);
    const auto want = simulator<TypeParam>(TeamSettling::Off).run(qc, kShots, kSeed, {});
    const TypeParam sim = simulator<TypeParam>(TeamSettling::Auto);
    std::vector<std::string> seen;
    std::vector<int> teams;
    const auto t0 = Clock::now();
    while (teams.size() < kSettledRuns && Clock::now() - t0 < kPatience) {
        const auto got = sim.run(qc, kShots, kSeed, {});
        v11321::expect_same_run(got, want);
        EXPECT_GT(got.execution.settling_candidates, 1);
        const S status = got.execution.team_settling;
        if (seen.empty() || seen.back() != name_of(status)) seen.push_back(name_of(status));
        if (status == S::Settled)
            teams.push_back(team_of(got.execution));
        if (::testing::Test::HasFailure()) return;
    }
    EXPECT_EQ(seen, (std::vector<std::string>{"Pending", "SettledNow", "Settled"}));
    ASSERT_EQ(teams.size(), static_cast<std::size_t>(kSettledRuns)) << "not settled in time";
    EXPECT_GT(teams.front(), 0) << "the passes of one run had several teams";
    EXPECT_EQ(teams, std::vector<int>(teams.size(), teams.front()));
}

TYPED_TEST(V11321SettleRuns, FirstCallSettlesAtTheFirstRunAndRepeatsItsBits) {
    constexpr int kShots = 102;
    const QuantumCircuit qc = measured_at_the_end(this->width_);
    TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    // With the fusion plan, which follows the team it was priced on.
    if constexpr (std::is_same_v<TypeParam, Sv>) sim.options.fusion_enable = true;
    const auto first = sim.run(qc, kShots, kSeed, {});
    EXPECT_STATUS(first.execution.team_settling, S::SettledNow);
    EXPECT_GT(first.execution.settling_candidates, 1);
    int team = 0;
    for (int i = 0; i < 5; ++i) {
        const auto later = sim.run(qc, kShots, kSeed, {});
        EXPECT_STATUS(later.execution.team_settling, S::Settled);
        if (i == 0) team = team_of(later.execution);
        EXPECT_GT(team, 0) << "the passes of one run had several teams";
        EXPECT_EQ(team_of(later.execution), team);
        v11321::expect_same_run(later, first);
    }
    // Auto takes what FirstCall settled: only Adaptive has a team of its own.
    sim.options.team_settling = TeamSettling::Auto;
    const auto automatic = sim.run(qc, kShots, kSeed, {});
    EXPECT_STATUS(automatic.execution.team_settling, S::Settled);
    v11321::expect_same_run(automatic, first);
}

// The passes timed to choose the team are not the run's, whose report is that
// of the settled runs after it.
TYPED_TEST(V11321SettleRuns, TheRunThatSettlesReportsItsOwnPassesOnly) {
    constexpr int kShots = 109;
    const QuantumCircuit qc = measured_at_the_end(this->width_);
    for (const bool fused : {false, true}) {
        TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
        if constexpr (std::is_same_v<TypeParam, Sv>) sim.options.fusion_enable = fused;
        else if (fused) break;
        SCOPED_TRACE(fused ? "fused" : "as written");
        const auto first = sim.run(qc, kShots, kSeed, {});
        ASSERT_EQ(name_of(first.execution.team_settling), "SettledNow");
        const auto later = sim.run(qc, kShots, kSeed, {});
        ASSERT_EQ(name_of(later.execution.team_settling), "Settled");
        const int team = team_of(later.execution);
        ASSERT_GT(team, 0) << "a settled run's passes had several teams";
        // The clearing of the state, allocated before the team was settled, may
        // be on the sweep's team.
        const std::uint64_t elsewhere =
            decisions_of(first.execution) - decisions_on(first.execution, team);
        this->RecordProperty(fused ? "elsewhere_fused" : "elsewhere", static_cast<int>(elsewhere));
        EXPECT_LE(elsewhere, 1u);
        // Writing the initial state over the trial's is a pass a run on a new
        // buffer does not make.
        EXPECT_GE(decisions_of(first.execution), decisions_of(later.execution));
        EXPECT_LE(decisions_of(first.execution), decisions_of(later.execution) + 1);
    }
}

TYPED_TEST(V11321SettleRuns, OffNeverSettlesAndTakesNoSettledTeam) {
    constexpr int kShots = 103;
    const QuantumCircuit qc = measured_at_the_end(this->width_);
    const TypeParam off = simulator<TypeParam>(TeamSettling::Off);
    const auto before = off.run(qc, kShots, kSeed, {});
    EXPECT_STATUS(before.execution.team_settling, S::Off);
    const auto settled =
        simulator<TypeParam>(TeamSettling::FirstCall).run(qc, kShots, kSeed, {});
    EXPECT_STATUS(settled.execution.team_settling, S::SettledNow) << "Off had settled it";
    const auto after = off.run(qc, kShots, kSeed, {});
    EXPECT_STATUS(after.execution.team_settling, S::Off);
    EXPECT_EQ(team_of(after.execution), team_of(before.execution));
    // Without fusion every team gives the same bits.
    v11321::expect_same_run(settled, before);
    v11321::expect_same_run(after, before);
}

// =============================================================================
// Which circuits share a team
// =============================================================================

TYPED_TEST(V11321SettleRuns, NewAnglesUseTheSettledTeam) {
    constexpr int kShots = 104;
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    const auto first = sim.run(measured_at_the_end(this->width_), kShots, kSeed, {});
    EXPECT_STATUS(first.execution.team_settling, S::SettledNow);
    const int team = team_of(
        sim.run(measured_at_the_end(this->width_), kShots, kSeed, {}).execution);
    EXPECT_GT(team, 0);
    for (const double turn : {0.2, 1.1, -0.7}) {
        const QuantumCircuit turned = measured_at_the_end(this->width_, turn);
        const auto got = sim.run(turned, kShots, kSeed, {});
        EXPECT_STATUS(got.execution.team_settling, S::Settled);
        EXPECT_EQ(team_of(got.execution), team);
        // The run is of the circuit given, not of the one that was settled.
        v11321::expect_same_run(
            got, simulator<TypeParam>(TeamSettling::Off).run(turned, kShots, kSeed, {}));
    }
}

TYPED_TEST(V11321SettleRuns, AnotherStructureStartsAgain) {
    constexpr int kShots = 105;
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    const QuantumCircuit qc = measured_at_the_end(this->width_);
    ASSERT_EQ(name_of(sim.run(qc, kShots, kSeed, {}).execution.team_settling), "SettledNow");
    // One gate more, before the measurements.
    QuantumCircuit longer(this->width_, this->width_);
    longer.h(0);
    for (const Instruction& inst : qc.instructions) longer.instructions.push_back(inst);
    EXPECT_STATUS(sim.run(longer, kShots, kSeed, {}).execution.team_settling, S::SettledNow);
    EXPECT_STATUS(sim.run(qc, kShots + 1000, kSeed, {}).execution.team_settling, S::SettledNow)
        << "another shot count";
    EXPECT_STATUS(sim.run(qc, kShots, kSeed + 1, {}).execution.team_settling, S::Settled)
        << "a seed is no part of it";
}

TEST(V11321SettleRunsNoise, TheChannelsPlacesArePartOfADensityMatrixCircuit) {
    if (openmp_threads() < 2) GTEST_SKIP() << "one thread leaves no team to settle";
    const int n = width_to_settle<Dm>();
    if (kOneTeamIsExpected && n == 0)
        GTEST_SKIP() << "a coverage build, and the sweep left one team at every width";
    ASSERT_GT(n, 0);
    constexpr int kShots = 106;
    const QuantumCircuit qc = measured_at_the_end(n);
    const auto status = [&](double strength, const char* gate) {
        Dm sim;
        sim.options.team_settling = TeamSettling::FirstCall;
        sim.noise.add_all_qubit_quantum_error(NoiseChannels::depolarizing(strength), gate);
        return sim.run(qc, kShots, kSeed, {}).execution.team_settling;
    };
    EXPECT_STATUS(status(0.02, "ry"), S::SettledNow);
    EXPECT_STATUS(status(0.05, "ry"), S::Settled) << "a channel's strength is no part of it";
    EXPECT_STATUS(status(0.02, "rz"), S::SettledNow) << "a channel on other gates";
}

// =============================================================================
// Why a run is not settled
// =============================================================================

TYPED_TEST(V11321SettleRuns, EveryCauseIsNamed) {
    constexpr int kShots = 107;
    const QuantumCircuit qc = measured_at_the_end(this->width_);
    const TypeParam plain = simulator<TypeParam>(TeamSettling::FirstCall);
    {
        Shots s;
        s.max_threads = 1;
        const auto r = plain.run(qc, kShots, kSeed, s).execution;
        EXPECT_STATUS(r.team_settling, S::OneCandidate);
        EXPECT_EQ(r.settling_candidates, 1);
    }
    {
        TypeParam sim = plain;
        sim.options.min_amplitudes_per_thread = 4096;
        const auto r = sim.run(qc, kShots, kSeed, {}).execution;
        EXPECT_STATUS(r.team_settling, S::GrainRule);
        EXPECT_EQ(r.settling_candidates, 0);
    }
    {
        TypeParam sim = plain;
        sim.options.threading_costs = v11321::costs_with(1e-6, 1e-9);
        const auto r = sim.run(qc, kShots, kSeed, {}).execution;
        EXPECT_STATUS(r.team_settling, S::PinnedCosts);
        EXPECT_EQ(r.settling_candidates, 0);
    }
    {
        // Small states whose shots go one to a thread leave no shapes to weigh.
        const auto r = plain.run(v11321::trajectory(3, 3), 1300, kSeed, {}).execution;
        EXPECT_STATUS(r.team_settling, S::ParallelShots);
    }
#ifdef _OPENMP
    {
        // OpenMP would allow a nested team here: the library declines one.
        const int levels = omp_get_max_active_levels();
        omp_set_max_active_levels(2);
        std::optional<S> inside;
#pragma omp parallel num_threads(2)
#pragma omp single
        inside = plain.run(qc, kShots, kSeed, {}).execution.team_settling;
        omp_set_max_active_levels(levels);
        ASSERT_TRUE(inside.has_value());
        EXPECT_STATUS(*inside, S::InsideParallelRegion);
    }
#endif
    // None of these runs left anything behind for the circuit.
    EXPECT_STATUS(plain.run(qc, kShots, kSeed, {}).execution.team_settling, S::SettledNow);
}

TYPED_TEST(V11321SettleRuns, AnotherThreadsSettlingLeavesARunOnTheSweepsTeam) {
    // Two threads meet at the same new circuit. One settles it; the other finds
    // it Busy, or Settled when it came late, which is why more than one circuit
    // may be needed.
    constexpr int kFirstShots = 2000;
    constexpr int kTries = 50;
    const QuantumCircuit qc = measured_at_the_end(this->width_);
    bool busy = false;
    for (int i = 0; i < kTries && !busy; ++i) {
        const int shots = kFirstShots + i;
        const auto want = simulator<TypeParam>(TeamSettling::Off).run(qc, shots, kSeed, {});
        std::barrier together(2);
        std::vector<S> status(2, S::Unsupported);
        std::vector<v11321::Counts> counts(2);
        const auto run = [&](std::size_t t) {
            const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
            together.arrive_and_wait();
            const auto got = sim.run(qc, shots, kSeed, {});
            status[t] = got.execution.team_settling;
            counts[t] = v11321::sorted(got.counts);
        };
        std::thread other(run, 1);
        run(0);
        other.join();
        EXPECT_EQ(std::count(status.begin(), status.end(), S::SettledNow), 1)
            << name_of(status[0]) << ", " << name_of(status[1]);
        const S rest = status[0] == S::SettledNow ? status[1] : status[0];
        EXPECT_TRUE(rest == S::Busy || rest == S::Settled) << name_of(rest);
        for (const v11321::Counts& c : counts) EXPECT_EQ(c, v11321::sorted(want.counts));
        busy = rest == S::Busy;
        if (::testing::Test::HasFailure()) return;
    }
    EXPECT_TRUE(busy) << "no run met another thread's settling";
}

TEST(V11321SettleRunsUnsupported, SimulatorsWithoutThreadedGatesSettleNoTeamForThem) {
    for (const TeamSettling mode : {TeamSettling::Auto, TeamSettling::FirstCall, TeamSettling::Off,
                                    TeamSettling::Adaptive}) {
        SCOPED_TRACE(to_string(mode));
        for (const QuantumCircuit& qc : {v11321::terminal(4), v11321::trajectory(4, 4)}) {
            const auto c = simulator<Clifford>(mode).run(qc, 200, kSeed, {}).execution;
            const auto m = simulator<Mps>(mode).run(qc, 200, kSeed, {}).execution;
            EXPECT_STATUS(c.team_settling, S::Unsupported);
            EXPECT_STATUS(m.team_settling, S::Unsupported);
            EXPECT_EQ(c.settling_candidates, 0);
            EXPECT_EQ(m.settling_candidates, 0);
        }
    }
}

TEST(V11321SettleRunsUnsupported, ANamedTeamLeavesNothingToSettleForTheSampling) {
    const QuantumCircuit qc = v11321::terminal(4);
    Shots s;
    s.team = 1;
    const auto check = [&](const ExecutionReport& r) {
        EXPECT_STATUS(r.sampling_settling, S::NamedTeam);
        EXPECT_EQ(r.sampling_threads, 1);
        EXPECT_EQ(r.sampling_candidates, 0);
    };
    check(simulator<Dm>(TeamSettling::Auto).run(qc, 200, kSeed, s).execution);
    check(simulator<Clifford>(TeamSettling::Auto).run(qc, 200, kSeed, s).execution);
    // Wide enough that its shots are drawn along the chain, by a shot loop.
    check(simulator<Mps>(TeamSettling::Auto).run(v11321::terminal(24), 200, kSeed, s).execution);
}

// =============================================================================
// Adaptive
// =============================================================================

TYPED_TEST(V11321SettleRuns, AdaptiveWeighsAgainAndLeavesTheOtherModesTeam) {
    constexpr int kShots = 108;
    const QuantumCircuit qc = measured_at_the_end(this->width_);
    // The two differ in their mode and in nothing else.
    const TypeParam first_call = simulator<TypeParam>(TeamSettling::FirstCall);
    const auto settled = first_call.run(qc, kShots, kSeed, {});
    ASSERT_EQ(name_of(settled.execution.team_settling), "SettledNow");
    const int team = team_of(first_call.run(qc, kShots, kSeed, {}).execution);
    ASSERT_GT(team, 0);

    const auto want = simulator<TypeParam>(TeamSettling::Off).run(qc, kShots, kSeed, {});
    const TypeParam adaptive = simulator<TypeParam>(TeamSettling::Adaptive);
    std::vector<std::string> seen;
    int weighed_first = 0, weighed_again = 0;
    const auto t0 = Clock::now();
    while (weighed_again == 0 && Clock::now() - t0 < kPatience) {
        const auto got = adaptive.run(qc, kShots, kSeed, {});
        // Without fusion the bits are those of any team.
        v11321::expect_same_run(got, want);
        const S status = got.execution.team_settling;
        if (seen.empty() || seen.back() != name_of(status)) seen.push_back(name_of(status));
        if (status == S::SettledNow) weighed_first = got.execution.settling_candidates;
        if (status == S::Kept || status == S::Switched)
            weighed_again = got.execution.settling_candidates;
        if (::testing::Test::HasFailure()) return;
    }
    // Pending at first: what FirstCall settled is not an Adaptive circuit's.
    ASSERT_EQ(seen.size(), 4u) << "not weighed again in time";
    EXPECT_EQ(std::vector<std::string>(seen.begin(), seen.begin() + 3),
              (std::vector<std::string>{"Pending", "SettledNow", "Settled"}));
    EXPECT_GE(weighed_again, weighed_first) << "weighed again on every team of the sweep";

    const auto after = first_call.run(qc, kShots, kSeed, {});
    EXPECT_STATUS(after.execution.team_settling, S::Settled);
    EXPECT_EQ(team_of(after.execution), team);
    v11321::expect_same_run(after, settled);
}
