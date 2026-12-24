// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the team that samples a finished state, settled on the circuit's
// own runs: SamplingTeam (sampling_settle.hpp), and the Clifford, MPS and
// density-matrix simulators that use it.
//
// A structure's search is kept for the process, so this suite is in
// lindblad_process_tests and every test has circuits or shot counts of its own.
// SamplingTeam is handed made-up run times, so which team wins is the test's
// choice; the simulators are timed for real, and there no team is expected.

#include <gtest/gtest.h>

#include "lindblad/detail/sampling_settle.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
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
using S = TeamSettlingStatus;

namespace {

using Clock = std::chrono::steady_clock;

// The longest a test waits for a status.
constexpr std::chrono::seconds kPatience(240);
constexpr std::uint64_t kSeed = 23;

int openmp_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

std::string name_of(S status) {
    switch (status) {
        case S::SettledNow: return "SettledNow";
        case S::Settled: return "Settled";
        case S::Kept: return "Kept";
        case S::Switched: return "Switched";
        case S::Pending: return "Pending";
        case S::OneCandidate: return "OneCandidate";
        case S::Off: return "Off";
        case S::GrainRule: return "GrainRule";
        case S::PinnedCosts: return "PinnedCosts";
        case S::InsideParallelRegion: return "InsideParallelRegion";
        case S::Unsupported: return "Unsupported";
        case S::NamedTeam: return "NamedTeam";
        default: return "a status the sampling never has";
    }
}

#define EXPECT_STATUS(got, want) EXPECT_EQ(name_of(got), name_of(want))

// =============================================================================
// SamplingTeam under made-up run times
// =============================================================================

// Work enough for every thread, in chunks enough for every thread.
detail::ShotTeamRequest sampling_request() {
    detail::ShotTeamRequest request;
    request.entry_point = "V11321SamplingTeam";
    request.sampling = true;
    request.cap_bytes = std::numeric_limits<std::uint64_t>::max();
    request.work_per_shot = std::size_t{1} << 20;
    request.key_bits = 4;
    return request;
}

// One structure's runs, each of which "takes" what cost(team) says.
class Structure {
public:
    Structure(int shots, TeamSettling mode, std::uint64_t trait = 0)
        : chunks_(detail::chunk_shots(shots)), mode_(mode), trait_(trait) {}

    detail::SamplingTeam begin() const {
        return detail::SamplingTeam(sampling_request(), chunks_, mode_, circuit_, {trait_});
    }
    ExecutionReport run(const std::function<double(int)>& cost, bool steady = true) const {
        detail::SamplingTeam team = begin();
        ExecutionReport report;
        team.done(report, cost(team.team().threads), steady);
        return report;
    }
    // Runs until the status is not Pending, waiting out spinning workers.
    ExecutionReport settle(const std::function<double(int)>& cost) const {
        const auto t0 = Clock::now();
        ExecutionReport report;
        do {
            report = run(cost);
        } while (report.sampling_settling == S::Pending && Clock::now() - t0 < kPatience);
        return report;
    }
    // Runs whose times count from here on: the first run has ended and nobody
    // spins any more.
    void warm_up(const std::function<double(int)>& cost) const {
        EXPECT_STATUS(run(cost).sampling_settling, S::Pending);
        wait_for_workers();
    }
    static void wait_for_workers() {
        std::this_thread::sleep_for(
            std::chrono::duration<double>(detail::worker_spin_seconds().value_or(0.0)) +
            std::chrono::milliseconds(1));
    }

private:
    detail::ShotChunks chunks_;
    TeamSettling mode_;
    std::uint64_t trait_;
    QuantumCircuit circuit_ = v11321::terminal(4);
};

// Seconds of a run on `team`, far apart and long enough to be a round each.
double narrow_is_fast(int team) { return 1.0 * team; }
double wide_is_fast(int team) { return 1000.0 / team; }

// The widest team a run of `shots` may take.
int widest(int shots) {
    return std::min(openmp_threads(), detail::chunk_shots(shots).count);
}

}  // namespace

class V11321SamplingTeam : public ::testing::Test {
protected:
    void SetUp() override {
        if (openmp_threads() < 2) GTEST_SKIP() << "one thread leaves no team to settle";
    }
};

TEST_F(V11321SamplingTeam, TheFastestTeamIsFoundWhereverItLies) {
    constexpr int kShots = 20001;
    for (const TeamSettling mode : {TeamSettling::Auto, TeamSettling::FirstCall}) {
        SCOPED_TRACE(to_string(mode));
        const std::uint64_t trait = mode == TeamSettling::Auto ? 0 : 1;
        const Structure narrow(kShots, mode, 2 * trait), wide(kShots, mode, 2 * trait + 1);
        EXPECT_STATUS(narrow.run(narrow_is_fast).sampling_settling, S::Pending)
            << "the search is made of the circuit's runs, under either mode";
        EXPECT_STATUS(narrow.settle(narrow_is_fast).sampling_settling, S::SettledNow);
        EXPECT_STATUS(wide.settle(wide_is_fast).sampling_settling, S::SettledNow);
        for (int i = 0; i < 3; ++i) {
            // Settled, whatever its runs take from now on.
            const ExecutionReport one = narrow.run(wide_is_fast);
            EXPECT_STATUS(one.sampling_settling, S::Settled);
            EXPECT_EQ(one.sampling_threads, 1);
            EXPECT_GE(one.sampling_candidates, 2);
            const ExecutionReport all = wide.run(narrow_is_fast);
            EXPECT_STATUS(all.sampling_settling, S::Settled);
            EXPECT_EQ(all.sampling_threads, widest(kShots));
        }
    }
}

TEST_F(V11321SamplingTeam, ARunThatFailsLeavesTheSearchAsItWas) {
    const Structure structure(20002, TeamSettling::Auto);
    structure.warm_up(wide_is_fast);
    const int first = structure.run(wide_is_fast).sampling_threads;
    for (int i = 0; i < 100; ++i) {
        const detail::SamplingTeam failed = structure.begin();  // and never done()
        ASSERT_EQ(failed.team().threads, first) << i;
    }
    // Two rounds more are what the first size still lacks.
    for (int i = 1; i < detail::SETTLE_ROUNDS; ++i)
        EXPECT_EQ(structure.run(wide_is_fast).sampling_threads, first);
    EXPECT_NE(structure.run(wide_is_fast).sampling_threads, first);
}

TEST_F(V11321SamplingTeam, ARunWhoseGatesHadNoSteadyTeamDoesNotCount) {
    const Structure structure(20003, TeamSettling::Auto);
    structure.warm_up(wide_is_fast);
    const int first = structure.run(wide_is_fast).sampling_threads;
    for (int i = 0; i < 10; ++i) {
        const ExecutionReport r = structure.run(wide_is_fast, false);
        EXPECT_STATUS(r.sampling_settling, S::Pending);
        ASSERT_EQ(r.sampling_threads, first) << i;
    }
    for (int i = 1; i < detail::SETTLE_ROUNDS; ++i)
        EXPECT_EQ(structure.run(wide_is_fast).sampling_threads, first);
    EXPECT_NE(structure.run(wide_is_fast).sampling_threads, first);
}

TEST_F(V11321SamplingTeam, RunsBesideOneAnotherDoNotCount) {
    const Structure structure(20004, TeamSettling::Auto);
    structure.warm_up(wide_is_fast);
    const int first = structure.run(wide_is_fast).sampling_threads;
    for (int i = 0; i < 10; ++i) {
        detail::SamplingTeam early = structure.begin();
        detail::SamplingTeam late = structure.begin();
        ASSERT_EQ(early.team().threads, first) << i;
        ASSERT_EQ(late.team().threads, first) << i;
        ExecutionReport report;
        // Neither the one that began alone nor the one that ends alone.
        early.done(report, wide_is_fast(first));
        EXPECT_STATUS(report.sampling_settling, S::Pending);
        late.done(report, wide_is_fast(first));
        EXPECT_STATUS(report.sampling_settling, S::Pending);
    }
    for (int i = 1; i < detail::SETTLE_ROUNDS; ++i)
        EXPECT_EQ(structure.run(wide_is_fast).sampling_threads, first);
    EXPECT_NE(structure.run(wide_is_fast).sampling_threads, first);
}

TEST_F(V11321SamplingTeam, RunsBesideSpinningWorkersDoNotCount) {
    if (detail::worker_spin_seconds().value_or(0.0) < 0.05)
        GTEST_SKIP() << "the workers of this OpenMP runtime do not spin long enough to see";
    // Counted, three runs would end the first size. These take microseconds,
    // and the workers of the measurements spin on.
    const Structure structure(20005, TeamSettling::Auto);
    const auto t0 = Clock::now();
    const int first = structure.run(wide_is_fast).sampling_threads;
    std::vector<int> teams;
    for (int i = 0; i < 3 * detail::SETTLE_ROUNDS; ++i)
        teams.push_back(structure.run(wide_is_fast).sampling_threads);
    if (std::chrono::duration<double>(Clock::now() - t0).count() >= *detail::worker_spin_seconds())
        GTEST_SKIP() << "the machine was too busy for runs shorter than the wait";
    EXPECT_EQ(teams, std::vector<int>(teams.size(), first));
}

TEST_F(V11321SamplingTeam, AdaptiveSearchesAgainFromTheSettledTeam) {
    constexpr int kShots = 20006;
    // Settled apart from the other modes' search of the same structure.
    const Structure other(kShots, TeamSettling::FirstCall);
    EXPECT_STATUS(other.settle(wide_is_fast).sampling_settling, S::SettledNow);

    const Structure structure(kShots, TeamSettling::Adaptive);
    EXPECT_STATUS(structure.run(narrow_is_fast).sampling_settling, S::Pending);
    EXPECT_STATUS(structure.settle(narrow_is_fast).sampling_settling, S::SettledNow);
    EXPECT_STATUS(structure.run(narrow_is_fast).sampling_settling, S::Settled);
    // A run far longer than twenty times the search makes the next one due. The
    // search took every run's time, those that did not count included.
    const auto endless = [](int) { return 1e15; };
    EXPECT_STATUS(structure.run(endless).sampling_settling, S::Settled);
    const ExecutionReport again = structure.run(narrow_is_fast);
    EXPECT_STATUS(again.sampling_settling, S::Pending);
    EXPECT_EQ(again.sampling_threads, 1) << "it begins on the settled team";
    EXPECT_STATUS(structure.settle(narrow_is_fast).sampling_settling, S::Kept);
    EXPECT_EQ(structure.run(narrow_is_fast).sampling_threads, 1);
    // Now the machine has changed: the widest team is the fastest.
    EXPECT_STATUS(structure.run(endless).sampling_settling, S::Settled);
    EXPECT_STATUS(structure.settle(wide_is_fast).sampling_settling, S::Switched);
    const ExecutionReport last = structure.run(wide_is_fast);
    EXPECT_STATUS(last.sampling_settling, S::Settled);
    EXPECT_EQ(last.sampling_threads, widest(kShots));

    EXPECT_STATUS(other.run(endless).sampling_settling, S::Settled);
    EXPECT_STATUS(other.run(wide_is_fast).sampling_settling, S::Settled)
        << "only Adaptive searches again";
}

TEST_F(V11321SamplingTeam, StructuresAreSearchedApart) {
    constexpr int kShots = 20007;
    const Structure settled(kShots, TeamSettling::Auto);
    EXPECT_STATUS(settled.settle(narrow_is_fast).sampling_settling, S::SettledNow);
    EXPECT_STATUS(settled.run(narrow_is_fast).sampling_settling, S::Settled);
    EXPECT_STATUS(Structure(kShots + 1000, TeamSettling::Auto).run(narrow_is_fast).sampling_settling,
                  S::Pending) << "another shot count";
    EXPECT_STATUS(Structure(kShots, TeamSettling::Auto, 7).run(narrow_is_fast).sampling_settling,
                  S::Pending) << "another trait";
    EXPECT_STATUS(settled.run(narrow_is_fast).sampling_settling, S::Settled);
}

// =============================================================================
// The simulators
// =============================================================================

namespace {

// A terminal circuit each simulator samples through its shot loop, and shots
// enough for a team. The MPS register is past the widest it expands into
// amplitudes, so its shots are drawn along the chain.
template <class Sim>
QuantumCircuit sampled_circuit() {
    return v11321::terminal(std::is_same_v<Sim, Dm> ? 4 : std::is_same_v<Sim, Mps> ? 26 : 20);
}
template <class Sim>
constexpr int kEnoughShots = std::is_same_v<Sim, Dm> ? 100000 : std::is_same_v<Sim, Mps> ? 4000 : 20000;

template <class Sim>
Sim simulator(TeamSettling mode) {
    Sim sim;
    sim.options.team_settling = mode;
    return sim;
}

// Fails, when told to, once the run has drawn its shots.
class FailsAtTheEnd : public Observer {
public:
    void observe(const ObservationContext&) override {}
    void end_run() override {
        if (fail) throw std::runtime_error("the observer fails");
    }
    std::unique_ptr<Observer> clone() const override { return std::make_unique<FailsAtTheEnd>(); }
    void merge(Observer&) override {}
    bool fail = false;
};

Shots one_thread() {
    Shots s;
    s.team = 1;
    return s;
}

}  // namespace

template <class Sim>
class V11321SamplingRuns : public ::testing::Test {
protected:
    void SetUp() override {
        if (openmp_threads() < 2) GTEST_SKIP() << "one thread leaves no team to settle";
    }
};
class SamplingNames {
public:
    template <class Sim>
    static std::string GetName(int) {
        if (std::is_same_v<Sim, Dm>) return "DensityMatrix";
        return std::is_same_v<Sim, Clifford> ? "Clifford" : "Mps";
    }
};
using Sampling = ::testing::Types<Dm, Clifford, Mps>;
TYPED_TEST_SUITE(V11321SamplingRuns, Sampling, SamplingNames);

TYPED_TEST(V11321SamplingRuns, EveryRunHasOneThreadsCountsUntilItIsSettledAndAfter) {
    const QuantumCircuit qc = sampled_circuit<TypeParam>();
    constexpr int kShots = kEnoughShots<TypeParam> + 1;
    const auto want = TypeParam{}.run(qc, kShots, kSeed, one_thread());
    const TypeParam sim = simulator<TypeParam>(TeamSettling::Auto);
    std::vector<std::string> seen;
    std::vector<int> settled;
    const auto t0 = Clock::now();
    while (settled.size() < 5 && Clock::now() - t0 < kPatience) {
        const auto got = sim.run(qc, kShots, kSeed, {});
        v11321::expect_same_run(got, want);
        const S status = got.execution.sampling_settling;
        if (seen.empty() || seen.back() != name_of(status)) seen.push_back(name_of(status));
        EXPECT_GE(got.execution.sampling_candidates, 2);
        EXPECT_GE(got.execution.sampling_threads, 1);
        EXPECT_LE(got.execution.sampling_threads, openmp_threads());
        if (status == S::Settled) settled.push_back(got.execution.sampling_threads);
        if (::testing::Test::HasFailure()) return;
    }
    EXPECT_EQ(seen, (std::vector<std::string>{"Pending", "SettledNow", "Settled"}));
    ASSERT_EQ(settled.size(), 5u) << "not settled in time";
    EXPECT_EQ(settled, std::vector<int>(settled.size(), settled.front()));
}

TYPED_TEST(V11321SamplingRuns, EveryCauseIsNamed) {
    const QuantumCircuit qc = sampled_circuit<TypeParam>();
    constexpr int kShots = kEnoughShots<TypeParam> + 2;
    const auto want = v11321::sorted(TypeParam{}.run(qc, kShots, kSeed, one_thread()).counts);
    const TypeParam plain = simulator<TypeParam>(TeamSettling::Auto);
    const auto expect = [&](const TypeParam& sim, const Shots& s, S status) {
        for (int i = 0; i < 2; ++i) {
            const auto got = sim.run(qc, kShots, kSeed, s);
            EXPECT_STATUS(got.execution.sampling_settling, status);
            EXPECT_EQ(got.execution.sampling_candidates, 0);
            EXPECT_GE(got.execution.sampling_threads, 1);
            EXPECT_EQ(v11321::sorted(got.counts), want);
        }
    };
    expect(simulator<TypeParam>(TeamSettling::Off), {}, S::Off);
    Shots named;
    named.team = 2;
    expect(plain, named, S::NamedTeam);
    Shots capped;
    capped.max_threads = 1;
    expect(plain, capped, S::OneCandidate);
    TypeParam pinned = plain;
    pinned.options.threading_costs = v11321::costs_with(1e-6, 1e-9);
    expect(pinned, {}, S::PinnedCosts);
    if constexpr (std::is_same_v<TypeParam, Dm>) {
        TypeParam grain = plain;
        grain.options.min_amplitudes_per_thread = 4096;
        expect(grain, {}, S::GrainRule);
    }
#ifdef _OPENMP
    // OpenMP would allow a nested team here: the library declines one.
    const int levels = omp_get_max_active_levels();
    omp_set_max_active_levels(2);
    ExecutionReport inside;
#pragma omp parallel num_threads(2)
#pragma omp single
    inside = plain.run(qc, kShots, kSeed, {}).execution;
    omp_set_max_active_levels(levels);
    EXPECT_STATUS(inside.sampling_settling, S::InsideParallelRegion);
    EXPECT_EQ(inside.sampling_threads, 1);
#endif
    // One shot is one chunk, and no shot samples nothing.
    const auto one = plain.run(qc, 1, kSeed, {}).execution;
    EXPECT_EQ(one.sampling_candidates, 0);
    if (one.sampling_threads > 0) {
        EXPECT_STATUS(one.sampling_settling, S::OneCandidate);
    }
    const auto none = plain.run(qc, 0, kSeed, {}).execution;
    EXPECT_STATUS(none.sampling_settling, S::Unsupported);
    EXPECT_EQ(none.sampling_threads, 0);
    // A run sampled shot by shot has no such team either.
    const auto by_shot = plain.run(v11321::trajectory(3, 3), 100, kSeed, {}).execution;
    EXPECT_STATUS(by_shot.sampling_settling, S::Unsupported);
    EXPECT_EQ(by_shot.sampling_threads, 0);
}

TYPED_TEST(V11321SamplingRuns, FourThreadsOnOneCircuitCountRight) {
    const QuantumCircuit qc = sampled_circuit<TypeParam>();
    constexpr int kShots = kEnoughShots<TypeParam> / 4 + 3;
    constexpr int kRuns = 50;
    const auto want = v11321::sorted(TypeParam{}.run(qc, kShots, kSeed, one_thread()).counts);
    std::atomic<int> wrong{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t)
        threads.emplace_back([&] {
            const TypeParam sim = simulator<TypeParam>(TeamSettling::Auto);
            for (int i = 0; i < kRuns; ++i)
                if (v11321::sorted(sim.run(qc, kShots, kSeed, {}).counts) != want) ++wrong;
        });
    for (std::thread& thread : threads) thread.join();
    EXPECT_EQ(wrong.load(), 0);
    // Alone again, the circuit settles: no run was left counted as under way.
    const TypeParam sim = simulator<TypeParam>(TeamSettling::Auto);
    S status = S::Pending;
    const auto t0 = Clock::now();
    while (status != S::Settled && Clock::now() - t0 < kPatience)
        status = sim.run(qc, kShots, kSeed, {}).execution.sampling_settling;
    EXPECT_STATUS(status, S::Settled);
}

TYPED_TEST(V11321SamplingRuns, AFailedRunIsNotOneOfTheSearchs) {
    const QuantumCircuit qc = sampled_circuit<TypeParam>();
    constexpr int kShots = kEnoughShots<TypeParam> + 4;
    constexpr int kFailures = 30;
    const auto want = v11321::sorted(TypeParam{}.run(qc, kShots, kSeed, one_thread()).counts);
    const TypeParam sim = simulator<TypeParam>(TeamSettling::Auto);
    const auto last = std::make_shared<FailsAtTheEnd>();
    RunPlan plan = v11321::unsaved();
    plan.observations.observe(Anchor::at_end(), last);

    const auto first = sim.run(qc, kShots, kSeed, {}, plan).execution;
    EXPECT_STATUS(first.sampling_settling, S::Pending);
    last->fail = true;
    for (int i = 0; i < kFailures; ++i)
        ASSERT_TRUE(v11311::thrown<std::runtime_error>(
            [&] { (void)sim.run(qc, kShots, kSeed, {}, plan); }));
    (void)take_failed_run();
    last->fail = false;
    // The first run is followed by runs that do not count, on its team, until
    // the workers sleep: nothing the failed ones did can have moved it on.
    const auto next = sim.run(qc, kShots, kSeed, {}, plan).execution;
    EXPECT_STATUS(next.sampling_settling, S::Pending);
    EXPECT_EQ(next.sampling_threads, first.sampling_threads);

    S status = S::Pending;
    const auto t0 = Clock::now();
    while (status != S::Settled && Clock::now() - t0 < kPatience) {
        const auto got = sim.run(qc, kShots, kSeed, {}, plan);
        status = got.execution.sampling_settling;
        ASSERT_EQ(v11321::sorted(got.counts), want);
    }
    EXPECT_STATUS(status, S::Settled);
}
