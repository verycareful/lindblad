// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - placed teams beside other work on their processors: a team moves
// to another L3 domain or is released, says so, and is bound again later, and
// no result changes (detail/placement.hpp, "Giving way").
//
// The other work is processes that spin on processors the test chooses. They
// end with the test, however it ends. Nothing is expected of how fast a team
// notices, only that it does; the suite is in lindblad_process_tests, away from
// the tests its spinning would slow.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/shot_split.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_placement.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <string>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__linux__)
#include <csignal>
#include <sched.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace lindblad;
using detail::ScopedPlacement;
using detail::TeamLayout;
using v11321::callers_team;
using v11321::Clock;
using v11321::Dm;
using v11321::kStartingMask;
using v11321::my_processors;
using v11321::name_of;
using v11321::narrowed;
using v11321::on_a_new_thread;
using v11321::placed_team;
using v11321::Processors;
using v11321::Shots;
using v11321::Sv;
using v11321::Topology;

namespace {

// The longest a test waits for a team to notice other work, or to come back.
constexpr std::chrono::seconds kPatience(120);
constexpr std::uint64_t kSeed = 7;

// =============================================================================
// Spinning - one process on each of some processors, for a scope
// =============================================================================
class Spinning {
public:
    explicit Spinning(const Processors& on) {
#if defined(__linux__)
        const pid_t parent = ::getpid();
        for (const std::size_t p : on) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(p, &mask);
            const pid_t child = ::fork();
            if (child == 0) {
                // Only system calls: the parent has other threads. The child ends
                // with the thread that made it, and by itself some time later.
                ::prctl(PR_SET_PDEATHSIG, SIGKILL);
                ::signal(SIGALRM, SIG_DFL);
                ::alarm(600);
                if (::getppid() != parent || ::sched_setaffinity(0, sizeof mask, &mask) != 0)
                    ::_exit(1);
                volatile unsigned turns = 0;
                for (;;) turns = turns + 1;
            }
            if (child < 0) {
                ADD_FAILURE() << "no process to spin on processor " << p;
                continue;
            }
            children_.push_back(child);
        }
#else
        (void)on;
#endif
    }
    ~Spinning() {
#if defined(__linux__)
        for (const pid_t child : children_) {
            ::kill(child, SIGKILL);
            ::waitpid(child, nullptr, 0);
        }
#endif
    }
    Spinning(const Spinning&) = delete;
    Spinning& operator=(const Spinning&) = delete;

private:
#if defined(__linux__)
    std::vector<pid_t> children_;
#endif
};

// A region of the library's in which every thread works for a moment.
void work_a_moment(int threads) {
    const detail::RegionPlacement region = detail::region_placement(TeamLayout::Packed);
#pragma omp parallel num_threads(threads)
    {
        detail::enter_region(region);
        const auto t0 = Clock::now();
        while (Clock::now() - t0 < std::chrono::microseconds(500)) {
        }
    }
}

// Works until `done`, for as long as the test has patience.
bool work_until(int threads, const std::function<bool()>& done) {
    const auto t0 = Clock::now();
    while (!done()) {
        if (Clock::now() - t0 > kPatience) return false;
        work_a_moment(threads);
    }
    return true;
}

ExecutionReport report_of(const ScopedPlacement& placement) {
    ExecutionReport report;
    placement.fill_report(report, false, false);
    return report;
}

}  // namespace

class V11321Busy : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string why = v11321::no_placement_here();
        if (!why.empty()) GTEST_SKIP() << why;
        // One thread to a processor: a thread bound to a whole domain is not
        // held up, since the operating system moves it.
        if (!topology_.cores_known()) GTEST_SKIP() << "the cores are not known";
        if (hw::available_threads() < 2) GTEST_SKIP() << "one thread has no team";
        for (const Processors& d : topology_.domains) smallest_ = std::min(smallest_, d.size());
        if (smallest_ < 4) GTEST_SKIP() << "a domain of fewer than four processors";
        const auto& bytes = hw::llc_domain_bytes();
        for (const Processors& d : topology_.domains)
            alike_ = alike_ && d.size() == topology_.domains[0].size() &&
                     topology_.cores_of(d) == topology_.cores_of(topology_.domains[0]);
        alike_ = alike_ && !bytes.empty() &&
                 std::all_of(bytes.begin(), bytes.end(), [&](auto b) { return b == bytes[0]; });
        team_ = std::min(static_cast<int>(smallest_ / 2), static_cast<int>(hw::available_threads()));
    }

    const Topology topology_{kStartingMask};
    std::size_t smallest_ = kStartingMask.size();
    bool alike_ = true;  // a team timed on one domain may move to another
    int team_ = 0;       // a team that leaves half its domain free
};

// =============================================================================
// A team by itself
// =============================================================================

TEST_F(V11321Busy, ABlockedTeamMovesToAnotherDomain) {
    if (!alike_) GTEST_SKIP() << "the domains are not alike, so no team moves";
    on_a_new_thread([&] {
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        const std::vector<Processors> before = placed_team(TeamLayout::Packed, team_);
        const std::size_t home = topology_.domain.at(*before[0].begin());
        // The last thread's processor: any thread of the team can be the one.
        const Spinning other(before.back());
        ASSERT_TRUE(work_until(team_, [&] { return detail::t_placement->moves() > 0; }));
        const std::vector<Processors> after = placed_team(TeamLayout::Packed, team_);
        if (detail::t_placement->releases() > 0) return;  // more work than this test's
        for (const Processors& m : after) {
            ASSERT_EQ(m.size(), 1u);
            EXPECT_NE(topology_.domain.at(*m.begin()), home);
        }
        const ExecutionReport report = report_of(placement);
        EXPECT_EQ(name_of(report.placement), "Placed") << "a team that moved is still placed";
        EXPECT_GE(report.placement_moves, 1u);
        EXPECT_EQ(report.placement_releases, 0u);
        EXPECT_EQ(report.placement_failures, 0u);
    });
}

TEST_F(V11321Busy, ATeamDoesNotMoveToADomainUnlikeItsOwn) {
    // One processor fewer in every domain but the first.
    Processors lopsided = topology_.domains[0];
    for (std::size_t d = 1; d < topology_.domains.size(); ++d)
        lopsided.insert(std::next(topology_.domains[d].begin()), topology_.domains[d].end());
    on_a_new_thread([&] {
        const v11321::ScopedAffinity narrow(v11321::listed(lopsided));
        ASSERT_TRUE(narrow.ok());
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        const Spinning other(placed_team(TeamLayout::Packed, team_).back());
        ASSERT_TRUE(work_until(team_, [] { return detail::t_placement->releases() > 0; }));
        EXPECT_EQ(detail::t_placement->moves(), 0u);
        EXPECT_EQ(my_processors(), lopsided);
    });
}

TEST_F(V11321Busy, ATeamBlockedEverywhereIsReleasedAndBoundAgainLater) {
    on_a_new_thread([&] {
        {
            const ScopedPlacement placement(ThreadPlacement::Auto);
            ASSERT_TRUE(placement.placed());
            const Spinning other(kStartingMask);
            ASSERT_TRUE(work_until(team_, [] { return detail::t_placement->releases() > 0; }));
            EXPECT_EQ(my_processors(), kStartingMask);
            for (const Processors& m : placed_team(TeamLayout::Packed, team_))
                EXPECT_EQ(m, kStartingMask);
            EXPECT_EQ(detail::t_placement->target_of(TeamLayout::Packed, 0, team_), -1);
            const ExecutionReport report = report_of(placement);
            EXPECT_EQ(name_of(report.placement), "GaveWay");
            EXPECT_GE(report.placement_releases, 1u);
            EXPECT_FALSE(report.placement_per_core);
        }
        EXPECT_EQ(narrowed(callers_team(team_)), 0) << "a worker is still bound";
        {
            // What the thread learnt holds for its next call.
            const ScopedPlacement next(ThreadPlacement::Auto);
            EXPECT_EQ(name_of(report_of(next).placement), "GaveWay");
            EXPECT_EQ(report_of(next).placement_releases, 0u) << "it was released before";
        }
        // The other work is gone: bound again, in the same call or in a later one.
        const ScopedPlacement later(ThreadPlacement::Auto);
        EXPECT_TRUE(work_until(team_, [&] { return my_processors() != kStartingMask; }));
        EXPECT_EQ(name_of(report_of(later).placement), "GaveWay") << "it was unbound for a part";
        const std::vector<Processors> again = placed_team(TeamLayout::Packed, team_);
        EXPECT_TRUE(std::all_of(again.begin(), again.end(),
                                [&](const Processors& m) { return m.size() == 1; }));
    });
}

TEST_F(V11321Busy, AfterACallThatGaveWayTheNextReadsTheMaskAnew) {
    const Processors& domain = topology_.domains[0];
    on_a_new_thread([&] {
        {
            const ScopedPlacement placement(ThreadPlacement::Auto);
            ASSERT_TRUE(placement.placed());
            const Spinning other(kStartingMask);
            ASSERT_TRUE(work_until(team_, [] { return detail::t_placement->releases() > 0; }));
            ASSERT_EQ(my_processors(), kStartingMask);
            // The team's next region releases its workers.
            (void)placed_team(TeamLayout::Packed, team_);
        }
        ASSERT_TRUE(v11321::run_on(domain));
        const ScopedPlacement none(ThreadPlacement::None);
        (void)placed_team(TeamLayout::Unplaced, team_);
        EXPECT_EQ(narrowed(callers_team(team_), domain), 0);
    });
}

TEST_F(V11321Busy, ATeamOnEveryProcessorStays) {
    const int all = static_cast<int>(topology_.domain.size());
    if (static_cast<int>(hw::available_threads()) < all)
        GTEST_SKIP() << "fewer threads than processors";
    on_a_new_thread([&] {
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        const Spinning other({*topology_.domains[0].begin()});
        // Many times what a smaller team needs to notice.
        const auto t0 = Clock::now();
        const double long_enough = 10 * (detail::GRACE_SECONDS + detail::BLOCKED_WINDOW_SECONDS);
        while (v11321::seconds_since(t0) < long_enough) work_a_moment(all);
        EXPECT_EQ(detail::t_placement->moves() + detail::t_placement->releases(), 0u);
        EXPECT_EQ(name_of(report_of(placement).placement), "Placed");
    });
}

// =============================================================================
// Runs
// =============================================================================

namespace {

QuantumCircuit rotated(int n, int layers) {
    QuantumCircuit qc(n, n);
    for (int l = 0; l < layers; ++l) {
        for (int q = 0; q < n; ++q) qc.ry(PI * (q + 1 + l) / (n + 2 + l), q);
        for (int q = l % 2; q + 1 < n; q += 2) qc.cx(q, q + 1);
    }
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// The statevector with its stretches fused, under a plan that is always the same.
struct Fused : Sv {
    Fused() {
        options.fusion_enable = true;
        options.fusion_costs = v11321::merging_costs();
    }
};

template <class Sim>
constexpr int kWidth = std::is_same_v<Sim, Dm> ? 8 : 16;

std::uint64_t gave_way(const ExecutionReport& r) { return r.placement_moves + r.placement_releases; }

bool placed_a_team(const ExecutionReport& r) {
    return std::any_of(r.kernel_teams.begin(), r.kernel_teams.end(),
                       [](const KernelTeamUse& t) {
                           return t.max_team > 1 && t.packed + t.spread > 0;
                       });
}

}  // namespace

template <class Sim>
class V11321BusyRuns : public V11321Busy {};
class BusyNames {
public:
    template <class Sim>
    static std::string GetName(int) {
        if (std::is_same_v<Sim, Fused>) return "Fused";
        return std::is_same_v<Sim, Sv> ? "Statevector" : "DensityMatrix";
    }
};
using BusySimulators = ::testing::Types<Sv, Fused, Dm>;
TYPED_TEST_SUITE(V11321BusyRuns, BusySimulators, BusyNames);

TYPED_TEST(V11321BusyRuns, ARunGivesWayAndReturnsTheSameBits) {
    const QuantumCircuit qc = rotated(kWidth<TypeParam>, 6);
    TypeParam sim, none;
    none.options.thread_placement = ThreadPlacement::None;
    const auto want = none.run(qc, 200, kSeed, {});
    on_a_new_thread([&] {
        Shots s;
        s.max_threads = this->team_;
        // The team is timed on a quiet machine first.
        ExecutionReport quiet;
        for (int i = 0; i < 20; ++i) quiet = sim.run(qc, 200, kSeed, s).execution;
        if (!placed_a_team(quiet)) GTEST_SKIP() << "the fastest teams here have no place";
        std::uint64_t ways = 0;
        int runs = 0;
        const auto t0 = Clock::now();
        while (ways == 0 && Clock::now() - t0 < kPatience) {
            // The caller's own processor is in every placed team. Looked up again
            // from time to time: a team that had moved for other work goes back.
            Processors callers;
            {
                const ScopedPlacement placement(ThreadPlacement::Auto);
                callers = placed_team(TeamLayout::Packed, 1).at(0);
            }
            const Spinning other(callers);
            const auto t1 = Clock::now();
            while (ways == 0 && Clock::now() - t1 < std::chrono::seconds(2)) {
                const auto got = sim.run(qc, 200, kSeed, s);
                ++runs;
                ASSERT_EQ(got.counts, want.counts) << "run " << runs;
                ASSERT_TRUE(v11321::same_bits(got.final_state, want.final_state)) << "run " << runs;
                ASSERT_EQ(my_processors(), kStartingMask);
                EXPECT_EQ(got.execution.placement_failures, 0u);
                if (got.execution.placement_releases > 0) {
                    EXPECT_EQ(name_of(got.execution.placement), "GaveWay");
                }
                ways += gave_way(got.execution);
            }
        }
        EXPECT_GT(ways, 0u) << "no team gave way in " << runs << " runs";
        const auto after = sim.run(qc, 200, kSeed, s);
        EXPECT_EQ(after.counts, want.counts);
        EXPECT_TRUE(v11321::same_bits(after.final_state, want.final_state));
    });
}

TEST_F(V11321Busy, ASplitRunOnHalfTheProcessorsGivesWay) {
    int n = 1;  // the narrowest register whose shots do not go one to a thread
    while (detail::states_fit_cache(std::uint64_t{16} << n, 0)) ++n;
    QuantumCircuit qc(n, n);
    for (int q = 0; q < n; ++q) qc.ry(0.3 + 0.1 * q, q);
    qc.measure(0, 0);
    for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    on_a_new_thread([&] {
        Sv sim;
        sim.options.team_settling = TeamSettling::FirstCall;
        Shots s;
        s.team = 2;
        s.max_threads = std::max(4, static_cast<int>(topology_.domain.size()) / 2);
        constexpr int kShots = 24;
        const auto quiet = sim.run(qc, kShots, kSeed, s);
        if (quiet.execution.shot_threads < 2 || quiet.execution.threads_per_shot < 2)
            GTEST_SKIP() << "two shots do not share the threads between them here";
        Processors held;  // a processor of each worker's team
        {
            const ScopedPlacement placement(ThreadPlacement::Auto);
            ASSERT_TRUE(placement.placed());
            for (const detail::ProcessorGroup& g : detail::t_placement->groups(1))
                held.insert(g.layout->cpus[0]);
        }
        const Spinning other(held);
        std::uint64_t ways = 0;
        const auto t0 = Clock::now();
        while (ways == 0 && Clock::now() - t0 < kPatience) {
            const auto got = sim.run(qc, kShots, kSeed, s);
            ASSERT_EQ(got.counts, quiet.counts);
            ASSERT_TRUE(v11321::same_bits(got.final_state, quiet.final_state));
            ASSERT_EQ(my_processors(), kStartingMask);
            ways += gave_way(got.execution);
        }
        EXPECT_GT(ways, 0u);
        EXPECT_EQ(sim.run(qc, kShots, kSeed, s).counts, quiet.counts);
    });
}
