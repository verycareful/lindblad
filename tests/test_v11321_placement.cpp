// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - where the threads of a team are bound (detail/placement.hpp):
// the status by its cause, the two layouts, the masks a call leaves behind, the
// processor groups of a split run, and the workers a smaller team leaves over.
//
// Read back from the threads' own masks. Each test needs two L3 domains in the
// process's mask, and skips by name without them.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/team_settle.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/observers.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/primitives.hpp"
#include "lindblad/qudit/qudit_statevector.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"
#include "v11321_placement.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__linux__)
#include <csignal>
#include <ctime>
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace lindblad;
using detail::PlacementContext;
using detail::ProcessorGroup;
using detail::RegionPlacement;
using detail::ScopedPlacement;
using detail::TeamChoice;
using detail::TeamLayout;
using v11321::asked_to_look;
using v11321::callers_team;
using v11321::Clock;
using v11321::Dm;
using v11321::kStartingMask;
using v11321::listed;
using v11321::my_processors;
using v11321::name_of;
using v11321::narrowed;
using v11321::on_a_new_thread;
using v11321::placed_team;
using v11321::Processors;
using v11321::ScopedAffinity;
using v11321::seconds_since;
using v11321::Shots;
using v11321::Sv;
using v11321::Topology;
using P = PlacementStatus;

namespace {

// The longest a test waits for a thread or a status.
constexpr std::chrono::seconds kPatience(120);
constexpr std::uint64_t kSeed = 7;

#define EXPECT_PLACEMENT(got, want) EXPECT_EQ(name_of(got), name_of(want))

// Entangled, no two qubits alike, more than Clifford gates.
void layer(QuantumCircuit& qc, int salt) {
    const int n = qc.n_qubits;
    for (int q = 0; q < n; ++q) qc.ry(PI * (q + 1 + salt) / (n + 2 + salt), q);
    for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
    for (int q = 0; q < n; ++q) qc.h(q);
    qc.cp(PI / (5 + salt), n - 1, 0);
}

QuantumCircuit sampled_once(int n) {
    QuantumCircuit qc(n, n);
    layer(qc, 0);
    layer(qc, 1);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

QuantumCircuit walked_shot_by_shot(int n) {
    QuantumCircuit qc(n, n);
    layer(qc, 0);
    qc.measure(1, 1);
    layer(qc, 1);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// Wide enough that a gate is worth a team on any machine measured.
template <class Sim>
constexpr int kWidth = std::is_same_v<Sim, Dm> ? 8 : 16;

int distinct(const std::vector<Processors>& masks) {
    return static_cast<int>(std::set<Processors>(masks.begin(), masks.end()).size());
}

// A pool of this many threads, bound one to a processor by a call that ended.
void leave_a_bound_team(int threads, TeamLayout layout = TeamLayout::Packed) {
    const ScopedPlacement placement(ThreadPlacement::Auto);
    ASSERT_TRUE(placement.placed());
    detail::t_placement->hold();
    ASSERT_EQ(placed_team(layout, threads).size(), static_cast<std::size_t>(threads));
    EXPECT_EQ(detail::t_placement->failures(), 0u);
}

}  // namespace

class V11321Placement : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string why = v11321::no_placement_here();
        if (!why.empty()) GTEST_SKIP() << why;
        all_ = static_cast<int>(topology_.domain.size());
    }
    const Topology topology_{kStartingMask};
    int all_ = 0;  // every processor of the mask that is in a domain
};

// =============================================================================
// The status, by its cause
// =============================================================================

template <class Sim>
class V11321PlacementOf : public V11321Placement {};
class PlacementNames {
public:
    template <class Sim>
    static std::string GetName(int) {
        return std::is_same_v<Sim, Sv> ? "Statevector" : "DensityMatrix";
    }
};
using Placing = ::testing::Types<Sv, Dm>;
TYPED_TEST_SUITE(V11321PlacementOf, Placing, PlacementNames);

TYPED_TEST(V11321PlacementOf, EveryCauseIsNamed) {
    const QuantumCircuit qc = sampled_once(kWidth<TypeParam>);
    const auto report = [&](const TypeParam& sim) { return sim.run(qc, 10, kSeed, {}).execution; };
    on_a_new_thread([&] {
        TypeParam sim;
        const ExecutionReport r = report(sim);
        // Other work on a processor of the team's makes it give way.
        if (r.placement_releases == 0) {
            EXPECT_PLACEMENT(r.placement, P::Placed);
            EXPECT_EQ(r.placement_per_core, this->topology_.cores_known());
        } else {
            EXPECT_PLACEMENT(r.placement, P::GaveWay);
            EXPECT_FALSE(r.placement_per_core);
        }
        EXPECT_EQ(r.placement_failures, 0u);
    });
    const auto refused = [&](const TypeParam& sim, P why) {
        on_a_new_thread([&] {
            const ExecutionReport r = report(sim);
            EXPECT_PLACEMENT(r.placement, why);
            EXPECT_FALSE(r.placement_per_core);
            EXPECT_EQ(r.placement_moves + r.placement_releases + r.placement_failures, 0u);
        });
    };
    TypeParam off, grain, pinned;
    off.options.thread_placement = ThreadPlacement::None;
    refused(off, P::Off);
    grain.options.min_amplitudes_per_thread = 4096;
    refused(grain, P::GrainRule);
    pinned.options.threading_costs = v11321::costs_with(1e-6, 1e-9);
    refused(pinned, P::PinnedCosts);
    // What rules placement out altogether is named before what leaves it unused.
    off.options.min_amplitudes_per_thread = 4096;
    refused(off, P::Off);

    on_a_new_thread([&] {
        const ScopedAffinity one(listed(this->topology_.domains.back()));
        ASSERT_TRUE(one.ok());
        EXPECT_PLACEMENT(report(TypeParam{}).placement, P::OneDomain);
    });
#ifdef _OPENMP
    on_a_new_thread([&] {
        // OpenMP would allow a nested team here: the library declines one.
        omp_set_max_active_levels(2);
        std::optional<P> inside;
#pragma omp parallel num_threads(2)
#pragma omp single
        inside = report(TypeParam{}).placement;
        ASSERT_TRUE(inside.has_value());
        EXPECT_PLACEMENT(*inside, P::InsideParallelRegion);
    });
#endif
}

TEST_F(V11321Placement, ACallInsideAnotherHasAPlacementOfItsOwn) {
    on_a_new_thread([&] {
        const ScopedPlacement outer(ThreadPlacement::Auto);
        ASSERT_TRUE(outer.placed());
        PlacementContext* const outers = detail::t_placement;
        EXPECT_TRUE(detail::placement_in_force());
        {
            const ScopedPlacement inner(ThreadPlacement::None);
            EXPECT_PLACEMENT(inner.status(), P::Off);
            EXPECT_FALSE(detail::placement_in_force()) << "the outer call's layout is not inherited";
            EXPECT_EQ(detail::region_placement(TeamLayout::Packed).context, nullptr);
        }
        EXPECT_EQ(detail::t_placement, outers);
        EXPECT_EQ(detail::region_placement(TeamLayout::Packed).context, outers);
    });
    on_a_new_thread([] {
        EXPECT_EQ(detail::t_placement, nullptr);
        EXPECT_FALSE(detail::placement_in_force());
    });
}

// =============================================================================
// Packed and Spread
// =============================================================================

namespace {

// Everything the two layouts promise, for each team up to every processor of
// `mask` and two threads past it.
void check_layouts(const Processors& mask) {
    const ScopedAffinity narrow(listed(mask));
    ASSERT_TRUE(narrow.ok());
    const Topology topology(mask);
    ASSERT_GE(topology.domains.size(), 2u);
    const std::size_t all = topology.domain.size();
    const ScopedPlacement placement(ThreadPlacement::Auto);
    ASSERT_TRUE(placement.placed());
    PlacementContext& context = *detail::t_placement;
    context.hold();
    EXPECT_EQ(context.domains(), static_cast<int>(topology.domains.size()));
    EXPECT_EQ(context.processors(), static_cast<int>(all));
    std::size_t largest = 0;
    for (const Processors& d : topology.domains) largest = std::max(largest, d.size());
    EXPECT_EQ(context.domain_threads(), static_cast<int>(largest));
    ASSERT_EQ(context.per_core(), topology.cores_known());

    for (std::size_t n = 1; n <= all + 2; ++n) {
        std::map<TeamLayout, std::vector<std::size_t>> counts;  // per domain, by layout
        for (const TeamLayout layout : {TeamLayout::Packed, TeamLayout::Spread}) {
            SCOPED_TRACE(std::string(detail::team_layout_name(layout)) + ", " + std::to_string(n));
            const std::vector<Processors> team = placed_team(layout, static_cast<int>(n));
            ASSERT_EQ(team.size(), n);
            std::vector<std::size_t> order;  // the domains, as thread numbers reach them
            std::vector<Processors> used(topology.domains.size());
            std::size_t whole = 0;  // threads bound to a whole domain
            for (const Processors& m : team) {
                ASSERT_FALSE(m.empty());
                ASSERT_TRUE(topology.domain.contains(*m.begin()));
                const std::size_t d = topology.domain.at(*m.begin());
                if (order.empty() || order.back() != d) order.push_back(d);
                if (topology.cores_known() && m.size() == 1 && used[d].insert(*m.begin()).second)
                    continue;
                // Else it has a whole domain, which may be one processor.
                EXPECT_TRUE(topology.is_domain(m));
                ++whole;
            }
            if (!topology.cores_known()) {
                EXPECT_EQ(whole, n);
                continue;
            }
            EXPECT_EQ(std::set<std::size_t>(order.begin(), order.end()).size(), order.size())
                << "a domain's threads are one block of numbers";
            // One to a processor for as long as there are any.
            EXPECT_EQ(whole, n > all ? n - all : 0);

            std::vector<std::size_t>& count = counts[layout];
            for (const Processors& u : used) count.push_back(u.size());
            const auto capacity = [&](std::size_t d) { return topology.domains[d].size(); };
            if (layout == TeamLayout::Packed) {
                // Each domain is full before the next is begun.
                for (std::size_t i = 0; i + 1 < order.size(); ++i)
                    EXPECT_EQ(count[order[i]], capacity(order[i]));
            } else {
                for (std::size_t a = 0; a < count.size(); ++a)
                    for (std::size_t b = 0; b < count.size(); ++b)
                        if (count[a] < capacity(a)) {
                            EXPECT_LE(count[b], count[a] + 1);
                        }
            }
            const std::size_t caller = *team[0].begin();
            for (std::size_t d = 0; d < used.size(); ++d) {
                SCOPED_TRACE("domain " + std::to_string(d));
                // Every core once before any core twice, but for the caller's:
                // its siblings are the last its domain fills.
                const std::size_t cores = topology.cores_of(topology.domains[d]);
                EXPECT_EQ(topology.cores_of(used[d]), std::min(used[d].size(), cores));
                if (topology.domain.at(caller) != d) continue;
                const std::size_t siblings = topology.width_at(caller) - 1;
                const std::size_t before = capacity(d) - siblings;
                const auto on_core = std::count_if(used[d].begin(), used[d].end(), [&](auto p) {
                    return topology.core.at(p) == topology.core.at(caller);
                });
                EXPECT_EQ(static_cast<std::size_t>(on_core),
                          1 + (used[d].size() > before ? used[d].size() - before : 0));
            }
        }
        if (topology.cores_known() && n <= all) {
            EXPECT_EQ(context.layouts_differ(static_cast<int>(n)),
                      counts[TeamLayout::Packed] != counts[TeamLayout::Spread])
                << n << " threads";
        }
    }
    EXPECT_EQ(context.failures(), 0u);
}

}  // namespace

TEST_F(V11321Placement, PackedFillsTheDomainsInTurnAndSpreadEvensThem) {
    on_a_new_thread([] { check_layouts(kStartingMask); });
}

TEST_F(V11321Placement, ALayoutUsesWhatTheMaskLeavesOfEachDomain) {
    // One domain whole, one processor of every other.
    Processors lopsided = topology_.domains[0];
    for (std::size_t d = 1; d < topology_.domains.size(); ++d)
        lopsided.insert(*topology_.domains[d].rbegin());
    on_a_new_thread([&] { check_layouts(lopsided); });
    if (!topology_.cores_known()) return;
    // Every second core without its first processor: the one left still puts the
    // core in the first round.
    Processors holes = kStartingMask;
    std::set<std::size_t> seen;
    for (const auto& [processor, core] : topology_.core)
        if (seen.insert(core).second && core % 2 == 1 && topology_.width_at(processor) > 1)
            holes.erase(processor);
    if (holes != kStartingMask) on_a_new_thread([&] { check_layouts(holes); });
}

TEST_F(V11321Placement, AnUnplacedRegionRunsOnTheStartingMask) {
    on_a_new_thread([&] {
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        detail::t_placement->hold();
        for (int i = 0; i < 3; ++i) {
            const std::vector<Processors> bound = placed_team(TeamLayout::Packed, 2);
            ASSERT_EQ(bound.size(), 2u);
            EXPECT_NE(bound[0], kStartingMask);
            const std::vector<Processors> free = placed_team(TeamLayout::Unplaced, all_);
            ASSERT_EQ(free.size(), static_cast<std::size_t>(all_));
            for (const Processors& m : free) EXPECT_EQ(m, kStartingMask);
        }
    });
}

TEST_F(V11321Placement, WorkersStartedByABoundCallerRunOnTheStartingMask) {
#if defined(__linux__)
    on_a_new_thread([] {
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        detail::t_placement->hold();
        ASSERT_EQ(placed_team(TeamLayout::Packed, 2).size(), 2u);
        ASSERT_NE(my_processors(), kStartingMask);
        // More threads than the process has: some are started here, and a new
        // thread inherits the mask of the one that starts it.
        const auto threads = std::distance(std::filesystem::directory_iterator("/proc/self/task"),
                                           std::filesystem::directory_iterator{});
        const auto team = placed_team(TeamLayout::Unplaced, static_cast<int>(threads) + 2);
        ASSERT_GT(team.size(), static_cast<std::size_t>(threads));
        for (const Processors& m : team) EXPECT_EQ(m, kStartingMask);
    });
#endif
}

TEST_F(V11321Placement, ANestedRegionStaysOnItsThreadsPlace) {
#ifdef _OPENMP
    on_a_new_thread([] {
        omp_set_max_active_levels(2);
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        detail::t_placement->hold();
        const RegionPlacement outer = detail::region_placement(TeamLayout::Spread);
        Processors before, inner, after;
        int level = 0;
#pragma omp parallel num_threads(2)
        {
            detail::enter_region(outer);
            if (omp_get_thread_num() == 0) {
                before = my_processors();
                const RegionPlacement nested = detail::region_placement(TeamLayout::Unplaced);
#pragma omp parallel num_threads(2)
                {
                    detail::enter_region(nested);
                    if (omp_get_thread_num() == 0) {
                        inner = my_processors();
                        level = omp_get_level();
                    }
                }
                after = my_processors();
            }
        }
        EXPECT_EQ(level, 2);
        EXPECT_NE(before, kStartingMask);
        EXPECT_EQ(inner, before);
        EXPECT_EQ(after, before);
    });
    EXPECT_EQ(my_processors(), kStartingMask);
#endif
}

// =============================================================================
// What a call leaves behind
// =============================================================================

TEST_F(V11321Placement, TheCallerHasItsMaskBackHoweverTheCallEnds) {
    on_a_new_thread([&] {
        for (const bool fails : {false, true}) {
            SCOPED_TRACE(fails ? "a throw" : "a return");
            try {
                const ScopedPlacement placement(ThreadPlacement::Auto);
                ASSERT_TRUE(placement.placed());
                detail::t_placement->hold();
                (void)placed_team(TeamLayout::Packed, all_);
                ASSERT_NE(my_processors(), kStartingMask);
                if (fails) throw std::runtime_error("the call fails");
            } catch (const std::runtime_error&) {
            }
            EXPECT_EQ(my_processors(), kStartingMask);
            Processors started;
            std::thread([&] { started = my_processors(); }).join();
            EXPECT_EQ(started, kStartingMask) << "a thread started afterwards inherits it";
        }
    });
}

TYPED_TEST(V11321PlacementOf, ARunGivesTheCallersMaskBack) {
    const int n = kWidth<TypeParam>;
    if (hw::available_threads() < 2) GTEST_SKIP() << "one thread has no team to place";
    for (const bool fails : {false, true}) {
        SCOPED_TRACE(fails ? "a failing run" : "a run");
        QuantumCircuit qc(n, n);
        layer(qc, 0);
        if (fails) v11321::poison(qc, 0);
        for (int q = 0; q < n; ++q) qc.measure(q, q);
        on_a_new_thread([&] {
            const auto teams = TypeParam{}.run(sampled_once(n), 10, kSeed, {}).execution.kernel_teams;
            if (std::none_of(teams.begin(), teams.end(),
                             [](const KernelTeamUse& t) {
                                 return t.max_team > 1 && t.packed + t.spread > 0;
                             }))
                GTEST_SKIP() << "one thread is the fastest team here, and has no place";
            // Where other work holds a processor the team is unbound for a time.
            const auto t0 = Clock::now();
            bool bound = false;
            while (!bound && Clock::now() - t0 < kPatience) {
                RunPlan plan = v11321::unsaved();
                plan.observations.observe(
                    Anchor::after_instruction(n), std::make_shared<CallbackObserver>([&](const auto&) {
                        bound = bound || my_processors() != kStartingMask;
                    }));
                const TypeParam sim;
                if (fails) {
                    EXPECT_TRUE(v11311::thrown<RuntimeFailure>(
                                    [&] { (void)sim.run(qc, 10, kSeed, {}, plan); })
                                    .has_value());
                } else {
                    (void)sim.run(qc, 10, kSeed, {}, plan);
                }
                ASSERT_EQ(my_processors(), kStartingMask);
            }
            EXPECT_TRUE(bound) << "no run bound its calling thread";
        });
    }
}

TEST_F(V11321Placement, WorkersStayBoundUntilARegionWithoutPlacement) {
    on_a_new_thread([&] {
        const int team = static_cast<int>(topology_.domains[0].size());
        if (team < 2) GTEST_SKIP() << "a domain of one processor has no worker";
        leave_a_bound_team(team);
        const std::vector<Processors> kept = callers_team(team);
        EXPECT_EQ(narrowed(kept), team - 1);
        EXPECT_EQ(distinct({kept.begin() + 1, kept.end()}), topology_.cores_known() ? team - 1 : 1);
        // A call that asks for none, and one that has none to give.
        for (const ThreadPlacement option : {ThreadPlacement::None, ThreadPlacement::Auto}) {
            leave_a_bound_team(all_);
            const ScopedPlacement placement(option);
            (void)placed_team(TeamLayout::Unplaced, all_);
            EXPECT_EQ(narrowed(callers_team(all_)), 0);
        }
        leave_a_bound_team(all_);
        (void)placed_team(TeamLayout::Packed, all_);  // outside any call
        EXPECT_EQ(narrowed(callers_team(all_)), 0);
    });
}

TEST_F(V11321Placement, EveryUnplacedRegionOfTheLibraryFreesTheWorkers) {
    const int all = static_cast<int>(hw::available_threads());
    if (all < 2) GTEST_SKIP() << "one thread has no worker";
    const auto frees = [&](const char* what, const std::function<void()>& work) {
        SCOPED_TRACE(what);
        on_a_new_thread([&] {
            leave_a_bound_team(all);
            ASSERT_GT(narrowed(callers_team(all)), 0);
            // A dynamic schedule can leave a thread without work, and then where it
            // was: nothing but the region under test runs in between.
            const auto t0 = Clock::now();
            int left = all;
            while (left > 0 && Clock::now() - t0 < std::chrono::seconds(20)) {
                work();
                left = narrowed(callers_team(all));
            }
            EXPECT_EQ(left, 0);
        });
    };
    const SparsePauliOp zz({{"ZIZ", Complex128(1, 0)}});
    frees("Estimator::run_batch", [&] {
        QuantumCircuit qc(3);
        qc.ry(0.3, 0).cx(0, 1).ry(0.7, 2);
        Estimator estimator;
        (void)estimator.run_batch(qc, zz,
                                  std::vector<std::vector<double>>(static_cast<std::size_t>(8 * all)));
    });
    frees("SparsePauliOp::expectation_value_batch", [&] {
        const Statevector state(3);
        const std::vector<const Statevector*> states(static_cast<std::size_t>(all), &state);
        (void)zz.expectation_value_batch(states);
    });
    frees("QuditStatevector::apply_1qudit", [] {
        QuditStatevector q(8, 3);  // 3^8 amplitudes, above the serial cut of 2^12
        q.apply_1qudit(0, {{1, 0}, {0, 0}, {0, 0}, {0, 0}, {1, 0}, {0, 0}, {0, 0}, {0, 0}, {1, 0}});
    });
    frees("a Clifford shot team", [&] {
        Shots s;
        s.team = all;
        (void)v11321::Clifford{}.run(v11321::trajectory(5, 5), 4096, kSeed, s);
    });
    frees("a run without placement", [] {
        Sv sim;
        sim.options.thread_placement = ThreadPlacement::None;
        sim.options.min_amplitudes_per_thread = 1;
        (void)sim.run(sampled_once(14), 10, kSeed, {});
    });
}

TEST_F(V11321Placement, NoTwoKeptWorkersShareAProcessor) {
    if (!topology_.cores_known()) GTEST_SKIP() << "the cores are not known: domains are shared";
    on_a_new_thread([&] {
        const int domain = static_cast<int>(topology_.domains[0].size());
        const std::vector<int> sizes = {all_, domain, std::max(1, domain / 2), 2, all_ - 1,
                                        std::max(1, all_ / 2 + 1)};
        for (int i = 0; i < 60; ++i) {
            const int size = sizes[static_cast<std::size_t>(i) % sizes.size()];
            const TeamLayout layout = i % 7 < 4 ? TeamLayout::Packed : TeamLayout::Spread;
            leave_a_bound_team(size, layout);
            Processors held;
            const std::vector<Processors> kept = callers_team(all_);
            for (std::size_t t = 1; t < kept.size(); ++t) {
                if (kept[t] == kStartingMask) continue;
                ASSERT_EQ(kept[t].size(), 1u);
                ASSERT_TRUE(held.insert(*kept[t].begin()).second)
                    << "after call " << i << ", processor " << *kept[t].begin();
            }
            ASSERT_EQ(my_processors(), kStartingMask);
        }
    });
}

TEST_F(V11321Placement, ANarrowedCallersNextTeamStaysInsideItsMask) {
    Processors half;
    for (const Processors& d : topology_.domains) {
        auto p = d.begin();
        for (std::size_t i = 0; i < (d.size() + 1) / 2; ++i) half.insert(*p++);
    }
    if (half == kStartingMask) GTEST_SKIP() << "domains of one processor";
    on_a_new_thread([&] {
        leave_a_bound_team(all_);
        const ScopedAffinity narrow(listed(half));
        ASSERT_TRUE(narrow.ok());
        {
            const ScopedPlacement placement(ThreadPlacement::Auto);
            ASSERT_TRUE(placement.placed());
            detail::t_placement->hold();
            for (const Processors& m : placed_team(TeamLayout::Packed, static_cast<int>(half.size())))
                EXPECT_TRUE(std::includes(half.begin(), half.end(), m.begin(), m.end()));
        }
        EXPECT_EQ(my_processors(), half);
        // Released, the team's workers go to the mask they were bound under.
        (void)placed_team(TeamLayout::Unplaced, static_cast<int>(half.size()));
        EXPECT_EQ(narrowed(callers_team(static_cast<int>(half.size())), half), 0);
    });
}

TEST_F(V11321Placement, AWidenedMaskReachesTheWorkersAtTheNextCall) {
    Processors two;  // the first processor of the first two domains
    for (std::size_t d = 0; d < 2; ++d) two.insert(*topology_.domains[d].begin());
    if (two == kStartingMask) GTEST_SKIP() << "nothing narrower to begin with";
    for (const ThreadPlacement option : {ThreadPlacement::None, ThreadPlacement::Auto}) {
        SCOPED_TRACE(to_string(option));
        on_a_new_thread([&] {
            {
                const ScopedAffinity narrow(listed(two));
                ASSERT_TRUE(narrow.ok());
                leave_a_bound_team(2);
                (void)placed_team(TeamLayout::Unplaced, 2);
                ASSERT_EQ(callers_team(2).at(1), two);
            }
            ASSERT_EQ(my_processors(), kStartingMask);
            const ScopedPlacement placement(option);
            for (const Processors& m : placed_team(TeamLayout::Unplaced, 2))
                EXPECT_EQ(m, kStartingMask);
        });
    }
}

// The kinds of call that open a team without placement: with no scope at all,
// with one that asks for none, with one that has none to give (the mask is in
// one domain), with one that leaves the region Unplaced, and the library's own
// regions outside a simulator.
TEST_F(V11321Placement, AChangedMaskReachesTheWorkersOfEveryKindOfCall) {
#ifdef _OPENMP
    if (all_ < 3) GTEST_SKIP() << "no mask between two processors and all of them";
    const Processors two{*topology_.domains[0].begin(), *topology_.domains[1].begin()};
    Processors one_domain = topology_.domains[0];
    if (one_domain.size() < 2) GTEST_SKIP() << "a domain of one processor";
    const SparsePauliOp zz({{"ZIZ", Complex128(1, 0)}});
    const Statevector state(3);
    const std::vector<std::pair<const char*, std::function<void()>>> kinds = {
        {"no scope", [] { (void)placed_team(TeamLayout::Unplaced, 2); }},
        {"None",
         [] {
             const ScopedPlacement placement(ThreadPlacement::None);
             (void)placed_team(TeamLayout::Unplaced, 2);
         }},
        {"Auto",
         [] {
             const ScopedPlacement placement(ThreadPlacement::Auto);
             (void)placed_team(TeamLayout::Unplaced, 2);
         }},
        {"QuditStatevector::apply_1qudit",
         [] {
             QuditStatevector q(8, 3);  // 3^8 amplitudes, above the serial cut of 2^12
             q.apply_1qudit(0, {{1, 0}, {0, 0}, {0, 0}, {0, 0}, {1, 0}, {0, 0}, {0, 0}, {0, 0}, {1, 0}});
         }},
        {"SparsePauliOp::expectation_value_batch",
         [&] {
             (void)zz.expectation_value_batch(std::vector<const Statevector*>(8, &state));
         }},
        {"a Clifford shot team",
         [] {
             Shots shots;
             shots.team = 2;
             (void)v11321::Clifford{}.run(v11321::trajectory(5, 5), 4096, kSeed, shots);
         }},
    };
    const std::vector<std::pair<Processors, Processors>> changes = {
        {two, kStartingMask}, {kStartingMask, two}, {two, one_domain}};
    for (const auto& entry : kinds) {
        // Named references, not a structured binding: clang 18 refuses a lambda
        // capture of a structured binding in any file compiled with -fopenmp.
        const auto& kind = entry.first;
        const auto& call = entry.second;
        for (const auto& change : changes) {
            const Processors& before = change.first;
            const Processors& after = change.second;
            // A worker still bound when the mask changes, and one released.
            for (const bool released : {false, true}) {
                SCOPED_TRACE(std::string(kind) + ", " + std::to_string(before.size()) + " to " +
                             std::to_string(after.size()) + (released ? ", released" : ", bound"));
                on_a_new_thread([&] {
                    omp_set_num_threads(2);
                    ASSERT_TRUE(v11321::run_on(before));
                    leave_a_bound_team(2);
                    if (released) {
                        (void)placed_team(TeamLayout::Unplaced, 2);
                        ASSERT_EQ(callers_team(2).at(1), before);
                    }
                    ASSERT_TRUE(v11321::run_on(after));
                    call();
                    EXPECT_EQ(callers_team(2).at(1), after);
                    EXPECT_EQ(my_processors(), after);
                });
            }
        }
    }
#endif
}

TEST_F(V11321Placement, AWorkerReleasedToANewMaskFollowsTheNextChangeToo) {
    if (all_ < 3) GTEST_SKIP() << "no mask between two processors and all of them";
    const Processors two{*topology_.domains[0].begin(), *topology_.domains[1].begin()};
    on_a_new_thread([&] {
        // Bound under every processor and released under two, then back.
        leave_a_bound_team(2);
        for (const Processors& mask : {two, kStartingMask, two}) {
            ASSERT_TRUE(v11321::run_on(mask));
            (void)placed_team(TeamLayout::Unplaced, 2);
            EXPECT_EQ(callers_team(2).at(1), mask);
        }
    });
}

TEST_F(V11321Placement, AReleasedWorkerTheCallerPlacedIsLeftAlone) {
#ifdef _OPENMP
    if (all_ < 3) GTEST_SKIP() << "no mask between two processors and all of them";
    const Processors two{*topology_.domains[0].begin(), *topology_.domains[1].begin()};
    const Processors own{*kStartingMask.rbegin()};
    for (const ThreadPlacement option : {ThreadPlacement::None, ThreadPlacement::Auto}) {
        SCOPED_TRACE(to_string(option));
        on_a_new_thread([&] {
            const auto call = [&] {
                const ScopedPlacement placement(option);
                (void)placed_team(TeamLayout::Unplaced, 2);
            };
            leave_a_bound_team(2);
            call();
#pragma omp parallel num_threads(2)
            if (omp_get_thread_num() == 1) (void)v11321::run_on(own);
            for (const Processors& mask : {kStartingMask, two, kStartingMask}) {
                ASSERT_TRUE(v11321::run_on(mask));
                call();
                EXPECT_EQ(callers_team(2).at(1), own);
            }
            // The library's again once a placed call has bound it.
            leave_a_bound_team(2);
            call();
            EXPECT_EQ(callers_team(2).at(1), kStartingMask);
        });
    }
#endif
}

TEST_F(V11321Placement, AWorkerReleasedForAnotherCallersTeamFollowsItsOwnCaller) {
#if defined(__linux__) && defined(_OPENMP)
    if (!topology_.cores_known()) GTEST_SKIP() << "the cores are not known: domains are shared";
    on_a_new_thread([&] {
        const Processors& domain = topology_.domains[0];
        leave_a_bound_team(all_);
        // A second caller's team wants the same processors.
        std::thread([&] {
            leave_a_bound_team(all_);
            EXPECT_EQ(narrowed(callers_team(all_)), all_ - 1);
        }).join();
        ASSERT_EQ(narrowed(callers_team(all_)), 0) << "the first caller's workers were released";
        ASSERT_TRUE(v11321::run_on(domain));
        (void)placed_team(TeamLayout::Unplaced, all_);
        EXPECT_EQ(narrowed(callers_team(all_), domain), 0);
    });
#endif
}

TEST_F(V11321Placement, ABoundCallersBindingIsNotTakenForItsMask) {
#ifdef _OPENMP
    // A call without placement made from inside a placed one, whose calling
    // thread is bound to one processor.
    for (const ThreadPlacement option : {ThreadPlacement::None, ThreadPlacement::Auto}) {
        SCOPED_TRACE(to_string(option));
        on_a_new_thread([&] {
            const ScopedPlacement outer(ThreadPlacement::Auto);
            ASSERT_TRUE(outer.placed());
            detail::t_placement->hold();
            (void)placed_team(TeamLayout::Packed, 2);
            ASSERT_NE(my_processors(), kStartingMask);
            const ScopedPlacement inner(option);
            ASSERT_FALSE(inner.placed());
            (void)placed_team(TeamLayout::Unplaced, 2);
            EXPECT_EQ(callers_team(2).at(1), kStartingMask);
        });
    }
    // A worker that a region of the caller's own makes a calling thread, while
    // it is bound.
    on_a_new_thread([&] {
        omp_set_max_active_levels(2);
        leave_a_bound_team(all_);
        std::vector<std::vector<Processors>> inner(2);
#pragma omp parallel num_threads(2)
        inner[static_cast<std::size_t>(omp_get_thread_num())] = placed_team(TeamLayout::Unplaced, 2);
        for (const std::vector<Processors>& team : inner)
            for (const Processors& m : team) EXPECT_EQ(m, kStartingMask);
    });
#endif
}

TEST_F(V11321Placement, AWorkerMovedByTheCallerIsBoundAgain) {
#if defined(__linux__) && defined(_OPENMP)
    if (!topology_.cores_known()) GTEST_SKIP() << "the cores are not known";
    if (all_ < 3) GTEST_SKIP() << "fewer than two workers with a processor each";
    on_a_new_thread([&] {
        leave_a_bound_team(all_);
        const std::vector<Processors> was = callers_team(all_);
        // To where the last worker is.
        const Processors far = was.back();
        ASSERT_NE(was[1], far);
#pragma omp parallel num_threads(all_)
        if (omp_get_thread_num() == 1) (void)v11321::run_on(far);
        ASSERT_EQ(callers_team(all_)[1], far);
        leave_a_bound_team(all_);
        EXPECT_EQ(callers_team(all_)[1], was[1]);
    });
#endif
}

TEST_F(V11321Placement, AForkedChildLeavesTheParentsWorkersAlone) {
#if defined(__linux__)
    on_a_new_thread([&] {
        leave_a_bound_team(all_);
        const std::vector<Processors> before = callers_team(all_);
        int status = -1;
        // Forked from a thread without workers: an OpenMP runtime need not
        // survive a fork of the thread that has them.
        std::thread([&] {
            const pid_t child = ::fork();
            if (child == 0) {
                bool ok = false;
                {
                    const ScopedPlacement placement(ThreadPlacement::Auto);
                    ok = placement.placed();
                    if (ok) {
                        detail::t_placement->hold();
                        const auto team = placed_team(TeamLayout::Spread, all_);
                        ok = team.size() == before.size() && detail::t_placement->failures() == 0 &&
                             narrowed(team) == all_ - 1;
                    }
                }
                ::_exit(ok ? 0 : 1);
            }
            ASSERT_GT(child, 0);
            const auto t0 = Clock::now();
            while (::waitpid(child, &status, WNOHANG) == 0) {
                if (Clock::now() - t0 > kPatience) {
                    ::kill(child, SIGKILL);
                    ::waitpid(child, &status, 0);
                    FAIL() << "the child never ended";
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }).join();
        EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "status " << status;
        EXPECT_EQ(callers_team(all_), before);
    });
#endif
}

// =============================================================================
// Results
// =============================================================================

TYPED_TEST(V11321PlacementOf, TheResultsAreTheSameBitsPlacedOrNot) {
    for (const int n : {kWidth<TypeParam> - 3, kWidth<TypeParam>}) {
        for (const QuantumCircuit& qc : {sampled_once(n), walked_shot_by_shot(n)}) {
            TypeParam none;
            none.options.thread_placement = ThreadPlacement::None;
            const auto want = none.run(qc, 20, kSeed, {});
            for (const int threads : {0, 2, std::max(2, this->all_ / 2)}) {
                SCOPED_TRACE(std::to_string(n) + " qubits, at most " + std::to_string(threads));
                Shots s;
                s.max_threads = threads;
                const auto got = TypeParam{}.run(qc, 20, kSeed, s);
                EXPECT_EQ(got.counts, want.counts);
                EXPECT_TRUE(v11321::same_bits(got.final_state, want.final_state));
            }
        }
    }
}

TEST_F(V11321Placement, ConcurrentCallersGetTheCountsOfOne) {
    const QuantumCircuit qc = sampled_once(14);
    const auto want = Sv{}.run(qc, 1000, kSeed, {}).counts;
    std::atomic<int> wrong_counts{0}, wrong_masks{0};
    std::vector<std::thread> callers;
    for (int k = 0; k < 4; ++k)
        callers.emplace_back([&, k] {
            for (int i = 0; i < 20; ++i) {
                if (Sv{}.run(qc, 1000, kSeed, {}).counts != want) ++wrong_counts;
                if (my_processors() != kStartingMask) ++wrong_masks;
                {
                    const ScopedPlacement placement(ThreadPlacement::Auto);
                    (void)placed_team(i % 2 ? TeamLayout::Spread : TeamLayout::Packed,
                                      std::max(1, all_ / (1 + k % 3)));
                }
                if (my_processors() != kStartingMask) ++wrong_masks;
            }
        });
    for (std::thread& t : callers) t.join();
    EXPECT_EQ(wrong_counts.load(), 0);
    EXPECT_EQ(wrong_masks.load(), 0);
}

// =============================================================================
// The processor groups of a split run
// =============================================================================

namespace {

void check_groups(const Processors& mask) {
    const ScopedAffinity narrow(listed(mask));
    ASSERT_TRUE(narrow.ok());
    const Topology topology(mask);
    const std::size_t domains = topology.domains.size();
    const ScopedPlacement placement(ThreadPlacement::Auto);
    ASSERT_TRUE(placement.placed());
    PlacementContext& context = *detail::t_placement;
    context.hold();
    EXPECT_TRUE(context.groups(0).empty());
    if (!topology.cores_known()) {
        const std::vector<ProcessorGroup> whole = context.groups(1);
        ASSERT_EQ(whole.size(), domains);
        for (const ProcessorGroup& g : whole) EXPECT_EQ(g.cores, 0);
        EXPECT_TRUE(context.groups(2).empty());
        return;
    }
    const std::size_t caller = *placed_team(TeamLayout::Packed, 1).at(0).begin();
    std::size_t fewest = topology.core.size(), most = 0;  // cores in a domain
    for (const Processors& d : topology.domains) {
        fewest = std::min(fewest, topology.cores_of(d));
        most = std::max(most, topology.cores_of(d));
    }
    for (std::size_t per = 1; per <= most + 1; ++per) {
        SCOPED_TRACE(std::to_string(per) + " to a domain");
        const std::vector<ProcessorGroup> groups = context.groups(static_cast<int>(per));
        if (per > fewest) {
            EXPECT_TRUE(groups.empty());
            continue;
        }
        ASSERT_EQ(groups.size(), per * domains);
        Processors taken;
        std::vector<std::size_t> smallest(domains, topology.core.size()), widest(domains, 0);
        for (std::size_t g = 0; g < groups.size(); ++g) {
            SCOPED_TRACE("group " + std::to_string(g));
            const std::vector<std::size_t>& cpus = groups[g].layout->cpus;
            ASSERT_FALSE(cpus.empty());
            const Processors here(cpus.begin(), cpus.end());
            EXPECT_EQ(static_cast<std::size_t>(groups[g].processors), here.size());
            const std::size_t cores = topology.cores_of(here);
            EXPECT_EQ(static_cast<std::size_t>(groups[g].cores), cores);
            const std::size_t d = topology.domain.at(cpus[0]);
            std::size_t whole = 0;
            for (const std::size_t p : here) {
                EXPECT_TRUE(taken.insert(p).second) << "processor " << p << " in two groups";
                EXPECT_EQ(topology.domain.at(p), d);
            }
            std::set<std::size_t> ids;
            for (const std::size_t p : here)
                if (ids.insert(topology.core.at(p)).second) whole += topology.width_at(p);
            EXPECT_EQ(whole, here.size()) << "a core is cut in two";
            // One of every core first, the siblings of the first core last.
            EXPECT_EQ(topology.cores_of({cpus.begin(), cpus.begin() + static_cast<long>(cores)}),
                      cores);
            const std::size_t siblings = topology.width_at(cpus[0]) - 1;
            for (std::size_t i = 1; i < cpus.size(); ++i)
                EXPECT_EQ(topology.core.at(cpus[i]) == topology.core.at(cpus[0]),
                          i >= cpus.size() - siblings);
            smallest[d] = std::min(smallest[d], cores);
            widest[d] = std::max(widest[d], cores);
        }
        EXPECT_EQ(taken.size(), topology.domain.size()) << "every domain is covered";
        for (std::size_t d = 0; d < domains; ++d) EXPECT_LE(widest[d], smallest[d] + 1);
        EXPECT_EQ(groups[0].layout->cpus[0], caller);
        // The first k groups are spread over the domains.
        for (std::size_t g = 0; g < groups.size(); ++g)
            EXPECT_EQ(topology.domain.at(groups[g].layout->cpus[0]),
                      topology.domain.at(groups[g % domains].layout->cpus[0]));
        // The same cut is the same groups: a kept binding is known by them.
        EXPECT_EQ(context.groups(static_cast<int>(per))[0].layout, groups[0].layout);
    }
}

}  // namespace

TEST_F(V11321Placement, GroupsAreWholeCoresAndCoverEveryDomain) {
    on_a_new_thread([] { check_groups(kStartingMask); });
    // Domains of different sizes: the smallest says how many groups there can be.
    Processors lopsided = kStartingMask;
    const Processors& first = topology_.domains[0];
    auto p = first.begin();
    for (std::size_t i = 0; i < first.size() / 2; ++i) lopsided.erase(*p++);
    on_a_new_thread([&] { check_groups(lopsided); });
    on_a_new_thread([] {
        const ScopedPlacement off(ThreadPlacement::None);
        EXPECT_TRUE(detail::t_placement->groups(1).empty());
    });
}

// =============================================================================
// Leftover workers, and when the team looks
// =============================================================================

namespace {

// Parks the workers that a Packed team of each size up to `limit` leaves over,
// where `chosen` takes their number and that of the processors to spare.
// Returns how many sizes it took.
int check_parking(const Topology& topology, int limit,
                  const std::function<bool(std::size_t, std::size_t)>& chosen) {
    int taken = 0;
    const ScopedPlacement placement(ThreadPlacement::Auto);
    EXPECT_TRUE(placement.placed());
    if (!placement.placed()) return taken;
    detail::t_placement->hold();
    for (int size = 1; size < limit; ++size) {
        SCOPED_TRACE(std::to_string(size) + " threads");
        const TeamChoice next{size, TeamLayout::Packed};
        const std::vector<Processors> team = placed_team(next.layout, size);
        Processors used;  // the domains of the team, whole
        for (const Processors& m : team) {
            const Processors& d = topology.domains[topology.domain.at(*m.begin())];
            used.insert(d.begin(), d.end());
        }
        const std::size_t spare = topology.domain.size() - used.size();
        const std::size_t over = static_cast<std::size_t>(limit) - team.size();
        EXPECT_EQ(detail::leftover_workers_can_park(next), spare > 0);
        if (spare == 0 || !chosen(over, spare)) continue;
        ++taken;
        (void)placed_team(TeamLayout::Spread, limit);
        (void)placed_team(next.layout, size);
        EXPECT_TRUE(detail::park_leftover_workers(next));
        const std::vector<Processors> now = callers_team(limit);
        EXPECT_EQ(now.size(), static_cast<std::size_t>(limit));
        Processors held;
        int in_the_way = 0;
        for (std::size_t t = 1; t < now.size(); ++t) {
            if (t < team.size()) {
                EXPECT_EQ(now[t], team[t]) << "the team's own thread " << t << " was moved";
                continue;
            }
            in_the_way += std::any_of(now[t].begin(), now[t].end(),
                                      [&](std::size_t p) { return used.contains(p); });
            if (over > spare) {
                EXPECT_TRUE(topology.is_domain(now[t])) << "thread " << t;
            }
            if (topology.cores_known() && over <= spare) {
                EXPECT_EQ(now[t].size(), 1u);
                EXPECT_TRUE(held.insert(*now[t].begin()).second) << "two on one processor";
            }
        }
        EXPECT_EQ(in_the_way, 0) << "of " << over << " leftover threads may run in the team's domains";
        // Parked, they are out of the way: nobody waits for them to sleep.
        const detail::LeftoverWorkers leftover;
        EXPECT_FALSE(leftover.clear_for(next));
    }
    return taken;
}

}  // namespace

TEST_F(V11321Placement, LeftoverWorkersWaitInTheDomainsTheTeamDoesNotUse) {
    const int limit = static_cast<int>(hw::available_threads());
    on_a_new_thread([&] {
        if (check_parking(topology_, limit, [](auto over, auto spare) { return over <= spare; }) == 0)
            GTEST_SKIP() << "no team leaves over as few threads as it leaves processors";
    });
}

TEST_F(V11321Placement, MoreLeftoverWorkersThanSpareProcessorsStayOutOfTheTeamsWay) {
    const int limit = static_cast<int>(hw::available_threads());
    on_a_new_thread([&] {
        if (check_parking(topology_, limit, [](auto over, auto spare) { return over > spare; }) == 0)
            GTEST_SKIP() << "no team leaves over more threads than processors";
    });
}

TEST_F(V11321Placement, AWorkerParkedInADomainIsBoundAgainOnlyOnceItHasLeftIt) {
#if defined(__linux__) && defined(_OPENMP)
    const int limit = static_cast<int>(hw::available_threads());
    if (limit < 3) GTEST_SKIP() << "fewer than two workers";
    on_a_new_thread([&] {
        const TeamChoice alone{1, TeamLayout::Packed};
        // Returns the mask of the last worker once it is parked in a call of its own.
        const auto parked = [&] {
            const ScopedPlacement placement(ThreadPlacement::Auto);
            EXPECT_TRUE(placement.placed());
            detail::t_placement->hold();
            EXPECT_TRUE(detail::park_leftover_workers(alone));
            return callers_team(limit).back();
        };
        const auto move_last_to = [&](std::size_t processor) {
#pragma omp parallel num_threads(limit)
            if (omp_get_thread_num() == limit - 1) (void)v11321::run_on({processor});
        };
        const Processors whole = parked();
        if (whole.size() < 2) GTEST_SKIP() << "a processor for every worker left over";
        ASSERT_TRUE(topology_.is_domain(whole));
        // A mask of one processor of its domain stays on the worker, which shows
        // that nothing bound it again.
        const Processors one{*whole.begin()};
        move_last_to(*one.begin());
        EXPECT_EQ(parked(), one) << "bound again where it was";
        for (const Processors& d : topology_.domains) {
            if (d == whole) continue;
            move_last_to(*d.begin());
            EXPECT_EQ(parked(), whole);
        }
    });
#endif
}

// On a layout made up for it, whose domains differ in size: where the workers go
// is worked out from the layout alone, and no thread is bound.
TEST(V11321Parking, LeftoverWorkersAreSharedOutByTheSizeOfTheDomains) {
    for (const bool per_core : {true, false}) {
        SCOPED_TRACE(per_core ? "a processor each" : "whole domains");
        auto layout = std::make_shared<detail::DomainLayout>();
        layout->capacity = {4, 1, 6, 3};
        const int domains = static_cast<int>(layout->capacity.size());
        layout->masks.resize(layout->capacity.size());
        for (const int processors : layout->capacity) {
            layout->first_cpu.push_back(static_cast<int>(layout->cpus.size()));
            for (int i = 0; i < processors; ++i) layout->cpus.push_back(layout->cpus.size());
        }
        layout->per_core = per_core;
        const int all = static_cast<int>(layout->cpus.size());
        const PlacementContext none(false);
        const PlacementContext context(none, ProcessorGroup{layout, all, 0});
        for (int threads = 1; threads <= all; ++threads) {
            const TeamChoice team{threads, TeamLayout::Packed};
            // The first domain the team leaves free: it fills them in order.
            int first = 0, spare = all;
            for (int t = threads; t > 0; t -= layout->capacity[static_cast<std::size_t>(first++)])
                spare -= layout->capacity[static_cast<std::size_t>(first)];
            for (int over = 1; over <= 3 * all; ++over) {
                SCOPED_TRACE(std::to_string(threads) + " threads, " + std::to_string(over) + " over");
                std::vector<int> got(static_cast<std::size_t>(domains), 0);
                for (int i = 0; i < over; ++i) {
                    const int target = context.parking_of(team, i, over);
                    if (spare == 0) {
                        ASSERT_EQ(target, -1);
                    } else if (per_core && over <= spare) {
                        ASSERT_EQ(target, domains + layout->first_cpu[static_cast<std::size_t>(first)] + i);
                    } else {
                        ASSERT_GE(target, first);
                        ASSERT_LT(target, domains);
                        ++got[static_cast<std::size_t>(target)];
                    }
                }
                if (over <= spare || spare == 0) continue;
                for (int d = first; d < domains; ++d)
                    EXPECT_LT(std::abs(got[static_cast<std::size_t>(d)] * spare -
                                       over * layout->capacity[static_cast<std::size_t>(d)]),
                              spare)
                        << "domain " << d << " is a worker or more off its share";
            }
        }
    }
}

TEST_F(V11321Placement, ATeamInEveryDomainLeavesNowhereToPark) {
    const int limit = static_cast<int>(hw::available_threads());
    on_a_new_thread([&] {
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        detail::t_placement->hold();
        const TeamChoice everywhere{detail::t_placement->domains(), TeamLayout::Spread};
        if (everywhere.threads < limit) {
            (void)placed_team(TeamLayout::Packed, limit);
            const std::vector<Processors> before = callers_team(limit);
            EXPECT_FALSE(detail::leftover_workers_can_park(everywhere));
            EXPECT_FALSE(detail::park_leftover_workers(everywhere));
            EXPECT_EQ(callers_team(limit), before);
        }
        const TeamChoice every_thread{limit, TeamLayout::Spread};
        EXPECT_TRUE(detail::leftover_workers_can_park(every_thread)) << "it leaves none over";
        EXPECT_TRUE(detail::park_leftover_workers(every_thread));
    });
}

TEST_F(V11321Placement, OnOneDomainLeftoverWorkersAreWaitedOut) {
    if (hw::available_threads() < 2) GTEST_SKIP() << "one thread leaves no worker over";
    on_a_new_thread([&] {
        const v11321::ScopedBlockTime held(50);
        const std::optional<double> spin = detail::worker_spin_seconds();
        if (!spin) GTEST_SKIP() << "this OpenMP runtime does not say how long a worker spins";
        const ScopedAffinity one(listed(topology_.domains[0]));
        ASSERT_TRUE(one.ok());
        const ScopedPlacement placement(ThreadPlacement::Auto);
        EXPECT_PLACEMENT(placement.status(), P::OneDomain);
        const TeamChoice next{1, TeamLayout::Packed};
        EXPECT_FALSE(detail::leftover_workers_can_park(next));
        EXPECT_FALSE(detail::park_leftover_workers(next));
        const auto t0 = Clock::now();
        const detail::LeftoverWorkers leftover;
        EXPECT_TRUE(leftover.clear_for(next));
        EXPECT_GE(seconds_since(t0), *spin);
    });
}

namespace {

// The time until a region is asked to look, which it has to be some day.
double seconds_until_asked() {
    const auto t0 = Clock::now();
    while (!asked_to_look()) {
        if (Clock::now() - t0 > kPatience) {
            ADD_FAILURE() << "no region was asked to look";
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return seconds_since(t0);
}

// The library reads a clock as coarse as the scheduler's tick.
double tick_seconds() {
#if defined(__linux__)
    timespec t{};
    if (::clock_getres(CLOCK_MONOTONIC_COARSE, &t) == 0)
        return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec) * 1e-9;
#endif
    return 0.0;
}

}  // namespace

TEST_F(V11321Placement, ATeamLooksOnceAWatch) {
    on_a_new_thread([] {
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        (void)seconds_until_asked();
        for (int i = 0; i < 5; ++i)
            EXPECT_GE(seconds_until_asked(), detail::WATCH_SECONDS - 2 * tick_seconds());
        // Held where it is, a team has nothing to look for.
        detail::t_placement->hold();
        const auto t0 = Clock::now();
        while (seconds_since(t0) < 5 * detail::WATCH_SECONDS) ASSERT_FALSE(asked_to_look());
    });
}

TEST_F(V11321Placement, NobodyLooksWhileParkedWorkersSpin) {
    if (hw::available_threads() < 2) GTEST_SKIP() << "one thread leaves no worker over";
    // Within the longest wait, and past it.
    for (const int block_ms : {150, 5000}) {
        SCOPED_TRACE(std::to_string(block_ms) + " ms");
        on_a_new_thread([&] {
            const v11321::ScopedBlockTime held(block_ms);
            const std::optional<double> spin = detail::worker_spin_seconds();
            if (!spin) GTEST_SKIP() << "this OpenMP runtime does not say how long a worker spins";
            const double wait = std::min(*spin, detail::SPIN_GRACE_MAX_SECONDS);
            const ScopedPlacement placement(ThreadPlacement::Auto);
            ASSERT_TRUE(placement.placed());
            (void)seconds_until_asked();
            const auto t0 = Clock::now();
            ASSERT_TRUE(detail::park_leftover_workers({1, TeamLayout::Packed}));
            (void)seconds_until_asked();
            const double waited = seconds_since(t0);
            EXPECT_GE(waited, wait - 2 * tick_seconds());
            if (*spin > detail::SPIN_GRACE_MAX_SECONDS) {
                EXPECT_LT(waited, *spin) << "a longer block time is not waited out";
            }
            // Once only: the next look is a watch away again.
            EXPECT_LT(seconds_until_asked(), wait);
        });
    }
}

TEST_F(V11321Placement, APausedWatchAsksNobody) {
    on_a_new_thread([] {
        using detail::ScopedWatchPause;
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        const PlacementContext& context = *detail::t_placement;
        const auto silent = [](const char* where) {
            SCOPED_TRACE(where);
            const auto t0 = Clock::now();
            while (seconds_since(t0) < 3 * detail::WATCH_SECONDS) ASSERT_FALSE(asked_to_look());
        };
        {
            const ScopedWatchPause outer;
            EXPECT_TRUE(context.watch_paused());
            silent("in the scope");
            EXPECT_EQ(detail::region_placement(TeamLayout::Packed).context, detail::t_placement)
                << "the region is placed all the same";
            {
                const ScopedWatchPause inner;
                silent("in a scope within it");
            }
            silent("after the inner scope");
        }
        EXPECT_TRUE(asked_to_look()) << "a look is long due";
        try {
            const ScopedWatchPause pause;
            silent("before the throw");
            throw std::runtime_error("composing fails");
        } catch (const std::runtime_error&) {
        }
        EXPECT_FALSE(context.watch_paused());
        EXPECT_TRUE(asked_to_look());
    });
    on_a_new_thread([] {
        const detail::ScopedWatchPause without_a_call;
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        EXPECT_TRUE(asked_to_look()) << "a pause belongs to the call it was made in";
    });
}
