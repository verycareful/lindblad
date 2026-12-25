// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - shots side by side, each on several kernel threads
// (shot_split.hpp), and the statevector and density-matrix runs that use them.
//
// A split needs two L3 domains the threads can be bound to, and its shapes are
// timed: the figures are kept for the process, so this suite is in
// lindblad_process_tests. Where a test needs one shape to win, its sweeps are
// made up. Which shape a real run takes is not expected, but for two shots
// named on a machine that has a domain of several threads for each.

#include <gtest/gtest.h>

#include "lindblad/detail/hw_reach.hpp"
#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/shot_split.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/observers.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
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
#include <sched.h>
#endif

using namespace lindblad;
using detail::SplitQuery;
using detail::SplitShape;
using v11321::Dm;
using v11321::Shots;
using v11321::Sv;
using S = TeamSettlingStatus;

namespace {

using Clock = std::chrono::steady_clock;

// The longest a test waits for a shape to be timed: a machine whose processors
// other work holds times none.
constexpr std::chrono::seconds kPatience(120);
constexpr std::uint64_t kSeed = 7;

// The processors this thread may run on, or none where they cannot be read.
std::set<std::size_t> allowed_processors() {
    std::set<std::size_t> out;
#if defined(__linux__)
    cpu_set_t mask;
    if (::sched_getaffinity(0, sizeof mask, &mask) == 0)
        for (std::size_t p = 0; p < CPU_SETSIZE; ++p)
            if (CPU_ISSET(p, &mask)) out.insert(p);
#endif
    return out;
}

// As the process started: a mask read in a test would already be the narrow one
// if a run before it had left this thread bound.
const std::set<std::size_t> kStartingMask = allowed_processors();

// Why the machine cannot show a split; empty when it can. Asked of the
// operating system and of OpenMP, not of the placement under test.
std::string no_split_here() {
#if defined(__linux__) && defined(_OPENMP) && _OPENMP >= 201511
    if (omp_get_proc_bind() != omp_proc_bind_false)
        return "the caller binds OpenMP's threads";
    if (omp_get_max_threads() < 4) return "fewer than four threads";
    int domains = 0;
    for (const auto& domain : hw::llc_domains())
        domains += std::count_if(domain.begin(), domain.end(),
                                 [&](std::size_t p) { return kStartingMask.contains(p); }) >= 2;
    return domains < 2 ? "fewer than two L3 domains of two processors" : "";
#else
    return "no thread placement on this platform";
#endif
}

std::string shape_of(const ExecutionReport& r) {
    return std::to_string(r.shot_threads) + "x" + std::to_string(r.threads_per_shot);
}
bool is_split(const ExecutionReport& r) { return r.shot_threads > 1 && r.threads_per_shot > 1; }

std::vector<std::pair<int, int>> pairs(const std::vector<SplitShape>& shapes) {
    std::vector<std::pair<int, int>> out;
    for (const SplitShape& s : shapes) out.emplace_back(s.workers, s.threads);
    return out;
}

}  // namespace

// =============================================================================
// The time of a run, and the workers' models
// =============================================================================

TEST(V11321ShotSplitRules, ARunTakesWholeRoundsOfItsWorkers) {
    // At half a second a call, whoever makes it.
    EXPECT_EQ(detail::split_run_seconds({1, 1}, 10, 0.5), 5.0);
    EXPECT_EQ(detail::split_run_seconds({5, 2}, 10, 0.5), 5.0);
    EXPECT_EQ(detail::split_run_seconds({4, 2}, 10, 0.5), 6.0) << "the last round is a whole one";
    EXPECT_EQ(detail::split_run_seconds({4, 2}, 1, 0.5), 2.0);
}

namespace {

// Stands for a team model: a count, and how many views were made of it.
struct CountingModel {
    int count = 0;
    int views = 0;
    int absorbed = 0;
    CountingModel worker_view() {
        ++views;
        return {};
    }
    void absorb(const CountingModel& view) {
        count += view.count;
        ++absorbed;
    }
};

}  // namespace

TEST(V11321ShotSplitRules, TheWorkersViewsAreAddedToTheRunsModel) {
    CountingModel run;
    run.count = 1000;
    detail::WorkerModels<CountingModel> models(&run, {3, 2});
    std::vector<CountingModel*> slots(3, &run);
    for (int t = 0; t < 3; ++t) models.install(t, slots[static_cast<std::size_t>(t)]);
    EXPECT_EQ(slots[0], &run) << "worker 0 is the run's own thread";
    EXPECT_NE(slots[1], &run);
    EXPECT_NE(slots[2], &run);
    EXPECT_NE(slots[1], slots[2]);
    EXPECT_EQ(run.views, 2);
    slots[0]->count += 1;
    slots[1]->count += 10;
    slots[2]->count += 100;
    EXPECT_EQ(run.count, 1001) << "a worker's uses are its own until they are folded";
    models.fold();
    EXPECT_EQ(run.count, 1111);
    EXPECT_EQ(run.absorbed, 2);
}

TEST(V11321ShotSplitRules, OnlyASplitHasViews) {
    // Shots one to a thread run every pass on that thread and note nothing.
    CountingModel run;
    for (const SplitShape shape : {SplitShape{1, 1}, SplitShape{3, 1}, SplitShape{1, 4}}) {
        detail::WorkerModels<CountingModel> models(&run, shape);
        for (int t = 0; t < shape.workers; ++t) {
            CountingModel* slot = nullptr;
            models.install(t, slot);
            EXPECT_EQ(slot, nullptr);
        }
        models.fold();
    }
    EXPECT_EQ(run.views, 0);
    EXPECT_EQ(run.absorbed, 0);
    // A run without a model has none to share.
    detail::WorkerModels<CountingModel> none(nullptr, {2, 2});
    CountingModel* slot = nullptr;
    none.install(1, slot);
    EXPECT_EQ(slot, nullptr);
    none.fold();
}

// =============================================================================
// Workers
// =============================================================================

class V11321ShotSplit : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string why = no_split_here();
        if (!why.empty()) GTEST_SKIP() << why;
    }
};

TEST_F(V11321ShotSplit, EveryWorkerRunsOnceWithATeamOfItsOwn) {
    {
        const detail::ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        const detail::PlacementContext* const outer = detail::t_placement;
        for (const SplitShape shape : {SplitShape{2, 2}, SplitShape{2, 1}}) {
            SCOPED_TRACE(std::to_string(shape.workers) + "x" + std::to_string(shape.threads));
            std::mutex mutex;
            std::vector<int> bodies, limits, sizes;
            std::vector<std::set<std::size_t>> processors(2);
            std::vector<std::thread::id> threads(2);
            int told = 0;
            bool body_before_told = false;
            const int ran = detail::run_split(
                shape,
                [&](int t) {
#ifdef _OPENMP
                    std::set<std::size_t> mine;
                    int size = 0;
                    const detail::RegionPlacement region =
                        detail::region_placement(detail::TeamLayout::Packed);
#pragma omp parallel
                    {
                        detail::enter_region(region);
                        const std::set<std::size_t> bound = allowed_processors();
#pragma omp critical(v11321_split_masks)
                        {
                            ++size;
                            mine.insert(bound.begin(), bound.end());
                        }
                    }
                    const std::lock_guard<std::mutex> lock(mutex);
                    body_before_told = body_before_told || told == 0;
                    bodies.push_back(t);
                    limits.push_back(omp_get_max_threads());
                    sizes.push_back(size);
                    processors[static_cast<std::size_t>(t)] = mine;
                    threads[static_cast<std::size_t>(t)] = std::this_thread::get_id();
#endif
                },
                [&](int count) {
                    const std::lock_guard<std::mutex> lock(mutex);
                    told += count;
                });
            EXPECT_EQ(ran, shape.workers);
            EXPECT_EQ(told, shape.workers) << "told once, how many there are";
            EXPECT_FALSE(body_before_told);
            std::sort(bodies.begin(), bodies.end());
            EXPECT_EQ(bodies, (std::vector<int>{0, 1}));
            EXPECT_EQ(limits, std::vector<int>(2, shape.threads));
            EXPECT_EQ(sizes, std::vector<int>(2, shape.threads));
            EXPECT_EQ(threads[0], std::this_thread::get_id()) << "worker 0 is the caller";
            EXPECT_NE(threads[1], threads[0]);
            EXPECT_EQ(detail::t_placement, outer);
            EXPECT_EQ(omp_get_max_threads(), static_cast<int>(hw::available_threads()));
            if (placement.placed() && !outer->gave_way()) {
                std::vector<std::size_t> shared;
                std::set_intersection(processors[0].begin(), processors[0].end(),
                                      processors[1].begin(), processors[1].end(),
                                      std::back_inserter(shared));
                EXPECT_TRUE(shared.empty()) << "the workers share a processor";
            }
        }
    }
    EXPECT_EQ(allowed_processors(), kStartingMask);
}

TEST_F(V11321ShotSplit, RoundsAreTimedOnEveryWorkerAtOnce) {
    const detail::ScopedPlacement placement(ThreadPlacement::Auto);
    ASSERT_TRUE(placement.placed());
    constexpr std::chrono::milliseconds kSweep(4);
    std::atomic<int> made{0};
    const std::vector<double> rounds = detail::time_split({2, 2}, 5, [&] {
        ++made;
        return [&] { std::this_thread::sleep_for(kSweep); };
    });
    EXPECT_EQ(made.load(), 2) << "a sweep of its own for each worker";
    ASSERT_EQ(rounds.size(), 5u);
    EXPECT_TRUE(std::is_sorted(rounds.begin(), rounds.end()));
    // Two workers finish two sweeps in the time of one, which is never shorter
    // than the sleep.
    EXPECT_GE(rounds.front(), std::chrono::duration<double>(kSweep).count() / 2.0);
}

TEST_F(V11321ShotSplit, AThrowingWorkerLeavesNoFigureAndNobodyWaiting) {
    const detail::ScopedPlacement placement(ThreadPlacement::Auto);
    ASSERT_TRUE(placement.placed());
    for (const int fails_at : {0, 1, 3}) {
        SCOPED_TRACE("call " + std::to_string(fails_at));
        std::atomic<int> made{0};
        const auto rounds = detail::time_split({2, 2}, 4, [&]() -> std::function<void()> {
            if (made++ == 1) return [] { std::this_thread::sleep_for(std::chrono::milliseconds(1)); };
            if (fails_at == 0) throw std::runtime_error("no state for this worker");
            return [n = 0, fails_at]() mutable {
                if (++n == fails_at) throw std::runtime_error("the sweep fails");
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
            };
        });
        EXPECT_TRUE(rounds.empty());
    }
}

// =============================================================================
// Which shapes are weighed, on made-up sweeps
// =============================================================================

namespace {

// Bytes of the smallest state, a power of two, too large for shots to go one to
// a thread.
std::uint64_t large_state() {
    std::uint64_t bytes = 16;
    while (detail::states_fit_cache(bytes, 0)) bytes *= 2;
    return bytes;
}

// A query whose every sweep sleeps a millisecond, so that k workers finish one
// in 1/k of it. Figures are kept by width: each test asks at one of its own,
// far past any register's.
SplitQuery made_up_query(int width, std::atomic<int>* sweeps = nullptr) {
    SplitQuery q;
    q.sweep_qubits = width;
    q.state_bytes = large_state();
    q.room_bytes = std::numeric_limits<std::uint64_t>::max();
    q.chunks = 1000;
    q.at_once = true;
    q.one_team_seconds = 1.0;
    q.make_sweep = [sweeps] {
        return [sweeps] {
            if (sweeps != nullptr) ++*sweeps;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
    };
    return q;
}

// One run's question, under a placement of its own: a call whose threads gave way
// to other work times nothing until it ends.
std::vector<SplitShape> ask(const SplitQuery& q) {
    const detail::ScopedPlacement placement(ThreadPlacement::Auto);
    EXPECT_TRUE(placement.placed());
    return detail::split_contenders(q);
}
SplitShape ask_for_shape(const SplitQuery& q) {
    const detail::ScopedPlacement placement(ThreadPlacement::Auto);
    return detail::split_shape(q);
}

// A thread that gave way is bound again only when it opens a region, once its
// wait is over. A run's gates open them; a question opens none. A team of one
// leaves no workers spinning on the processors the shapes are timed on.
void open_a_region() {
    const detail::ScopedPlacement placement(ThreadPlacement::Auto);
    const detail::RegionPlacement region = detail::region_placement(detail::TeamLayout::Packed);
#pragma omp parallel num_threads(1)
    detail::enter_region(region);
}

// Asks until the shapes could be timed, which other work can put off.
std::vector<SplitShape> contenders_of(const SplitQuery& q) {
    const auto t0 = Clock::now();
    std::vector<SplitShape> out;
    while ((out = ask(q)).empty() && Clock::now() - t0 < kPatience) open_a_region();
    return out;
}

}  // namespace

TEST_F(V11321ShotSplit, WithoutPlacementOrShotsToShareThereIsNoSplit) {
    std::atomic<int> sweeps{0};
    const SplitQuery q = made_up_query(1000, &sweeps);
    EXPECT_TRUE(detail::split_contenders(q).empty()) << "no placement in force";
    SplitQuery one = q;
    one.chunks = 1;
    EXPECT_TRUE(ask(one).empty());
    SplitQuery unknown = q;
    unknown.one_team_seconds = 0.0;
    EXPECT_TRUE(ask(unknown).empty()) << "nothing to compare with";
    SplitQuery small = q;
    small.state_bytes = 16;
    EXPECT_TRUE(ask(small).empty()) << "shots go one to a thread";
    SplitQuery cramped = q;
    cramped.scratch_bytes = 1024;
    cramped.room_bytes = 1024;
    cramped.named = 2;
    EXPECT_TRUE(ask(cramped).empty()) << "no room for the sweeps' states";
    EXPECT_FALSE(ask_for_shape(cramped).split());
    EXPECT_EQ(sweeps.load(), 0) << "timed though nothing was to be split";
}

TEST_F(V11321ShotSplit, TheFastestShapeComesFirst) {
    const int limit = static_cast<int>(hw::available_threads());
    SplitQuery q = made_up_query(1001);
    // One team takes a second a sweep: every split beats it by hundreds.
    const std::vector<SplitShape> slow_team = contenders_of(q);
    ASSERT_FALSE(slow_team.empty()) << "the shapes could not be timed";
    EXPECT_LE(slow_team.size(), 4u);
    for (const SplitShape& s : slow_team) {
        EXPECT_TRUE(s.split()) << s.workers << "x" << s.threads;
        EXPECT_LE(s.workers * s.threads, limit);
    }
    EXPECT_EQ(pairs({ask_for_shape(q)}), pairs({slow_team.front()}));
    // Every shape timed, for a circuit weighed again: the same ones first, the
    // single team among them.
    q.every = true;
    const auto every = pairs(contenders_of(q));
    ASSERT_GT(every.size(), slow_team.size());
    EXPECT_TRUE(std::equal(slow_team.begin(), slow_team.end(), every.begin(),
                           [](const SplitShape& s, const std::pair<int, int>& p) {
                               return s.workers == p.first && s.threads == p.second;
                           }));
    EXPECT_EQ(every.back(), (std::pair<int, int>{1, 1}));
    EXPECT_EQ(std::set(every.begin(), every.end()).size(), every.size());
    // One team takes a nanosecond: no shape is within twice of it.
    q.every = false;
    q.one_team_seconds = 1e-9;
    EXPECT_EQ(pairs(contenders_of(q)), (std::vector<std::pair<int, int>>{{1, 1}}));
    EXPECT_FALSE(ask_for_shape(q).split());
}

TEST_F(V11321ShotSplit, ANamedTeamHasItsNumberOfShots) {
    const int limit = static_cast<int>(hw::available_threads());
    SplitQuery q = made_up_query(1002);
    q.named = 2;
    q.every = true;
    // However fast the single team is: the caller asked for two.
    for (const double one_team : {1.0, 1e-9}) {
        q.one_team_seconds = one_team;
        const std::vector<SplitShape> shapes = contenders_of(q);
        ASSERT_FALSE(shapes.empty());
        bool lone = false;
        for (const SplitShape& s : shapes) {
            EXPECT_EQ(s.workers, 2);
            EXPECT_LE(s.workers * s.threads, limit);
            lone = lone || s.threads == 1;
        }
        EXPECT_TRUE(lone) << "one kernel thread each is a shape too";
    }
    q.chunks = 1;
    EXPECT_TRUE(ask(q).empty());
}

TEST_F(V11321ShotSplit, TheShapesAreTimedOnceTheRunsHavePaidForIt) {
    std::atomic<int> sweeps{0};
    SplitQuery q = made_up_query(1003, &sweeps);
    q.at_once = false;
    q.run_sweeps = 1.0;
    // Each run is a second long, and each shape's three rounds and warm-up take
    // four sweeps of a second by the estimate: four runs cannot have paid.
    for (int run = 0; run < 4; ++run) {
        EXPECT_TRUE(ask(q).empty()) << run;
        EXPECT_EQ(sweeps.load(), 0) << run;
    }
    const auto t0 = Clock::now();
    std::vector<SplitShape> shapes;
    while ((shapes = ask(q)).empty() && Clock::now() - t0 < kPatience) open_a_region();
    ASSERT_FALSE(shapes.empty());
    // Kept for the process: asked again, nothing is timed.
    const int timed = sweeps.load();
    EXPECT_GT(timed, 0);
    EXPECT_EQ(pairs(ask(q)), pairs(shapes));
    EXPECT_EQ(sweeps.load(), timed);
}

TEST_F(V11321ShotSplit, AShapeThatCouldNotBeTimedIsAskedAgain) {
    SplitQuery q = made_up_query(1004);
    const auto works = q.make_sweep;
    q.make_sweep = []() -> std::function<void()> { throw std::runtime_error("no state"); };
    EXPECT_TRUE(ask(q).empty());
    q.make_sweep = works;
    EXPECT_FALSE(contenders_of(q).empty());
}

// =============================================================================
// The simulators
// =============================================================================

namespace {

// The narrowest register whose shots do not go one to a thread.
template <class Sim>
int split_width() {
    const int qubits_per_bit = std::is_same_v<Sim, Dm> ? 2 : 1;
    int n = 1;
    while (detail::states_fit_cache(std::uint64_t{16} << (qubits_per_bit * n), 0)) ++n;
    return n;
}

template <class Sim>
std::uint64_t state_mb(int n) {
    return (std::uint64_t{16} << ((std::is_same_v<Sim, Dm> ? 2 : 1) * n)) >> 20;
}

// A density-matrix shot costs a pass over 4^n elements for every gate.
template <class Sim>
constexpr int kShots = std::is_same_v<Sim, Dm> ? 6 : 25;

template <class Sim>
Sim simulator(TeamSettling mode) {
    Sim sim;  // the statevector's without fusion: its bits are those of any team
    sim.options.team_settling = mode;
    if constexpr (std::is_same_v<Sim, Dm>)
        sim.noise.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.02), "ry");
    return sim;
}

// Measured, conditioned and reset halfway, on a stretch every shot shares.
QuantumCircuit walked_shot_by_shot(int n) {
    QuantumCircuit qc(n, n);
    for (int q = 0; q < n; ++q) qc.ry(0.3 + 0.1 * q, q);
    qc.measure(0, 0);
    qc.add_if(0, 1, Instruction::GateType::X, {1});
    qc.reset(2);
    for (int q = 0; q + 1 < n; q += 2) qc.cx(q, q + 1);
    for (int q = 0; q < n; ++q) qc.ry(0.7 + 0.05 * q, q);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// One shot in ten puts NaN into its state.
QuantumCircuit poisoned_now_and_then(int n) {
    QuantumCircuit qc(n, 2);
    qc.ry(2.0 * std::asin(std::sqrt(0.1)), 0);
    qc.measure(0, 0);
    v11321::poison(qc, 1);
    qc.instructions.back().set_condition(0, 1);
    for (int q = 0; q < n; ++q) qc.ry(0.2, q);
    qc.measure(1, 1);
    return qc;
}

Shots team_of(int k) {
    Shots s;
    s.team = k;
    return s;
}

}  // namespace

template <class Sim>
class V11321SplitRuns : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string why = no_split_here();
        if (!why.empty()) GTEST_SKIP() << why;
        n_ = split_width<Sim>();
    }
    int n_ = 0;
};
class SplitNames {
public:
    template <class Sim>
    static std::string GetName(int) {
        return std::is_same_v<Sim, Sv> ? "Statevector" : "DensityMatrix";
    }
};
using Splitting = ::testing::Types<Sv, Dm>;
TYPED_TEST_SUITE(V11321SplitRuns, Splitting, SplitNames);

TYPED_TEST(V11321SplitRuns, EveryShapeGivesOneShotThreadsRun) {
    constexpr int kRun = kShots<TypeParam>;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    // Timed at the first call.
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    const auto want = sim.run(qc, kRun, kSeed, team_of(1));
    EXPECT_EQ(want.execution.shot_threads, 1);
    const int all = v11321::available();
    for (const PrefixReuse prefix : {PrefixReuse::Hardware, PrefixReuse::Off}) {
        for (const int k : {0, 2, 3, 4}) {
            for (const int cap : {0, all / 2, 4}) {
                Shots s = team_of(k);
                s.prefix = prefix;
                s.max_threads = cap;
                const auto got = sim.run(qc, kRun, kSeed, s);
                SCOPED_TRACE("team " + std::to_string(k) + ", cap " + std::to_string(cap) +
                             ", prefix " + to_string(prefix) + ", ran " + shape_of(got.execution));
                v11321::expect_same_run(got, want);
                const ExecutionReport& r = got.execution;
                const int limit = cap > 0 ? cap : all;
                EXPECT_GE(r.shot_threads, 1);
                EXPECT_GE(r.threads_per_shot, 1);
                EXPECT_LE(r.shot_threads * r.threads_per_shot, limit);
                if (k > 0) {
                    EXPECT_EQ(r.shot_threads, k);
                }
                if (::testing::Test::HasFailure()) return;
            }
        }
    }
}

TYPED_TEST(V11321SplitRuns, TwoNamedShotsShareTheThreadsOnceItHasPaid) {
    // Under Auto, where the runs pay for the timing first: until then each shot
    // has one thread, and the results are the same before and after.
    constexpr int kRun = kShots<TypeParam> + 1;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    const TypeParam sim = simulator<TypeParam>(TeamSettling::Auto);
    const auto want = sim.run(qc, kRun, kSeed, team_of(1));
    const auto t0 = Clock::now();
    bool split = false;
    while (!split && Clock::now() - t0 < kPatience) {
        const auto got = sim.run(qc, kRun, kSeed, team_of(2));
        v11321::expect_same_run(got, want);
        EXPECT_EQ(got.execution.shot_threads, 2);
        if (::testing::Test::HasFailure()) return;
        split = is_split(got.execution);
        if (!split) continue;
        std::uint64_t noted = 0;
        for (const KernelTeamUse& use : got.execution.kernel_teams) {
            noted += use.decisions;
            EXPECT_LE(use.min_team, got.execution.threads_per_shot) << use.pass_class;
        }
        EXPECT_GT(noted, 0u) << "the split's passes are not in the report";
        EXPECT_EQ(got.execution.placement_failures, 0u);
    }
    EXPECT_TRUE(split) << "two shots never had several threads each";
}

TYPED_TEST(V11321SplitRuns, WhatRulesASplitOut) {
    constexpr int kRun = kShots<TypeParam>;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    const auto want = sim.run(qc, kRun, kSeed, team_of(1));
    const auto expect_whole = [&](const TypeParam& other, const Shots& s) {
        const auto got = other.run(qc, kRun, kSeed, s);
        EXPECT_FALSE(is_split(got.execution)) << shape_of(got.execution);
        v11321::expect_same_run(got, want);
    };
    // Two named shots split where nothing stands in the way, which the timing
    // may have to be asked for more than once.
    const auto t0 = Clock::now();
    bool split = false;
    while (!split && Clock::now() - t0 < kPatience)
        split = is_split(sim.run(qc, kRun, kSeed, team_of(2)).execution);
    ASSERT_TRUE(split) << "nothing below shows anything";

    for (const int k : {0, 2}) {
        SCOPED_TRACE("team " + std::to_string(k));
        {
            SCOPED_TRACE("no placement");
            TypeParam other = sim;
            other.options.thread_placement = ThreadPlacement::None;
            expect_whole(other, team_of(k));
        }
        {
            SCOPED_TRACE("a grain");
            TypeParam other = sim;
            other.options.min_amplitudes_per_thread = 4096;
            expect_whole(other, team_of(k));
        }
        {
            SCOPED_TRACE("set costs");
            TypeParam other = sim;
            other.options.threading_costs = v11321::costs_with(1e-6, 1e-9);
            expect_whole(other, team_of(k));
        }
        const auto one = sim.run(qc, 1, kSeed, team_of(k)).execution;
        EXPECT_FALSE(is_split(one)) << "one shot";
#ifdef _OPENMP
        const int levels = omp_get_max_active_levels();
        omp_set_max_active_levels(2);
        ExecutionReport inside;
#pragma omp parallel num_threads(2)
#pragma omp single
        inside = sim.run(qc, 2, kSeed, team_of(k)).execution;
        omp_set_max_active_levels(levels);
        EXPECT_EQ(inside.shot_threads, 1) << "inside a parallel region";
#endif
    }
}

TYPED_TEST(V11321SplitRuns, EveryMemoryPolicyKeepsTheResults) {
    constexpr int kRun = kShots<TypeParam>;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    const auto want = sim.run(qc, kRun, kSeed, team_of(1));
    const std::uint64_t mb = state_mb<TypeParam>(this->n_);
    ASSERT_GT(mb, 0u);
    for (const ShotMemory memory :
         {ShotMemory::Shrink, ShotMemory::SerialIfShort, ShotMemory::FixedShare}) {
        for (const std::uint64_t states : {2u, 4u, 6u}) {
            for (const int k : {0, 4}) {
                // A named team is held to its number by FixedShare, and refused.
                if (k > 0 && memory == ShotMemory::FixedShare) continue;
                Shots s = team_of(k);
                s.memory = memory;
                s.cap_mb = states * mb + 2;
                const auto got = sim.run(qc, kRun, kSeed, s);
                SCOPED_TRACE(std::string(to_string(memory)) + ", team " + std::to_string(k) +
                             ", room for " + std::to_string(states) + " states, ran " +
                             shape_of(got.execution));
                v11321::expect_same_run(got, want);
                EXPECT_LE(static_cast<std::uint64_t>(got.execution.shot_threads), states);
            }
        }
    }
    Shots exact = team_of(2);
    exact.memory = ShotMemory::Exact;
    const auto got = sim.run(qc, kRun, kSeed, exact);
    v11321::expect_same_run(got, want);
    EXPECT_EQ(got.execution.shot_threads, 2);
}

TYPED_TEST(V11321SplitRuns, ASettledShapeIsKept) {
    // The sweep may leave one shape for one team and several for another.
    constexpr int kRun = kShots<TypeParam> + 2;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    const auto want = sim.run(qc, kRun, kSeed, team_of(1));
    if constexpr (std::is_same_v<TypeParam, Sv>) sim.options.fusion_enable = true;
    bool any = false;
    for (const int k : {0, 2, 4}) {
        const auto first = sim.run(qc, kRun, kSeed, team_of(k));
        SCOPED_TRACE("team " + std::to_string(k) + ", ran " + shape_of(first.execution));
        EXPECT_EQ(v11321::sorted(first.counts), v11321::sorted(want.counts));
        if (first.execution.team_settling == S::ParallelShots) continue;
        any = true;
        EXPECT_EQ(first.execution.team_settling, S::SettledNow);
        EXPECT_GT(first.execution.settling_candidates, 1);
        for (int i = 0; i < 3; ++i) {
            const auto later = sim.run(qc, kRun, kSeed, team_of(k));
            EXPECT_EQ(later.execution.team_settling, S::Settled);
            EXPECT_EQ(shape_of(later.execution), shape_of(first.execution));
            v11321::expect_same_run(later, first);
        }
    }
    if (!any) GTEST_SKIP() << "the sweep left one shape for every team";
}

TYPED_TEST(V11321SplitRuns, ARefusedTeamLeavesNothingSettled) {
    // ShotMemory::Exact with no team named is refused from the options alone. The
    // memory policy is no part of what tells two circuits apart, so a shape
    // settled on the way to the refusal would be the next run's.
    constexpr int kRun = kShots<TypeParam> + 7;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    Shots exact = team_of(0);
    exact.memory = ShotMemory::Exact;
    const std::string message = v11321::refused_before_the_first_gate(sim, qc, kRun, exact);
    EXPECT_TRUE(v11311::contains(message, "ShotMemory::Exact")) << message;
    const S status = sim.run(qc, kRun, kSeed, team_of(0)).execution.team_settling;
    if (status == S::ParallelShots) GTEST_SKIP() << "the sweep left one shape";
    EXPECT_EQ(status, S::SettledNow) << "the refused run settled the circuit";
}

TYPED_TEST(V11321SplitRuns, AdaptiveWeighsAShapeAgainAndKeepsTheResults) {
    constexpr int kRun = kShots<TypeParam> + 5;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    const auto want = simulator<TypeParam>(TeamSettling::Off).run(qc, kRun, kSeed, team_of(1));
    const TypeParam sim = simulator<TypeParam>(TeamSettling::Adaptive);
    std::vector<S> seen;
    int first = 0, again = 0;
    const auto t0 = Clock::now();
    while (again == 0 && Clock::now() - t0 < kPatience) {
        const auto got = sim.run(qc, kRun, kSeed, team_of(0));
        v11321::expect_same_run(got, want);
        if (::testing::Test::HasFailure()) return;
        const S status = got.execution.team_settling;
        // Until the shapes have been timed there are none to weigh.
        if (seen.empty() || seen.back() != status) seen.push_back(status);
        if (status == S::SettledNow) first = got.execution.settling_candidates;
        if (status == S::Kept || status == S::Switched) again = got.execution.settling_candidates;
    }
    if (std::find(seen.begin(), seen.end(), S::SettledNow) == seen.end())
        GTEST_SKIP() << "the sweep left one shape";
    ASSERT_GT(again, 0) << "not weighed again in time";
    EXPECT_GT(first, 1);
    EXPECT_GE(again, first) << "weighed again on every shape of the sweep";
    v11321::expect_same_run(sim.run(qc, kRun, kSeed, team_of(0)), want);
}

TYPED_TEST(V11321SplitRuns, WithoutRoomForTheTrialTheShapeIsNotSettled) {
    constexpr int kRun = kShots<TypeParam> + 3;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    const auto roomy = sim.run(qc, kRun, kSeed, team_of(2));
    if (roomy.execution.team_settling == S::ParallelShots)
        GTEST_SKIP() << "the sweep left one shape";
    ASSERT_EQ(roomy.execution.team_settling, S::SettledNow);
    // The run holds two states and its second worker's is the third; the trial
    // would hold one more. The shot count makes it a circuit not settled yet.
    Shots s = team_of(2);
    s.cap_mb = 3 * state_mb<TypeParam>(this->n_) + 2;
    const auto want = sim.run(qc, kRun + 1, kSeed, team_of(1));
    const auto got = sim.run(qc, kRun + 1, kSeed, s);
    EXPECT_EQ(got.execution.team_settling, S::ParallelShots);
    EXPECT_EQ(got.execution.shot_threads, 2);
    v11321::expect_same_run(got, want);
    s.cap_mb = 0;
    EXPECT_EQ(sim.run(qc, kRun + 1, kSeed, s).execution.team_settling, S::SettledNow);
}

TYPED_TEST(V11321SplitRuns, AFailingShotLeavesTheSerialRecordAndTheCallersMask) {
    // Under FirstCall the trial meets the failing shot as well, and leaves it to
    // the run to report.
    const QuantumCircuit qc = poisoned_now_and_then(this->n_);
    constexpr int kRun = 40;
    for (const TeamSettling mode : {TeamSettling::Auto, TeamSettling::FirstCall}) {
        const TypeParam sim = simulator<TypeParam>(mode);
        const auto failing = [&](int k) {
            return v11321::record_of<RuntimeFailure>(
                [&] { (void)sim.run(qc, kRun, kSeed, team_of(k), v11321::unsaved()); });
        };
        const auto want = failing(1);
        ASSERT_TRUE(want.has_value());
        ASSERT_TRUE(want->where.has_value());
        ASSERT_GT(want->where->shot, 0) << "the first shot failing tells the shapes nothing";
        for (const int k : {0, 2, 4}) {
            SCOPED_TRACE(std::string(to_string(mode)) + ", team " + std::to_string(k));
            const auto got = failing(k);
            ASSERT_TRUE(got.has_value());
            v11321::expect_same_record(*got, *want);
            EXPECT_EQ(allowed_processors(), kStartingMask);
        }
    }
}

TYPED_TEST(V11321SplitRuns, AnObserverSeesOneShotThreadsRun) {
    constexpr int kRun = kShots<TypeParam>;
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    // Qubit 1, which reads otherwise from the last one.
    std::string pauli(static_cast<std::size_t>(this->n_), 'I');
    pauli[pauli.size() - 2] = 'Z';
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    std::vector<double> want;
    for (const int k : {1, 0, 2, 4}) {
        const auto observer = std::make_shared<ExpectationObserver>(
            SparsePauliOp({{pauli, Complex128(1, 0)}}));
        RunPlan plan;
        plan.observations.observe(Anchor::after_each_measurement(), observer);
        const auto got = sim.run(qc, kRun, kSeed, team_of(k), plan);
        SCOPED_TRACE("team " + std::to_string(k) + ", ran " + shape_of(got.execution));
        if (k == 1) {
            want = observer->values();
            EXPECT_EQ(want.size(), static_cast<std::size_t>(kRun * (this->n_ + 1)));
        }
        EXPECT_EQ(observer->values(), want);
    }
}

TYPED_TEST(V11321SplitRuns, TheCallersMaskComesBack) {
    const QuantumCircuit qc = walked_shot_by_shot(this->n_);
    const TypeParam sim = simulator<TypeParam>(TeamSettling::FirstCall);
    for (const int k : {0, 2, 4}) {
        (void)sim.run(qc, kShots<TypeParam>, kSeed, team_of(k));
        EXPECT_EQ(allowed_processors(), kStartingMask) << "team " << k;
    }
    // OpenMP's workers stay where the runs bound them, until a region that is
    // not placed gives them the whole mask back.
    const detail::ScopedPlacement none(ThreadPlacement::None);
    const detail::RegionPlacement region = detail::region_placement(detail::TeamLayout::Unplaced);
    std::atomic<int> held{0};
#pragma omp parallel
    {
        detail::enter_region(region);
        if (allowed_processors() != kStartingMask) ++held;
    }
    EXPECT_EQ(held.load(), 0) << "threads of an unplaced region are still bound";
}
