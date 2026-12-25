// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the threads a statevector pass is given.
//
// A table made from costs is arithmetic, so it is held to the least of region
// plus pass worked out here. A measured table is held to what does not depend
// on the machine: when it measures, what it keeps, and that every class of one
// size has one team. The timing rules are run on passes that record how they
// were called.

#include <gtest/gtest.h>

#include "lindblad/detail/cell_runoff.hpp"
#include "lindblad/detail/sv_dense.hpp"
#include "lindblad/detail/sv_runs.hpp"
#include "lindblad/detail/sv_timing.hpp"
#include "lindblad/detail/team_model.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lindblad;
using detail::CellRunoff;
using detail::SvClass;
using detail::SvSweep;
using detail::SvWork;
using detail::TeamChoice;
using detail::TeamLayout;
using detail::TeamModel;
using detail::TeamOffer;
using detail::TeamTable;

namespace {

constexpr const char* kContext = "V11321TeamModel";
constexpr std::uint64_t kRoom = std::uint64_t{1} << 40;  // more than any scratch state here
constexpr std::size_t kBytesPerAmplitude = 2 * sizeof(double);

// A thread limit no other suite runs under, so the process's measured table for
// it starts empty.
constexpr int kOwnLimit = 7;

int available() { return static_cast<int>(hw::available_threads()); }
bool caches_known() { return hw::llc_bytes() != 0 && hw::llc_instances() != 0; }

const std::vector<SvClass>& classes() {
    static const std::vector<SvClass> all = [] {
        std::vector<SvClass> v;
        for (int c = 0; c < detail::kSvClasses; ++c) v.push_back(static_cast<SvClass>(c));
        return v;
    }();
    return all;
}

SvWork work(SvClass cls, std::size_t amplitudes, int weight = 0) {
    return {amplitudes, amplitudes, cls, weight};
}

// Costs whose region grows by `region` a thread and whose pass t threads finish
// in 1/t of `pass` an amplitude: the best team lies between one thread and all.
ThreadingCosts growing_region(double region, double pass) {
    ThreadingCosts c = v11321::costs_with(region, pass);
    for (std::size_t i = 0; i < c.region_seconds.size(); ++i)
        c.region_seconds[i] = region * c.team_sizes[i];
    return c;
}

int best_team(double region, double pass, double amplitudes) {
    int best = 1;
    double least = pass * amplitudes;
    for (int t = 2; t <= available(); ++t) {
        const double cost = region * t + pass * amplitudes / t;
        if (cost < least) {
            least = cost;
            best = t;
        }
    }
    return best;
}

// The model `pinned` gives, in force for the length of a scope.
struct Pinned {
    detail::ScopedTeamModel scope;
    explicit Pinned(const ThreadingCosts& costs) : scope(true, costs, kRoom) {}
    ExecutionReport report() const {
        ExecutionReport r;
        scope.fill_report(r);
        return r;
    }
};

// Runs `body` on one thread of an active parallel region; false where the
// runtime gives no second thread.
bool inside_a_region(const std::function<void()>& body) {
    bool active = false;
#ifdef _OPENMP
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        {
            active = omp_in_parallel() != 0;
            if (active) body();
        }
    }
#else
    (void)body;
#endif
    return active;
}

// Access to a sweep's private parts: the arguments of an explicit instantiation
// are not access checked, and Expose defines the friend each tag declares.
struct SweepState {
    using type = Statevector SvSweep::*;
    friend type member_of(SweepState);
};
struct SweepMatrix {
    using type = std::vector<Complex128> SvSweep::*;
    friend type member_of(SweepMatrix);
};
template <class Tag, typename Tag::type Member>
struct Expose {
    friend typename Tag::type member_of(Tag) { return Member; }
};
template struct Expose<SweepState, &SvSweep::scratch_>;
template struct Expose<SweepMatrix, &SvSweep::matrix_>;

// A pass that notes the value of `calls` at each call. It stops a loop that
// would never end.
struct Recorder {
    unsigned calls = 0;
    unsigned length = 1;                 // walk()
    std::chrono::microseconds takes{0};  // at least
    std::vector<unsigned> seen;

    void operator()() {
        if (seen.size() > 50'000'000) throw std::runtime_error("the pass is called without end");
        seen.push_back(calls++);
        if (takes.count() > 0) std::this_thread::sleep_for(takes);
    }
    unsigned walk() const { return length; }

    // The lengths of the stretches after the first `skip` calls, each of which
    // has to count up from 0.
    std::vector<std::size_t> stretches(std::size_t skip) const {
        std::vector<std::size_t> out;
        for (std::size_t i = skip; i < seen.size(); ++i) {
            if (seen[i] == 0) out.push_back(0);
            if (out.empty() || seen[i] != out.back()) {
                ADD_FAILURE() << "call " << i << " has number " << seen[i];
                return out;
            }
            ++out.back();
        }
        return out;
    }
};

}  // namespace

// =============================================================================
// A table made from costs
// =============================================================================

TEST(V11321TeamModel, TheTeamIsTheLeastOfRegionPlusPass) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    constexpr double kRegion = 1e-6, kPass = 1e-9;
    const auto table = TeamTable::from_costs(growing_region(kRegion, kPass));
    std::set<int> met;
    for (int q = 1; q <= 26; ++q) {
        const std::size_t amplitudes = std::size_t{1} << q;
        for (const SvClass cls : classes()) {
            const TeamChoice got = table->team(work(cls, amplitudes), 0);
            EXPECT_EQ(got.threads, best_team(kRegion, kPass, static_cast<double>(amplitudes)))
                << detail::sv_class_name(cls) << " on 2^" << q;
            EXPECT_EQ(got.layout, TeamLayout::Unplaced) << "costs hold no figure for a layout";
            met.insert(got.threads);
        }
        // A lighter or heavier gate pass counts for its work; weights past the
        // range are rated at its ends.
        for (int w = detail::kMinWeightLog2 - 1; w <= detail::kMaxWeightLog2 + 1; ++w) {
            const int rated = std::clamp(w, detail::kMinWeightLog2, detail::kMaxWeightLog2);
            EXPECT_EQ(table->team(work(SvClass::Gate, amplitudes, w), 0).threads,
                      best_team(kRegion, kPass, std::ldexp(static_cast<double>(amplitudes), rated)))
                << "weight 2^" << w << " on 2^" << q;
        }
    }
    if (available() > 2) {
        EXPECT_GT(met.size(), 2u) << "only the two ends were chosen";
    }
}

TEST(V11321TeamModel, DearRegionsGiveOneThreadAndFreeOnesTheLimit) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    const auto dear = TeamTable::from_costs(v11321::costs_with(1e3, 1e-9));
    const auto nearly_free = TeamTable::from_costs(v11321::costs_with(1e-15, 1e-6));
    for (const SvClass cls : classes())
        for (const int q : {1, 10, 20, 30}) {
            const SvWork w = work(cls, std::size_t{1} << q);
            EXPECT_EQ(dear->team(w, 0).threads, 1);
            EXPECT_EQ(nearly_free->team(w, 0).threads, available());
        }
#ifdef _OPENMP
    // Costs for more threads than the call may start.
    const ThreadingCosts wide = v11321::costs_with(1e-15, 1e-6);
    for (const int limit : v11321::teams()) {
        const detail::ScopedThreadCap held(limit, kContext);
        EXPECT_EQ(TeamTable::from_costs(wide)->team(work(SvClass::Gate, 1 << 12), 0).threads,
                  limit);
    }
#endif
}

TEST(V11321TeamModel, EachClassReadsItsOwnFigures) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    if (available() < 2) GTEST_SKIP() << "one thread: every team is one";
    constexpr std::size_t kSmall = 1 << 10;
    const std::vector<double> flat(static_cast<std::size_t>(available()), 1.0);
    // Every pass shares its work but the one class whose pass gains nothing.
    const auto team_with = [&](const std::function<void(ThreadingCosts::Passes&)>& change,
                               SvClass cls) {
        ThreadingCosts c = v11321::costs_with(1e-9, 1e-6);
        change(c.shared);
        return TeamTable::from_costs(c)->team(work(cls, kSmall), 0).threads;
    };
    for (const SvClass cls : classes()) {
        SCOPED_TRACE(detail::sv_class_name(cls));
        EXPECT_EQ(team_with([&](auto& p) { p.diagonal = flat; }, cls),
                  cls == SvClass::Diagonal ? 1 : available());
        // A dense block is never faster than a gate over the same amplitudes.
        EXPECT_EQ(team_with([&](auto& p) { p.streaming = flat; }, cls),
                  cls == SvClass::Diagonal ? available() : 1);
        for (int k = 1; k <= 6; ++k)
            EXPECT_EQ(team_with([&](auto& p) { p.dense[static_cast<std::size_t>(k - 1)] = flat; }, cls),
                      cls == detail::dense_class(k) ? 1 : available())
                << "dense " << k;
        // Without the moving passes, those on one target are read.
        ThreadingCosts still = v11321::costs_with(1e-9, 1e-6);
        still.shared = {};
        still.in_cache.streaming = still.in_cache.diagonal = flat;
        EXPECT_EQ(TeamTable::from_costs(still)->team(work(cls, kSmall), 0).threads, 1);
    }
}

TEST(V11321TeamModel, AStatePastTheCachesReadsTheMemoryFigures) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    if (available() < 2) GTEST_SKIP() << "one thread: every team is one";
    std::size_t past = 1;
    while (past * kBytesPerAmplitude <= hw::llc_bytes() * hw::llc_instances()) past *= 2;
    ThreadingCosts c = v11321::costs_with(1e-9, 1e-6);
    c.memory_bound.streaming.assign(c.team_sizes.size(), 1.0);
    c.memory_bound.diagonal.assign(c.team_sizes.size(), 1.0);
    const auto table = TeamTable::from_costs(c);
    for (const SvClass cls : classes()) {
        EXPECT_EQ(table->team(work(cls, 1 << 10), 0).threads, available());
        EXPECT_EQ(table->team(work(cls, past), 0).threads, 1);
    }
}

TEST(V11321TeamModel, ARegionAfterALongPassIsPricedCold) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    ThreadingCosts c = v11321::costs_with(1e-15, 1e-6);
    c.cold_region_seconds.assign(c.team_sizes.size(), 1e3);
    const SvWork w = work(SvClass::Gate, 1 << 12);
    c.block_time_ms = 0;  // every pass outlasts it
    EXPECT_EQ(TeamTable::from_costs(c)->team(w, 0).threads, 1);
    c.block_time_ms = 1'000'000;  // none does
    EXPECT_EQ(TeamTable::from_costs(c)->team(w, 0).threads, available());
    c.block_time_ms.reset();  // nothing says when a team sleeps
    EXPECT_EQ(TeamTable::from_costs(c)->team(w, 0).threads, available());
}

TEST(V11321TeamModel, AMissingFigureLeavesTheGrainRule) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    ThreadingCosts c = v11321::costs_with(1e-15, 1e-6);
    c.memory_bound = {};
    std::size_t past = 1;
    while (past * kBytesPerAmplitude <= hw::llc_bytes() * hw::llc_instances()) past *= 2;

    const Pinned pinned(c);
    ASSERT_EQ(detail::t_team_model, pinned.scope.model());
    EXPECT_EQ(pinned.scope.model()->team(work(SvClass::Gate, past)).threads, 0);
    // The grain rule reads its own count of the pass's work.
    const SvWork two_grains{2 * detail::parallel_grain(), past, SvClass::Gate, 0};
    const SvWork no_grain{1, past, SvClass::Gate, 0};
    EXPECT_EQ(detail::sv_team(two_grains).threads, std::min(2, available()));
    EXPECT_EQ(detail::sv_team(no_grain).threads, 1);
    const ExecutionReport only_fallbacks = pinned.report();
    EXPECT_FALSE(only_fallbacks.threading_costs.has_value()) << "the costs decided nothing";

    EXPECT_EQ(detail::sv_team(work(SvClass::Gate, 1 << 10)).threads, available());
    const ExecutionReport report = pinned.report();
    ASSERT_EQ(report.kernel_teams.size(), 1u);
    EXPECT_EQ(report.kernel_teams[0].pass_class, "Gate");
    EXPECT_EQ(report.kernel_teams[0].decisions, 3u);
    EXPECT_EQ(report.kernel_teams[0].grain_fallbacks, 2u);
    ASSERT_TRUE(report.threading_costs.has_value());
    EXPECT_EQ(report.threading_costs->region_seconds, c.region_seconds);
}

TEST(V11321TeamModel, NothingIsMeasuredUnderSetCosts) {
    const auto table = TeamTable::from_costs(v11321::costs_with(1e-9, 1e-9));
    ASSERT_NE(table->costs(), nullptr);
    const SvWork w = work(SvClass::Gate, 1 << 10);
    EXPECT_TRUE(table->shortlist(w, kRoom).empty());
    EXPECT_EQ(table->sweep_seconds(w, kRoom), 0.0);
    EXPECT_FALSE(TeamModel(table, kRoom).measured());
}

// =============================================================================
// A measured table
// =============================================================================

TEST(V11321TeamModel, ASizeIsMeasuredOnceThereIsRoom) {
#ifdef _OPENMP
    const detail::ScopedThreadCap held(kOwnLimit, kContext);
    const auto table = TeamTable::measured(false);
    constexpr int kQubits = 9;
    const std::uint64_t bytes = kBytesPerAmplitude << kQubits;
    const SvWork w = work(SvClass::Gate, std::size_t{1} << kQubits);
    if (table->team(w, bytes - 1).threads != 0)
        GTEST_SKIP() << "this process already measured the size";
    EXPECT_EQ(table->team(w, bytes - 1).threads, 0);
    EXPECT_TRUE(table->shortlist(w, bytes - 1).empty());
    EXPECT_EQ(table->sweep_seconds(w, bytes - 1), 0.0);

    const TeamChoice kept = table->team(w, bytes);
    ASSERT_GE(kept.threads, 1);
    EXPECT_LE(kept.threads, kOwnLimit);
    EXPECT_EQ(kept.layout, TeamLayout::Unplaced);
    const double seconds = table->sweep_seconds(w, bytes);
    EXPECT_GT(seconds, 0.0);
    // Kept, whatever room the next call has, and one team for every class.
    for (const SvClass cls : classes())
        for (const std::uint64_t room : {std::uint64_t{0}, kRoom}) {
            const SvWork other = work(cls, std::size_t{1} << kQubits);
            if (cls == SvClass::Gate || room != 0) {
                EXPECT_EQ(table->team(other, room), kept) << detail::sv_class_name(cls);
            }
        }
    EXPECT_EQ(table->sweep_seconds(w, 0), seconds) << "timed again";

    // The candidates: the kept one first, none twice, each a size the machine
    // suggests.
    const auto some = table->shortlist(w, 0), every = table->shortlist(w, 0, true);
    ASSERT_FALSE(some.empty());
    EXPECT_EQ(some.front(), kept);
    EXPECT_EQ(every.front(), kept);
    EXPECT_LE(some.size(), detail::SHORTLIST_MAX);
    EXPECT_GE(every.size(), some.size());
    std::set<int> teams;
    for (const TeamChoice& c : every) {
        EXPECT_TRUE(teams.insert(c.threads).second) << c.threads << " twice";
        EXPECT_LE(c.threads, kOwnLimit);
    }
#else
    GTEST_SKIP() << "no OpenMP in this build";
#endif
}

TEST(V11321TeamModel, AStateOfOneAmplitudeHasNoFigure) {
    const auto table = TeamTable::measured(false);
    EXPECT_EQ(table->team(work(SvClass::Gate, 1), kRoom).threads, 0);
    EXPECT_EQ(table->team(work(SvClass::Gate, 0), kRoom).threads, 0);
    EXPECT_TRUE(table->shortlist(work(SvClass::Gate, 1), kRoom).empty());
}

TEST(V11321TeamModel, InsideAParallelRegionNothingIsMeasuredOrKept) {
#ifdef _OPENMP
    const detail::ScopedThreadCap held(kOwnLimit, kContext);
    const auto table = TeamTable::measured(false);
    const SvWork w = work(SvClass::Gate, 1 << 8);
    if (table->team(w, 0).threads != 0) GTEST_SKIP() << "this process already measured the size";
    TeamChoice inside{-1, TeamLayout::Unplaced};
    if (!inside_a_region([&] { inside = table->team(w, kRoom); }))
        GTEST_SKIP() << "no second thread for a parallel region";
    EXPECT_EQ(inside.threads, 0);
    EXPECT_EQ(table->sweep_seconds(w, 0), 0.0) << "timed inside the region";
    const TeamChoice after = table->team(w, kRoom);
    EXPECT_GE(after.threads, 1) << "what the region was told was kept";
    // A figure already kept is given there too.
    ASSERT_TRUE(inside_a_region([&] { inside = table->team(w, kRoom); }));
    EXPECT_EQ(inside, after);
#else
    GTEST_SKIP() << "no OpenMP in this build";
#endif
}

TEST(V11321TeamModel, AProcessHasOneTableForEachThreadLimit) {
#ifdef _OPENMP
    constexpr int kCallers = 4;
    std::array<std::shared_ptr<TeamTable>, kCallers> tables;
    std::array<TeamChoice, kCallers> choices;
    std::array<double, kCallers> seconds{};
    std::vector<std::thread> callers;
    const SvWork w = work(SvClass::Gate, 1 << 7);
    for (std::size_t i = 0; i < kCallers; ++i)
        callers.emplace_back([&, i] {
            const detail::ScopedThreadCap held(kOwnLimit, kContext);
            tables[i] = TeamTable::measured(false);
            choices[i] = tables[i]->team(w, kRoom);
            seconds[i] = tables[i]->sweep_seconds(w, kRoom);
        });
    for (std::thread& t : callers) t.join();
    EXPECT_GE(choices[0].threads, 1);
    for (std::size_t i = 1; i < kCallers; ++i) {
        EXPECT_EQ(tables[i], tables[0]);
        EXPECT_EQ(choices[i], choices[0]);
        EXPECT_EQ(seconds[i], seconds[0]) << "measured twice";
    }
    EXPECT_EQ(tables[0]->costs(), nullptr);
    {
        const detail::ScopedThreadCap held(kOwnLimit, kContext);
        EXPECT_NE(TeamTable::measured(true), tables[0]) << "a placed table holds other cells";
    }
    const detail::ScopedThreadCap held(kOwnLimit - 1, kContext);
    EXPECT_NE(TeamTable::measured(false), tables[0]);
#else
    GTEST_SKIP() << "no OpenMP in this build";
#endif
}

TEST(V11321TeamModel, AStateIsTimedAtItsWidthUpToTwiceTheCaches) {
    const auto table = TeamTable::measured(false);
    const std::size_t caches = hw::llc_bytes() * hw::llc_instances();
    int widest = 1;
    while (caches > 0 && (kBytesPerAmplitude << widest) < 2 * caches) ++widest;
    for (int q = 0; q <= 40; ++q) {
        const int timed = table->sweep_qubits(work(SvClass::Gate, std::size_t{1} << q));
        if (caches > 0) {
            EXPECT_EQ(timed, std::min(q, widest)) << q << " qubits";
        } else {
            EXPECT_LE(timed, q);
        }
    }
}

// =============================================================================
// Cells and shortlists
// =============================================================================

TEST(V11321TeamModel, ACellHoldsATeamAndItsLayout) {
    std::set<std::int16_t> codes;
    for (int team = 1; team <= detail::kCellMaxTeam; ++team)
        for (const TeamLayout layout :
             {TeamLayout::Unplaced, TeamLayout::Packed, TeamLayout::Spread}) {
            const std::int16_t cell = detail::encode_cell(team, layout);
            ASSERT_GT(cell, 0) << team;
            ASSERT_TRUE(codes.insert(cell).second) << team;
            ASSERT_EQ(detail::decode_cell(cell), (TeamChoice{team, layout}));
        }
    EXPECT_EQ(detail::decode_cell(detail::encode_cell(detail::kCellMaxTeam + 1, TeamLayout::Spread)),
              (TeamChoice{detail::kCellMaxTeam, TeamLayout::Spread}));
    EXPECT_EQ(detail::decode_cell(detail::encode_cell(0, TeamLayout::Packed)),
              (TeamChoice{1, TeamLayout::Packed}));
    for (const std::int16_t none :
         {detail::kCellUnknown, detail::kCellNoFigure, detail::kCellRetry})
        EXPECT_EQ(detail::decode_cell(none).threads, 0);
}

TEST(V11321TeamModel, AShortlistIsTheKeptChoiceThenTheFastest) {
    const auto choice = [](int t, TeamLayout l = TeamLayout::Packed) { return TeamChoice{t, l}; };
    const double limit = detail::SHORTLIST_RATIO;
    // Offered out of order; the kept choice is not the sweep's fastest.
    const std::vector<TeamOffer> offers = {
        {choice(8), 1.5}, {choice(2), limit}, {choice(4), 1.0}, {choice(1), limit * 1.01},
        {choice(4, TeamLayout::Spread), 1.2}};
    EXPECT_EQ(detail::shortlist_of(choice(8), offers),
              (std::vector<TeamChoice>{choice(8), choice(4), choice(4, TeamLayout::Spread),
                                       choice(2)}));
    EXPECT_EQ(detail::shortlist_of(choice(8), offers, true),
              (std::vector<TeamChoice>{choice(8), choice(4), choice(4, TeamLayout::Spread),
                                       choice(2), choice(1)}));
    // At most SHORTLIST_MAX, the kept one counted.
    std::vector<TeamOffer> many;
    for (int t = 1; t <= 10; ++t) many.push_back({choice(t), 1.0 + 0.01 * t});
    const auto cut = detail::shortlist_of(choice(9), many);
    ASSERT_EQ(cut.size(), detail::SHORTLIST_MAX);
    EXPECT_EQ(cut.front(), choice(9));
    EXPECT_EQ(cut.back(), choice(static_cast<int>(detail::SHORTLIST_MAX) - 1));
    EXPECT_EQ(detail::shortlist_of(choice(9), many, true).size(), many.size());
    EXPECT_EQ(detail::shortlist_of(choice(3), {}), std::vector<TeamChoice>{choice(3)});
}

// =============================================================================
// One call's model
// =============================================================================

TEST(V11321TeamModel, AWorkersUsesAreAddedToTheRuns) {
    TeamModel run(TeamTable::from_costs(v11321::costs_with(1e-9, 1e-9)), kRoom);
    run.set_run_choice({3, TeamLayout::Packed});
    run.note(SvClass::Dense2, 3, TeamLayout::Packed, false);
    TeamModel worker = run.worker_view();
    EXPECT_EQ(worker.run_choice(), run.run_choice());
    EXPECT_EQ(worker.table(), run.table());
    ExecutionReport report;
    worker.fill_report(report);
    EXPECT_TRUE(report.kernel_teams.empty()) << "a view starts with nothing noted";

    const int wide = available() + 4;  // past the histogram the limit asks for
    worker.note(SvClass::Dense2, wide, TeamLayout::Spread, false);
    worker.note(SvClass::Dense2, 2, TeamLayout::Unplaced, true);
    worker.note(SvClass::Gate, 1, TeamLayout::Unplaced, true);
    run.absorb(worker);
    run.fill_report(report);
    EXPECT_EQ(report.team_rule, TeamRule::Auto);
    ASSERT_EQ(report.kernel_teams.size(), 2u);
    EXPECT_EQ(report.kernel_teams[0].pass_class, "Gate");
    EXPECT_EQ(report.kernel_teams[0].decisions, 1u);
    const KernelTeamUse& dense = report.kernel_teams[1];
    EXPECT_EQ(dense.pass_class, "Dense2");
    EXPECT_EQ(dense.decisions, 3u);
    EXPECT_EQ(dense.grain_fallbacks, 1u);
    EXPECT_EQ(dense.packed, 1u);
    EXPECT_EQ(dense.spread, 1u);
    EXPECT_EQ(dense.min_team, 2);
    EXPECT_EQ(dense.max_team, wide);
    ASSERT_GT(dense.histogram.size(), static_cast<std::size_t>(wide));
    for (const int t : {2, 3, wide})
        EXPECT_EQ(dense.histogram[static_cast<std::size_t>(t)], 1u) << t;
    EXPECT_EQ(std::accumulate(dense.histogram.begin(), dense.histogram.end(), std::uint64_t{0}),
              dense.decisions);
}

TEST(V11321TeamModel, APinnedTeamServesEveryPass) {
    TeamModel model(TeamTable::from_costs(v11321::costs_with(1e3, 1e-9)), kRoom);
    model.set_run_choice({2, TeamLayout::Spread});
    for (const SvClass cls : classes())
        EXPECT_EQ(model.team(work(cls, 1 << 10)), (TeamChoice{2, TeamLayout::Spread}));
    if (!caches_known()) return;
    model.set_run_choice({0, TeamLayout::Unplaced});
    EXPECT_EQ(model.team(work(SvClass::Gate, 1 << 10)).threads, 1) << "the pin was not lifted";
}

TEST(V11321TeamModel, AGrainSetsTheModelAsideAndPutsItBack) {
    const std::size_t outer_grain = detail::parallel_grain();
    ASSERT_EQ(detail::t_team_model, nullptr);
    {
        const Pinned pinned(v11321::costs_with(1e-15, 1e-6));
        TeamModel* const model = pinned.scope.model();
        ASSERT_EQ(detail::t_team_model, model);
        {
            const detail::ScopedParallelGrain none(0);
            EXPECT_EQ(detail::t_team_model, model);
            EXPECT_EQ(detail::parallel_grain(), outer_grain);
        }
        {
            const detail::ScopedParallelGrain grain(5);
            EXPECT_EQ(detail::t_team_model, nullptr);
            EXPECT_EQ(detail::parallel_grain(), 5u);
            EXPECT_EQ(detail::sv_team(work(SvClass::Gate, 11)).threads, std::min(2, available()));
        }
        EXPECT_EQ(detail::t_team_model, model);
        EXPECT_EQ(detail::parallel_grain(), outer_grain);
        {
            const detail::ScopedGrainRule rule;
            EXPECT_EQ(detail::t_team_model, nullptr);
            EXPECT_EQ(detail::parallel_grain(), outer_grain);
            // Another thread has no model of its own.
            TeamModel* elsewhere = model;
            std::thread([&] { elsewhere = detail::t_team_model; }).join();
            EXPECT_EQ(elsewhere, nullptr);
        }
        EXPECT_EQ(detail::t_team_model, model);
        {
            const detail::ScopedTeamModel manual(false, {}, kRoom);
            EXPECT_EQ(manual.model(), nullptr);
        }
        EXPECT_EQ(detail::t_team_model, model) << "a call that made no model took the caller's";
        {
            TeamModel trial = model->worker_view();
            const detail::ScopedTrialModel scope(trial);
            EXPECT_EQ(detail::t_team_model, &trial);
            (void)detail::sv_team(work(SvClass::Gate, 1 << 10));
        }
        EXPECT_EQ(detail::t_team_model, model);
        EXPECT_TRUE(pinned.report().kernel_teams.empty())
            << "a decision of the grain rule or of a trial was noted";
    }
    EXPECT_EQ(detail::t_team_model, nullptr);
}

TEST(V11321TeamModel, ATeamStaysWithinTheLimitInForceNow) {
#ifdef _OPENMP
    if (available() < 2) GTEST_SKIP() << "one thread: every team is one";
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    const Pinned pinned(v11321::costs_with(1e-15, 1e-6));
    EXPECT_EQ(detail::sv_team(work(SvClass::Gate, 1 << 10)).threads, available());
    const detail::ScopedThreadCap lower(1, kContext);
    EXPECT_EQ(detail::sv_team(work(SvClass::Gate, 1 << 10)).threads, 1);
#else
    GTEST_SKIP() << "no OpenMP in this build";
#endif
}

// =============================================================================
// The timing rules
// =============================================================================

TEST(V11321TeamModel, AStretchIsWholeWalksFromTheFirstCall) {
    for (const long walks : {1L, 2L, 5L}) {
        Recorder pass;
        pass.length = 3;
        pass.calls = 7;  // where another stretch left it
        EXPECT_GE(detail::walks_seconds(pass, walks), 0.0);
        EXPECT_EQ(pass.stretches(0), std::vector<std::size_t>{static_cast<std::size_t>(3 * walks)});
    }
    // Doubled until it fills the time asked for.
    Recorder slow;
    slow.length = 2;
    slow.takes = std::chrono::milliseconds(2);
    const detail::WalkStretch s = detail::walks_to_fill(slow, 6e-3);
    EXPECT_GE(s.seconds, 6e-3);
    std::size_t calls = 2;
    for (const std::size_t length : slow.stretches(0)) {
        EXPECT_EQ(length, calls);
        calls *= 2;
    }
    EXPECT_EQ(static_cast<std::size_t>(s.walks) * 2, calls / 2);
}

TEST(V11321TeamModel, NoStretchStartsOnceItsBudgetIsSpent) {
    // One walk takes longer than every round together.
    Recorder slow;
    slow.length = 3;
    slow.takes = std::chrono::milliseconds(2);
    const double per_call = detail::fastest_walk(slow, 4, 1e-3);
    EXPECT_GE(per_call, 2e-3);
    EXPECT_EQ(slow.stretches(1), std::vector<std::size_t>{3}) << "one call untimed, then one walk";

    // Short passes: after the stretches that find the length, at most the
    // other rounds, all of that length.
    Recorder quick;
    quick.length = 5;
    const int rounds = 4;
    EXPECT_GT(detail::fastest_walk(quick, rounds, 1e-3), 0.0);
    const std::vector<std::size_t> lengths = quick.stretches(1);
    ASSERT_FALSE(lengths.empty());
    std::size_t first_full = 0;
    while (first_full + 1 < lengths.size() && lengths[first_full + 1] > lengths[first_full])
        ++first_full;
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        EXPECT_EQ(lengths[i] % quick.length, 0u);
        if (i > first_full) {
            EXPECT_EQ(lengths[i], lengths[first_full]);
        }
    }
    EXPECT_LE(lengths.size() - first_full, static_cast<std::size_t>(rounds));
}

TEST(V11321TeamModel, TheFastestStretchIsPerCall) {
    int calls = 0;
    auto pass = [&] {
        ++calls;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    };
    // 2 ms a call fill 5 ms in four calls, or in two on a slow clock.
    const long fill = detail::calls_to_fill(pass, 5e-3);
    EXPECT_GE(fill, 1);
    EXPECT_LE(fill, 4);
    EXPECT_EQ(detail::calls_to_fill(pass, 1e-3), 1) << "the first call was long enough";
    volatile int others = 0;  // so that a stretch of calls is not folded into one
    auto other = [&] { others = others + 1; };
    calls = 0;
    const auto best = detail::fastest(3, 1e-3, pass, other);
    EXPECT_GE(best[0], 2e-3) << "seconds a call, which takes at least 2 ms";
    EXPECT_TRUE(std::isfinite(best[1]));
    EXPECT_EQ(calls, 1 + 3) << "one call to find the length, then one a round";
}

TEST(V11321TeamModel, AWalkOfTheSweepReachesEveryQubit) {
    const auto state_of = member_of(SweepState{});
    const auto matrix_of = member_of(SweepMatrix{});
    for (int m = 3; m <= 13; ++m) {
        SCOPED_TRACE(std::to_string(m) + " qubits");
        SvSweep plain(m), marked(m);
        if (hw::llc_bytes() == 0 ||
            (kBytesPerAmplitude << m) <= hw::llc_bytes() * hw::llc_instances()) {
            EXPECT_EQ(plain.walk(), static_cast<unsigned>((m + 2) / 3)) << "three gates a call";
        }
        // The block of one sweep does nothing; the other's turns every target in
        // |1> by one angle, which shows on the amplitude of that qubit alone.
        constexpr double kAngle = 0.7;
        std::vector<Complex128>& nothing = plain.*matrix_of;
        std::vector<Complex128>& turn = marked.*matrix_of;
        const std::size_t side = static_cast<std::size_t>(std::llround(std::sqrt(turn.size())));
        for (std::size_t r = 0; r < side; ++r)
            for (std::size_t c = 0; c < side; ++c) {
                const double angle = kAngle * static_cast<double>(std::popcount(r));
                nothing[r * side + c] = Complex128(r == c ? 1.0 : 0.0, 0.0);
                turn[r * side + c] = r == c ? Complex128(std::cos(angle), std::sin(angle))
                                            : Complex128(0.0, 0.0);
            }
        std::set<int> gates, blocks;
        for (unsigned call = 0; call < plain.walk(); ++call) {
            // From |0...0>, a gate gives its qubit's |1> an amplitude.
            Statevector& a = plain.*state_of;
            a.initialize();
            plain.calls = call;
            plain();
            std::size_t reached = 0;
            for (std::size_t i = 0; i < a.dim; ++i)
                if (a.real_parts[i] != 0.0 || a.imag_parts[i] != 0.0) reached |= i;
            for (int q = 0; q < m; ++q)
                if ((reached >> q) & 1) gates.insert(q);

            // From one amplitude on each single-qubit state the two sweeps
            // differ where the block turned.
            for (int q = 0; q < m; ++q) {
                const auto run = [&](SvSweep& sweep) {
                    Statevector& s = sweep.*state_of;
                    s.initialize();
                    s.real_parts[0] = 0.0;
                    s.real_parts[std::size_t{1} << q] = 1.0;
                    sweep.calls = call;
                    sweep();
                };
                run(plain);
                run(marked);
                const Statevector& x = plain.*state_of;
                const Statevector& y = marked.*state_of;
                // Where qubit q alone is 1, only a turn of q changes the
                // amplitude, and gates on the others leave it one.
                const std::size_t at = std::size_t{1} << q;
                const double turned = std::hypot(y.real_parts[at] - x.real_parts[at],
                                                 y.imag_parts[at] - x.imag_parts[at]);
                if (turned > 1e-9) blocks.insert(q);
            }
        }
        EXPECT_EQ(gates.size(), static_cast<std::size_t>(m)) << "some qubit had no gate";
        EXPECT_TRUE(blocks.count(m - 1)) << "no block on the top qubit";
    }
}

TEST(V11321TeamModel, PastTheCachesOneCallIsAWalk) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: nothing says where the caches end";
    int m = 1;
    while ((kBytesPerAmplitude << m) <= hw::llc_bytes() * hw::llc_instances()) ++m;
    if (hw::available_memory_bytes() / 4 < (kBytesPerAmplitude << m))
        GTEST_SKIP() << "too little memory for a state past the caches";
    EXPECT_EQ(SvSweep(m).walk(), 1u);
    EXPECT_GT(SvSweep(m - 1).walk(), 1u);
}

TEST(V11321TeamModel, TheTimedKernelsKeepTheState) {
    constexpr int kQubits = 9;
    Statevector state(kQubits);
    const detail::CalibrationKernels k{state.real_parts, state.imag_parts, kQubits};
    const auto expect_a_state = [&](const char* after) {
        double norm = 0.0;
        for (std::size_t i = 0; i < state.dim; ++i) {
            ASSERT_TRUE(std::isfinite(state.real_parts[i]) && std::isfinite(state.imag_parts[i]))
                << after;
            norm += state.real_parts[i] * state.real_parts[i] +
                    state.imag_parts[i] * state.imag_parts[i];
        }
        // A few roundings on each of the state's amplitudes.
        EXPECT_NEAR(norm, 1.0,
                    64.0 * static_cast<double>(state.dim) * std::numeric_limits<double>::epsilon())
            << after;
    };
    k.fill();
    expect_a_state("fill");
    k.h();
    k.cphase();
    for (int q = 0; q < kQubits; ++q) k.h_at(q);
    expect_a_state("gates");
    for (int lo = 0; lo + 1 < kQubits; ++lo) k.cphase_at(lo, kQubits - 1);
    expect_a_state("phases");
    for (int b = 1; b <= 6; ++b) {
        detail::apply_dense(k.re, k.im, k.dim(), k.targets(b), detail::CalibrationKernels::dft(b));
        expect_a_state("a dense block");
    }
    // The targets a block takes are distinct, on the register, and move.
    for (int b = 1; b <= 6; ++b)
        for (unsigned shift = 0; shift < 2 * kQubits; ++shift) {
            const std::vector<int> t = detail::moving_targets(b, kQubits, shift);
            EXPECT_EQ(std::set<int>(t.begin(), t.end()).size(), static_cast<std::size_t>(b));
            EXPECT_GE(*std::min_element(t.begin(), t.end()), 0);
            EXPECT_LT(*std::max_element(t.begin(), t.end()), kQubits);
            EXPECT_NE(t, detail::moving_targets(b, kQubits, shift + 1));
        }
}

// =============================================================================
// The run-off
// =============================================================================

TEST(V11321TeamModel, ALoneCandidateIsNotTimedAgain) {
    CellRunoff none;
    EXPECT_EQ(none.sweep_best().threads, 0);
    CellRunoff one;
    one.offer(3, TeamLayout::Packed, 0.5);
    Recorder pass;
    EXPECT_EQ(one.settle(pass, 1e-3, kContext), (TeamChoice{3, TeamLayout::Packed}));
    EXPECT_TRUE(pass.seen.empty());
}

TEST(V11321TeamModel, OnATieTheSweepsFastestStays) {
    // Sweep times no stretch comes below, so they decide.
    const double least = std::numeric_limits<double>::min();
    for (const bool packed_first : {true, false}) {
        CellRunoff runoff;
        const TeamLayout first = packed_first ? TeamLayout::Packed : TeamLayout::Spread;
        const TeamLayout second = packed_first ? TeamLayout::Spread : TeamLayout::Packed;
        runoff.offer(1, first, least);
        runoff.offer(1, second, least);
        runoff.offer(1, TeamLayout::Unplaced, 1.0);
        EXPECT_EQ(runoff.sweep_best(), (TeamChoice{1, first}));
        Recorder pass;
        EXPECT_EQ(runoff.settle(pass, 1e-6, kContext), (TeamChoice{1, first}));
    }
    // The second of the sweep, offered before or after the first.
    CellRunoff late;
    late.offer(1, TeamLayout::Unplaced, 3.0);
    late.offer(1, TeamLayout::Packed, 2.0);
    late.offer(1, TeamLayout::Spread, 1.0);
    EXPECT_EQ(late.sweep_best(), (TeamChoice{1, TeamLayout::Spread}));
}

TEST(V11321TeamModel, TheRunoffKeepsTheFastestStretch) {
    // The sweep rates them the wrong way round, and slower than either is.
    struct ByLayout : Recorder {
        std::vector<TeamLayout> layouts;
        std::vector<int> limits;
        void operator()() {
            layouts.push_back(detail::t_forced_layout);
            limits.push_back(available());
            Recorder::operator()();
            if (detail::t_forced_layout == TeamLayout::Packed)
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
    };
    CellRunoff runoff;
    runoff.offer(1, TeamLayout::Packed, 10.0);
    runoff.offer(2, TeamLayout::Spread, 11.0);
    runoff.offer(1, TeamLayout::Unplaced, 12.0);  // third: never timed
    ByLayout pass;
    pass.length = 2;
    const TeamLayout outer = detail::t_forced_layout;
    const int limit = available();
    EXPECT_EQ(runoff.settle(pass, 1e-4, kContext), (TeamChoice{2, TeamLayout::Spread}));
    EXPECT_EQ(detail::t_forced_layout, outer);
    EXPECT_EQ(available(), limit);

    // Turns: a run of calls under one candidate. Every candidate has one a
    // round, and the order swaps from round to round.
    std::vector<TeamLayout> turns;
    for (std::size_t i = 0; i < pass.layouts.size(); ++i) {
        EXPECT_NE(pass.layouts[i], TeamLayout::Unplaced);
#ifdef _OPENMP
        EXPECT_EQ(pass.limits[i], pass.layouts[i] == TeamLayout::Packed ? 1 : 2);
#endif
        if (turns.empty() || pass.layouts[i] != turns.back()) turns.push_back(pass.layouts[i]);
    }
    // Swapped rounds put two turns of one candidate side by side, which read as
    // one here: P S, S P, P S, ... leaves one change a round and the first turn.
    EXPECT_EQ(turns.size(), static_cast<std::size_t>(detail::kRunoffRounds) + 1);
}
