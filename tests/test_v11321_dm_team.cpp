// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the threads a density-matrix pass is given.
//
// The rules are read from dm_team, which every parallel pass over the matrix
// asks. A table made from costs is held to the least of region plus pass worked
// out here, with each pass read as the statevector pass of the same arithmetic
// (dm_team.hpp); a measured one to when it measures and what it keeps.

#include <gtest/gtest.h>

#include "lindblad/detail/dm_team.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lindblad;
using detail::DmClass;
using detail::DmTeamModel;
using detail::DmTeamTable;
using detail::DmWork;
using detail::TeamChoice;
using detail::TeamLayout;

namespace {

constexpr const char* kContext = "V11321DmTeam";
constexpr std::uint64_t kRoom = std::uint64_t{1} << 40;  // more than any scratch matrix here
constexpr std::size_t kUnits = std::size_t{1} << 40;     // a loop longer than any team

// A thread limit no other suite runs under, so the process's measured table for
// it starts empty.
constexpr int kOwnLimit = 7;

int available() { return static_cast<int>(hw::available_threads()); }
bool caches_known() { return hw::llc_bytes() != 0 && hw::llc_instances() != 0; }

const std::vector<DmClass>& classes() {
    static const std::vector<DmClass> all = [] {
        std::vector<DmClass> v;
        for (int c = 0; c < detail::kDmClasses; ++c) v.push_back(static_cast<DmClass>(c));
        return v;
    }();
    return all;
}

// The statevector pass a density-matrix pass is priced as: the qubits of a
// dense block (0 for none), whether it is a diagonal, and how many one-qubit
// gates its arithmetic is worth an element.
struct Priced {
    DmClass cls;
    int gate_qubits;  // the narrowest register that has the pass
    int dense;
    bool diagonal;
    double weight;
};
const std::vector<Priced>& priced() {
    static const std::vector<Priced> all = {
        {DmClass::Ket1, 1, 1, false, 1.0},     {DmClass::Ket2, 2, 2, false, 1.0},
        {DmClass::Ket3, 3, 3, false, 1.0},     {DmClass::Bra1, 1, 1, false, 1.0},
        {DmClass::Bra2, 2, 2, false, 1.0},     {DmClass::Bra3, 3, 3, false, 1.0},
        {DmClass::Superop1, 1, 2, false, 1.0}, {DmClass::Superop2, 2, 4, false, 1.0},
        {DmClass::Superop3, 3, 6, false, 1.0}, {DmClass::Permute, 0, 0, false, 2.0},
        {DmClass::Phase, 0, 0, true, 1.0},     {DmClass::Trace, 0, 0, false, 4.0},
    };
    return all;
}

// The elements a pass runs over: the whole matrix, or one element a row for a
// trace.
double elements(DmClass cls, int n) { return std::ldexp(1.0, cls == DmClass::Trace ? n : 2 * n); }

DmWork work(DmClass cls, int n, std::size_t units = kUnits) {
    return {std::size_t{1} << (2 * n), n, cls, units};
}

// A pass under no model.
int fixed(std::size_t elements_touched, std::size_t units = kUnits) {
    return detail::dm_team({elements_touched, 5, DmClass::Ket1, units}).threads;
}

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

}  // namespace

// =============================================================================
// The fixed rule
// =============================================================================

TEST(V11321DmTeam, OutsideASimulatorAPassTakesAllOrOne) {
    ASSERT_EQ(detail::t_dm_team_model, nullptr);
    ASSERT_EQ(detail::t_dm_grain, 0u);
    // Two matrices whose one-qubit ket pass lies either side of the threshold:
    // it touches every element.
    int n = 1;
    while ((std::size_t{1} << (2 * n)) < detail::DM_PAR_THRESHOLD) ++n;
    EXPECT_EQ(fixed(std::size_t{1} << (2 * n)), available());
    EXPECT_EQ(fixed(std::size_t{1} << (2 * (n - 1))), 1);
    EXPECT_EQ(fixed(detail::DM_PAR_THRESHOLD), available());
    EXPECT_EQ(fixed(detail::DM_PAR_THRESHOLD - 1), 1);
    EXPECT_EQ(fixed(0), 1);
}

TEST(V11321DmTeam, AGrainIsTheLeastWorkAThreadGets) {
    for (const int limit : v11321::teams()) {
        const detail::ScopedThreadCap held(limit, kContext);
        const int threads = available();
        {
            const detail::ScopedDmTeam one(1, {}, 0);
            EXPECT_EQ(fixed(std::size_t{1} << 10), threads);
            // Never more threads than the loop has turns.
            for (const std::size_t units : {std::size_t{1}, std::size_t{2}, std::size_t{4}})
                EXPECT_EQ(fixed(std::size_t{1} << 10, units),
                          std::min<int>(threads, static_cast<int>(units)));
            EXPECT_EQ(fixed(0), 1);
            EXPECT_EQ(fixed(std::size_t{1} << 10, 0), 1);
        }
        {
            const detail::ScopedDmTeam grain(1000, {}, 0);
            EXPECT_EQ(fixed(999), 1);
            EXPECT_EQ(fixed(1999), 1);
            EXPECT_EQ(fixed(2000), std::min(2, threads));
            EXPECT_EQ(fixed(5999), std::min(5, threads));
        }
        const detail::ScopedDmTeam huge(std::numeric_limits<std::size_t>::max(), {}, 0);
        EXPECT_EQ(fixed(std::size_t{1} << 40), 1);
    }
}

// =============================================================================
// A table made from costs
// =============================================================================

TEST(V11321DmTeam, TheTeamIsTheLeastOfRegionPlusPass) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    constexpr double kRegion = 1e-6, kPass = 1e-9;
    ThreadingCosts costs = v11321::costs_with(kRegion, kPass);
    for (std::size_t i = 0; i < costs.region_seconds.size(); ++i)
        costs.region_seconds[i] = kRegion * costs.team_sizes[i];
    const auto table = DmTeamTable::from_costs(costs);
    std::set<int> met;
    for (const Priced& p : priced())
        for (int n = std::max(p.gate_qubits, 1); n <= 13; ++n) {
            const double seconds = kPass * elements(p.cls, n) * p.weight;
            int best = 1;
            double least = seconds;
            for (int t = 2; t <= available(); ++t)
                if (kRegion * t + seconds / t < least) {
                    least = kRegion * t + seconds / t;
                    best = t;
                }
            const TeamChoice got = table->team(work(p.cls, n), 0);
            EXPECT_EQ(got.threads, best) << detail::dm_class_name(p.cls) << ", " << n << " qubits";
            EXPECT_EQ(got.layout, TeamLayout::Unplaced);
            met.insert(best);
        }
    if (available() > 2) {
        EXPECT_GT(met.size(), 2u) << "only the two ends were chosen";
    }
}

TEST(V11321DmTeam, EachClassReadsTheFiguresOfItsArithmetic) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    if (available() < 2) GTEST_SKIP() << "one thread: every team is one";
    ASSERT_EQ(priced().size(), static_cast<std::size_t>(detail::kDmClasses));
    const std::vector<double> flat(static_cast<std::size_t>(available()), 1.0);
    const auto team = [&](const ThreadingCosts& c, DmClass cls) {
        return DmTeamTable::from_costs(c)->team(work(cls, 4), 0).threads;
    };
    for (const Priced& p : priced()) {
        SCOPED_TRACE(detail::dm_class_name(p.cls));
        for (int k = 1; k <= 6; ++k) {
            ThreadingCosts c = v11321::costs_with(1e-9, 1e-6);
            c.shared.dense[static_cast<std::size_t>(k - 1)] = flat;  // a block that gains nothing
            EXPECT_EQ(team(c, p.cls), k == p.dense ? 1 : available()) << "dense " << k;
        }
        ThreadingCosts c = v11321::costs_with(1e-9, 1e-6);
        c.shared.diagonal = flat;
        EXPECT_EQ(team(c, p.cls), p.diagonal ? 1 : available());
    }
}

TEST(V11321DmTeam, ATeamStaysWithinItsLoopAndTheLimit) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    const detail::ScopedDmTeam scope(0, v11321::costs_with(1e-15, 1e-6), 0);
    for (const DmClass cls : classes()) {
        EXPECT_EQ(detail::dm_team(work(cls, 6)).threads, available());
        for (const std::size_t units : {std::size_t{1}, std::size_t{2}, std::size_t{3}})
            EXPECT_EQ(detail::dm_team(work(cls, 6, units)).threads,
                      std::min(available(), static_cast<int>(units)))
                << detail::dm_class_name(cls);
        const detail::ScopedThreadCap lower(1, kContext);
        EXPECT_EQ(detail::dm_team(work(cls, 6)).threads, 1);
    }
    const detail::ScopedDmTeam dear(0, v11321::costs_with(1e3, 1e-9), 0);
    for (const DmClass cls : classes())
        EXPECT_EQ(detail::dm_team(work(cls, 6)).threads, 1) << detail::dm_class_name(cls);
}

TEST(V11321DmTeam, AGateWiderThanTheRegisterHasNoFigure) {
    if (!caches_known()) GTEST_SKIP() << "no L3 size: a table made from costs holds no figure";
    const detail::ScopedDmTeam scope(0, v11321::costs_with(1e3, 1e-9), 0);
    std::uint64_t asked = 0;
    for (const Priced& p : priced()) {
        if (p.gate_qubits < 2) continue;
        const DmWork narrow = work(p.cls, p.gate_qubits - 1);
        EXPECT_EQ(scope.model()->team(narrow).threads, 0) << detail::dm_class_name(p.cls);
        // The fixed rule then decides, by the pass's own work.
        EXPECT_EQ(detail::dm_team({detail::DM_PAR_THRESHOLD, narrow.n_qubits, p.cls, kUnits}).threads,
                  available());
        EXPECT_EQ(detail::dm_team(narrow).threads, 1);
        asked += 2;
    }
    ExecutionReport report;
    scope.fill_report(report, 0);
    std::uint64_t fell_back = 0;
    for (const KernelTeamUse& use : report.kernel_teams) {
        EXPECT_EQ(use.grain_fallbacks, use.decisions) << use.pass_class;
        fell_back += use.grain_fallbacks;
    }
    EXPECT_EQ(fell_back, asked);
    EXPECT_FALSE(report.threading_costs.has_value()) << "the costs decided nothing";
}

TEST(V11321DmTeam, NothingIsMeasuredUnderSetCosts) {
    const auto table = DmTeamTable::from_costs(v11321::costs_with(1e-9, 1e-9));
    ASSERT_NE(table->costs(), nullptr);
    EXPECT_TRUE(table->shortlist(work(DmClass::Ket1, 4), kRoom).empty());
    EXPECT_EQ(table->sweep_seconds(work(DmClass::Ket1, 4), kRoom), 0.0);
    EXPECT_FALSE(DmTeamModel(table, kRoom).measured());
}

// =============================================================================
// A measured table
// =============================================================================

TEST(V11321DmTeam, AWidthIsMeasuredOnceThereIsRoom) {
#ifdef _OPENMP
    const detail::ScopedThreadCap held(kOwnLimit, kContext);
    const auto table = DmTeamTable::measured(false);
    constexpr int kQubits = 4;
    if (table->sweep_qubits(kQubits) != kQubits) GTEST_SKIP() << "the caches hold no such matrix";
    const std::uint64_t bytes = sizeof(Complex128) << (2 * kQubits);
    const DmWork w = work(DmClass::Ket1, kQubits);
    if (table->team(w, bytes - 1).threads != 0)
        GTEST_SKIP() << "this process already measured the width";
    EXPECT_EQ(table->team(w, bytes - 1).threads, 0);
    EXPECT_TRUE(table->shortlist(w, bytes - 1).empty());

    const TeamChoice kept = table->team(w, bytes);
    ASSERT_GE(kept.threads, 1);
    EXPECT_LE(kept.threads, kOwnLimit);
    EXPECT_EQ(kept.layout, TeamLayout::Unplaced);
    const double seconds = table->sweep_seconds(w, bytes);
    EXPECT_GT(seconds, 0.0);
    // One team for every class of the width, with no room to measure more.
    for (const DmClass cls : classes())
        EXPECT_EQ(table->team(work(cls, kQubits), 0), kept) << detail::dm_class_name(cls);
    EXPECT_EQ(table->sweep_seconds(w, 0), seconds) << "timed again";

    const auto some = table->shortlist(w, 0), every = table->shortlist(w, 0, true);
    ASSERT_FALSE(some.empty());
    EXPECT_EQ(some.front(), kept);
    EXPECT_LE(some.size(), detail::SHORTLIST_MAX);
    EXPECT_GE(every.size(), some.size());
#else
    GTEST_SKIP() << "no OpenMP in this build";
#endif
}

TEST(V11321DmTeam, ARegisterOfNoQubitsHasNoFigure) {
    EXPECT_EQ(DmTeamTable::measured(false)->team(work(DmClass::Trace, 0), kRoom).threads, 0);
}

TEST(V11321DmTeam, InsideAParallelRegionNothingIsMeasuredOrKept) {
#ifdef _OPENMP
    const detail::ScopedThreadCap held(kOwnLimit, kContext);
    const auto table = DmTeamTable::measured(false);
    const DmWork w = work(DmClass::Superop1, 3);
    if (table->team(w, 0).threads != 0) GTEST_SKIP() << "this process already measured the width";
    TeamChoice inside{-1, TeamLayout::Unplaced};
    if (!inside_a_region([&] { inside = table->team(w, kRoom); }))
        GTEST_SKIP() << "no second thread for a parallel region";
    EXPECT_EQ(inside.threads, 0);
    EXPECT_EQ(table->sweep_seconds(w, 0), 0.0) << "timed inside the region";
    EXPECT_GE(table->team(w, kRoom).threads, 1) << "what the region was told was kept";
#else
    GTEST_SKIP() << "no OpenMP in this build";
#endif
}

TEST(V11321DmTeam, AProcessHasOneTableForEachThreadLimit) {
#ifdef _OPENMP
    constexpr std::size_t kCallers = 4;
    std::array<std::shared_ptr<DmTeamTable>, kCallers> tables;
    std::array<TeamChoice, kCallers> choices;
    std::array<double, kCallers> seconds{};
    std::vector<std::thread> callers;
    const DmWork w = work(DmClass::Ket1, 2);
    for (std::size_t i = 0; i < kCallers; ++i)
        callers.emplace_back([&, i] {
            const detail::ScopedThreadCap held(kOwnLimit, kContext);
            tables[i] = DmTeamTable::measured(false);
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
    const detail::ScopedThreadCap held(kOwnLimit, kContext);
    EXPECT_NE(DmTeamTable::measured(true), tables[0]) << "a placed table holds other cells";
    const detail::ScopedThreadCap fewer(kOwnLimit - 1, kContext);
    EXPECT_NE(DmTeamTable::measured(false), tables[0]);
#else
    GTEST_SKIP() << "no OpenMP in this build";
#endif
}

TEST(V11321DmTeam, AWidthPastTheCachesIsTimedOnTheWidestTheyHold) {
    const auto table = DmTeamTable::measured(false);
    const std::size_t caches = hw::llc_bytes() * hw::llc_instances();
    if (caches == 0) GTEST_SKIP() << "no L3 size: nothing says what the caches hold";
    int widest = 1;
    while ((sizeof(Complex128) << (2 * (widest + 1))) <= caches) ++widest;
    for (int n = 0; n <= 20; ++n)
        EXPECT_EQ(table->sweep_qubits(n), std::min({n, widest, detail::kDmQubitSlots - 1})) << n;
}

// =============================================================================
// One call's model
// =============================================================================

TEST(V11321DmTeam, TheReportListsTheClassesInOrder) {
    DmTeamModel run(DmTeamTable::from_costs(v11321::costs_with(1e-9, 1e-9)), kRoom);
    DmTeamModel worker = run.worker_view();
    EXPECT_EQ(worker.table(), run.table());
    const int wide = available() + 3;
    // Noted back to front, half of them by another thread of the run.
    for (int c = detail::kDmClasses - 1; c >= 0; --c) {
        DmTeamModel& model = c % 2 == 0 ? run : worker;
        model.note(static_cast<DmClass>(c), 1 + c % 3, TeamLayout::Packed, false);
    }
    worker.note(DmClass::Ket1, wide, TeamLayout::Spread, true);
    run.absorb(worker);
    ExecutionReport report;
    run.fill_report(report);
    EXPECT_EQ(report.team_rule, TeamRule::Auto);
    const std::vector<std::string> names = {"Ket1",     "Ket2",     "Ket3",     "Bra1",
                                            "Bra2",     "Bra3",     "Superop1", "Superop2",
                                            "Superop3", "Permute",  "Phase",    "Trace"};
    ASSERT_EQ(report.kernel_teams.size(), names.size());
    for (std::size_t c = 0; c < names.size(); ++c) {
        const KernelTeamUse& use = report.kernel_teams[c];
        EXPECT_EQ(use.pass_class, names[c]);
        EXPECT_EQ(use.decisions, c == 0 ? 2u : 1u);
        EXPECT_EQ(use.packed, 1u);
        EXPECT_EQ(use.spread, c == 0 ? 1u : 0u);
        EXPECT_EQ(use.grain_fallbacks, c == 0 ? 1u : 0u);
        EXPECT_EQ(use.min_team, 1 + static_cast<int>(c) % 3);
        EXPECT_EQ(use.max_team, c == 0 ? wide : use.min_team);
        EXPECT_EQ(std::accumulate(use.histogram.begin(), use.histogram.end(), std::uint64_t{0}),
                  use.decisions);
    }
    // Under a grain the classes are not listed.
    const detail::ScopedDmTeam grain(9, {}, 0);
    grain.fill_report(report, 9);
    EXPECT_EQ(report.team_rule, TeamRule::Grain);
    EXPECT_TRUE(report.kernel_teams.empty());
}

TEST(V11321DmTeam, APinnedTeamServesEveryPass) {
    DmTeamModel model(DmTeamTable::from_costs(v11321::costs_with(1e3, 1e-9)), kRoom);
    model.set_run_choice({2, TeamLayout::Spread});
    DmTeamModel worker = model.worker_view();
    for (const DmClass cls : classes()) {
        EXPECT_EQ(model.team(work(cls, 5)), (TeamChoice{2, TeamLayout::Spread}));
        EXPECT_EQ(worker.team(work(cls, 5)), (TeamChoice{2, TeamLayout::Spread}));
    }
}

TEST(V11321DmTeam, EveryScopePutsBackWhatItFound) {
    const auto expect_in_force = [](DmTeamModel* model, std::size_t grain) {
        EXPECT_EQ(detail::t_dm_team_model, model);
        EXPECT_EQ(detail::t_dm_grain, grain);
    };
    expect_in_force(nullptr, 0);
    {
        const detail::ScopedDmTeam grained(7, {}, 0);
        EXPECT_EQ(grained.model(), nullptr);
        expect_in_force(nullptr, 7);
        {
            const detail::ScopedDmTeam modelled(0, v11321::costs_with(1e-9, 1e-9), kRoom);
            DmTeamModel* const model = modelled.model();
            ASSERT_NE(model, nullptr);
            expect_in_force(model, 0);
            {
                DmTeamModel trial = model->worker_view();
                const detail::ScopedDmTrialModel scope(trial);
                expect_in_force(&trial, 0);
                (void)detail::dm_team(work(DmClass::Ket1, 5));
            }
            expect_in_force(model, 0);
            ExecutionReport report;
            modelled.fill_report(report, 0);
            EXPECT_TRUE(report.kernel_teams.empty()) << "a trial's pass is in the run's report";
            {
                // A team of every thread, whatever the pass.
                const detail::ScopedDmForcedTeam forced;
                expect_in_force(nullptr, 1);
                EXPECT_EQ(fixed(static_cast<std::size_t>(available())), available());
            }
            expect_in_force(model, 0);
            {
                const detail::ScopedDmTeam inner(3, {}, 0);
                expect_in_force(nullptr, 3);
            }
            expect_in_force(model, 0);
        }
        expect_in_force(nullptr, 7);
    }
    expect_in_force(nullptr, 0);
}
