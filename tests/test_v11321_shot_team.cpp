// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - how many threads run a run's shots: the option, the memory
// policy, the cache rule, the split and what an automatic run falls back on.
//
// Every figure is derived from what hw:: reports and from the constants in
// types.hpp. Unless a test is about them, a request switches the cache rule
// and the time model off, so one rule at a time decides.

#include <gtest/gtest.h>

#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lindblad;
using detail::bytes_text;
using detail::ShotChunks;
using detail::ShotTeam;
using detail::ShotTeamRequest;

namespace {

constexpr const char* kEntryPoint = "V11321ShotTeam";
constexpr std::uint64_t kState = 100;  // bytes of one working state
constexpr std::uint64_t kHeld = 400;   // bytes the run holds with one of them

int available() { return static_cast<int>(hw::available_threads()); }

// Far more chunks than threads.
ShotChunks many_chunks() { return detail::chunk_shots(100 * SHOT_CHUNK_TARGET); }

// A cap under which exactly `states` working states fit, the run's own included.
std::uint64_t cap_for(int states) {
    return kHeld + static_cast<std::uint64_t>(states - 1) * kState;
}

ShotTeamRequest request(int max_parallel_shots, ShotMemory memory = ShotMemory::Shrink) {
    ShotTeamRequest r;
    r.entry_point = kEntryPoint;
    r.max_parallel_shots = max_parallel_shots;
    r.memory = memory;
    r.cap_bytes = std::numeric_limits<std::uint64_t>::max();
    r.held_bytes = kHeld;
    r.per_thread_bytes = kState;
    r.cache_rule = false;
    r.modelled = false;
    // Every thread's worth of work many times over.
    r.work_per_shot = std::size_t{1} << 30;
    return r;
}

int threads_of(const ShotTeamRequest& r, const ShotChunks& chunks = many_chunks()) {
    return detail::shot_team(r, chunks).threads;
}

std::string refusal(const ShotTeamRequest& r, const ShotChunks& chunks = many_chunks()) {
    const auto error =
        v11311::thrown<InvalidArgument>([&] { (void)detail::shot_team(r, chunks); });
    if (!error) return {};
    EXPECT_EQ(error->entry_point(), kEntryPoint);
    return error->what();
}

void expect_names(const std::string& message, const std::vector<std::string>& needles) {
    for (const std::string& needle : needles)
        EXPECT_TRUE(v11311::contains(message, needle)) << "[" << needle << "] in " << message;
}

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

// The states of `bytes` each that the machine's L3 domains keep resident: in
// each one, the share of its cache an automatic team may fill, and no more
// than it has processors.
std::uint64_t resident_states(std::uint64_t bytes) {
    const std::uint64_t share = hw::llc_bytes() / bytes * SHOT_TEAM_CACHE_SHARE_PERCENT / 100;
    if (hw::llc_domains().empty())
        return share * std::max<std::uint64_t>(hw::llc_instances(), 1);
    std::uint64_t total = 0;
    for (const auto& domain : hw::llc_domains())
        total += std::min<std::uint64_t>(share, domain.size());
    return total;
}

int cached_team(std::uint64_t bytes) {
    return static_cast<int>(std::clamp<std::uint64_t>(
        resident_states(bytes), 1, static_cast<std::uint64_t>(available())));
}

// An automatic request under the cache rule for states of `bytes`.
ShotTeamRequest cached(std::uint64_t bytes, std::size_t min_states) {
    ShotTeamRequest r = request(0);
    r.cache_rule = true;
    r.per_thread_bytes = bytes;
    r.held_bytes = bytes;
    r.min_cached_states = min_states;
    return r;
}

}  // namespace

#define SKIP_BELOW_THREADS(n)                                                        \
    if (available() < (n))                                                           \
    GTEST_SKIP() << "needs " << (n) << " threads, " << available() << " available"
#define SKIP_WITHOUT_L3()                                                            \
    if (hw::llc_bytes() == 0) GTEST_SKIP() << "this machine reports no L3 size"

// =============================================================================
// What is asked for
// =============================================================================

TEST(V11321ShotTeam, TheOptionNamesTheTeam) {
    for (const int k : v11321::teams()) EXPECT_EQ(threads_of(request(k)), k);
    EXPECT_EQ(threads_of(request(0)), available());
    expect_names(refusal(request(-1)), {"max_parallel_shots", "-1"});
}

TEST(V11321ShotTeam, NeverMoreThreadsThanChunks) {
    SKIP_BELOW_THREADS(3);
    const ShotChunks two = detail::chunk_shots(2);
    ASSERT_EQ(two.count, 2);
    for (const int k : {0, 3}) {
        EXPECT_EQ(threads_of(request(k), two), 2) << "asked " << k;
        EXPECT_EQ(threads_of(request(k), detail::chunk_shots(1)), 1) << "asked " << k;
    }
}

TEST(V11321ShotTeam, ANamedTeamStaysWithinTheThreadLimit) {
    SKIP_BELOW_THREADS(3);
    EXPECT_EQ(threads_of(request(available() + 1)), available());
    const detail::ScopedThreadCap cap(2, kEntryPoint);  // max_parallel_threads = 2
    EXPECT_EQ(threads_of(request(3)), 2);
    EXPECT_EQ(threads_of(request(0)), 2);
}

TEST(V11321ShotTeam, SerialOnlyRunsOnOneThread) {
    for (const int k : {0, available()}) {
        ShotTeamRequest r = request(k);
        r.serial_only = true;
        EXPECT_EQ(threads_of(r), 1) << "asked " << k;
    }
}

TEST(V11321ShotTeam, InsideAParallelRegionTheTeamIsOne) {
    SKIP_BELOW_THREADS(2);
    const bool ran = inside_a_region([] {
        EXPECT_TRUE(detail::in_parallel_region());
        EXPECT_EQ(threads_of(request(0)), 1);
        EXPECT_EQ(threads_of(request(2)), 1);
        EXPECT_EQ(threads_of(request(1, ShotMemory::Exact)), 1);
        expect_names(refusal(request(2, ShotMemory::Exact)),
                     {"ShotMemory::Exact", "2 shot threads", "parallel region"});
        EXPECT_EQ(detail::automatic_team_limit(request(0), many_chunks()), 1);
    });
    if (!ran) GTEST_SKIP() << "the runtime gave the region one thread";
    EXPECT_FALSE(detail::in_parallel_region());
}

// =============================================================================
// The memory policy
// =============================================================================

TEST(V11321ShotTeam, ShrinkTakesTheThreadsThatFit) {
    SKIP_BELOW_THREADS(3);
    for (const int k : {0, available()}) {
        SCOPED_TRACE("asked " + std::to_string(k));
        ShotTeamRequest r = request(k);
        r.cap_bytes = cap_for(available());
        EXPECT_EQ(threads_of(r), available());
        r.cap_bytes = cap_for(2);
        EXPECT_EQ(threads_of(r), 2);
        r.cap_bytes = cap_for(2) - 1;
        EXPECT_EQ(threads_of(r), 1);
        r.cap_bytes = kHeld - 1;  // the run itself is over: nothing is left
        EXPECT_EQ(threads_of(r), 1);
    }
}

TEST(V11321ShotTeam, SerialIfShortTakesAllOrOne) {
    SKIP_BELOW_THREADS(3);
    for (const int k : {0, available()}) {
        SCOPED_TRACE("asked " + std::to_string(k));
        ShotTeamRequest r = request(k, ShotMemory::SerialIfShort);
        r.cap_bytes = cap_for(available());
        EXPECT_EQ(threads_of(r), available());
        for (const std::uint64_t cap : {cap_for(available()) - 1, cap_for(2), cap_for(1)}) {
            r.cap_bytes = cap;
            EXPECT_EQ(threads_of(r), 1) << "cap " << cap;
        }
    }
}

TEST(V11321ShotTeam, ExactIsHonouredOrRefused) {
    expect_names(refusal(request(0, ShotMemory::Exact)),
                 {"ShotMemory::Exact", "max_parallel_shots"});
    const int above = available() + 1;
    expect_names(refusal(request(above, ShotMemory::Exact)),
                 {std::to_string(above) + " shot threads",
                  "over the " + std::to_string(available())});

    SKIP_BELOW_THREADS(3);
    const int team = available();
    ShotTeamRequest r = request(team, ShotMemory::Exact);
    r.cap_bytes = cap_for(team);
    EXPECT_EQ(threads_of(r), team);
    for (const std::uint64_t cap : {cap_for(team) - 1, cap_for(2), cap_for(1)}) {
        r.cap_bytes = cap;
        expect_names(refusal(r), {std::to_string(team) + " shot threads",
                                  bytes_text(static_cast<std::uint64_t>(team - 1) * kState),
                                  bytes_text(kHeld), bytes_text(cap)});
    }
}

TEST(V11321ShotTeam, FixedShareSplitsTheRoom) {
    SKIP_BELOW_THREADS(3);
    const auto team = static_cast<std::uint64_t>(available());
    // A named team: each share holds at least one state, or it is refused.
    ShotTeamRequest named = request(available(), ShotMemory::FixedShare);
    named.cap_bytes = cap_for(available());
    ShotTeam t = detail::shot_team(named, many_chunks());
    EXPECT_EQ(t.threads, available());
    EXPECT_EQ(t.share_bytes, kState);
    named.cap_bytes = cap_for(3 * available());
    t = detail::shot_team(named, many_chunks());
    EXPECT_EQ(t.threads, available());
    EXPECT_EQ(t.share_bytes, 3 * kState);
    for (const std::uint64_t cap : {cap_for(available()) - 1, cap_for(2), cap_for(1)}) {
        named.cap_bytes = cap;
        const std::uint64_t left = cap - kHeld + kState;
        expect_names(refusal(named), {"ShotMemory::FixedShare", bytes_text(left),
                                      bytes_text(left / team), bytes_text(kState)});
    }

    // An automatic one takes fewer shares instead.
    ShotTeamRequest automatic = request(0, ShotMemory::FixedShare);
    automatic.cap_bytes = cap_for(available());
    EXPECT_EQ(threads_of(automatic), available());
    automatic.cap_bytes = cap_for(2);
    t = detail::shot_team(automatic, many_chunks());
    EXPECT_EQ(t.threads, 2);
    EXPECT_EQ(t.share_bytes, kState);
    automatic.cap_bytes = cap_for(2) - 1;
    t = detail::shot_team(automatic, many_chunks());
    EXPECT_EQ(t.threads, 1);
    EXPECT_EQ(t.share_bytes, 2 * kState - 1) << "one thread has the whole room and its state";
}

// =============================================================================
// The cache rule
// =============================================================================

TEST(V11321ShotTeam, TheCachesCapAnAutomaticTeam) {
    SKIP_WITHOUT_L3();
    SKIP_BELOW_THREADS(2);
    // States from a whole L3 down: the team is the cap while the machine has
    // that many threads, and one where fewer than two states stay resident.
    bool cut = false;
    for (std::uint64_t per_cache = 1; per_cache <= 64; ++per_cache) {
        const std::uint64_t bytes = hw::llc_bytes() / per_cache;
        SCOPED_TRACE(std::to_string(per_cache) + " states to a cache");
        const std::uint64_t resident = resident_states(bytes);
        EXPECT_EQ(threads_of(cached(bytes, 1)), cached_team(bytes));
        if (resident < 2) {
            EXPECT_EQ(threads_of(cached(bytes, 1)), 1);
        }
        cut |= resident >= 2 && resident < static_cast<std::uint64_t>(available());
        // The widest team the model could pick has the same cap.
        ShotTeamRequest chosen = cached(bytes, 1);
        chosen.modelled = true;
        chosen.chosen_team = std::numeric_limits<int>::max();
        EXPECT_EQ(threads_of(chosen), cached_team(bytes));
    }
    if (available() >= 4) {
        EXPECT_TRUE(cut) << "no size was cut to a team above one";
    }
}

TEST(V11321ShotTeam, WhatTheCacheRuleDoesNotCut) {
    SKIP_WITHOUT_L3();
    SKIP_BELOW_THREADS(2);
    const std::uint64_t large = 2 * static_cast<std::uint64_t>(hw::llc_bytes());
    EXPECT_EQ(threads_of(cached(large, 1)), 1);

    ShotTeamRequest named = cached(large, 0);
    named.max_parallel_shots = available();
    EXPECT_EQ(threads_of(named), available()) << "a named team";

    ShotTeamRequest compute_bound = cached(large, 0);
    compute_bound.cache_rule = false;
    EXPECT_EQ(threads_of(compute_bound), available()) << "cache_rule = false";

    EXPECT_EQ(threads_of(cached(0, std::numeric_limits<std::size_t>::max())), available())
        << "no state of its own per thread";
}

TEST(V11321ShotTeam, TheMarginOfCachedStates) {
    SKIP_WITHOUT_L3();
    SKIP_BELOW_THREADS(2);
    const std::uint64_t llc = hw::llc_bytes();
    // Fewer states to a cache than the default margin, and exactly that many.
    constexpr std::size_t kDefault = SHOT_TEAM_MIN_CACHED_STATES;
    const std::uint64_t large = llc / (kDefault - 1), fitting = llc / kDefault;
    ASSERT_EQ(llc / large, kDefault - 1);
    ASSERT_EQ(llc / fitting, kDefault);
    ASSERT_GE(cached_team(large), 2);

    for (const std::size_t margin : {std::size_t{0}, kDefault}) {
        EXPECT_EQ(threads_of(cached(large, margin)), 1) << "margin " << margin;
        EXPECT_EQ(threads_of(cached(fitting, margin)), cached_team(fitting))
            << "margin " << margin;
        EXPECT_FALSE(detail::states_fit_cache(large, margin));
        EXPECT_TRUE(detail::states_fit_cache(fitting, margin));
    }
    // A smaller margin admits the large state, a larger one refuses the other.
    EXPECT_EQ(threads_of(cached(large, kDefault - 1)), cached_team(large));
    EXPECT_EQ(threads_of(cached(large, 1)), cached_team(large));
    EXPECT_EQ(threads_of(cached(fitting, kDefault + 1)), 1);
    EXPECT_EQ(threads_of(cached(fitting, std::numeric_limits<std::size_t>::max())), 1);
}

// =============================================================================
// Too little work, chosen teams and splits
// =============================================================================

TEST(V11321ShotTeam, UnderTwoGrainsAnAutomaticRunIsSerial) {
    SKIP_BELOW_THREADS(2);
    const std::size_t grain = detail::parallel_grain();
    const ShotChunks two = detail::chunk_shots(2);
    ShotTeamRequest r = request(0);
    r.work_per_shot = grain;  // two grains in two shots
    EXPECT_EQ(threads_of(r, two), 2);
    r.work_per_shot = grain - 1;
    EXPECT_EQ(threads_of(r, two), 1);
    r.max_parallel_shots = 2;
    EXPECT_EQ(threads_of(r, two), 2) << "a named team does not weigh the work";

    // The model is not asked either: costs under which any team is free leave
    // no trace.
    const ThreadingCosts free_teams = v11321::costs_with(1e-15, 1e-9);
    r.max_parallel_shots = 0;
    r.modelled = true;
    r.costs = &free_teams;
    const ShotTeam serial = detail::shot_team(r, two);
    EXPECT_EQ(serial.threads, 1);
    EXPECT_FALSE(serial.from_costs);
    r.work_per_shot = grain;
    const ShotTeam sized = detail::shot_team(r, two);
    EXPECT_EQ(sized.threads, 2);
    EXPECT_TRUE(sized.from_costs);
}

TEST(V11321ShotTeam, AChosenTeamReplacesTheModels) {
    SKIP_BELOW_THREADS(3);
    // Costs under which no team pays: whatever is not one thread was chosen.
    const ThreadingCosts dear = v11321::costs_with(1e6, 1e-15);
    ShotTeamRequest r = request(0);
    r.modelled = true;
    r.costs = &dear;
    EXPECT_EQ(threads_of(r), 1);
    r.chosen_team = 2;
    const ShotTeam chosen = detail::shot_team(r, many_chunks());
    EXPECT_EQ(chosen.threads, 2);
    EXPECT_FALSE(chosen.from_costs);
    r.chosen_team = available() + 1;
    EXPECT_EQ(threads_of(r), available());
    r.max_parallel_shots = 3;
    r.chosen_team = 2;
    EXPECT_EQ(threads_of(r), 3) << "a named team stands";
}

TEST(V11321ShotTeam, ASplitGivesEachShotThreadATeam) {
    SKIP_WITHOUT_L3();
    SKIP_BELOW_THREADS(3);
    // States too large for a thread each.
    const std::uint64_t bytes = hw::llc_bytes();
    ShotTeamRequest r = cached(bytes, 0);
    r.split = {2, 2};
    const ShotTeam split = detail::shot_team(r, many_chunks());
    EXPECT_EQ(split.threads, 2);
    EXPECT_EQ(split.kernel_threads, 2);

    // Too little work for two threads leaves one, with no team of its own.
    ShotTeamRequest little = r;
    little.work_per_shot = detail::parallel_grain() - 1;
    const ShotTeam serial = detail::shot_team(little, detail::chunk_shots(2));
    EXPECT_EQ(serial.threads, 1);
    EXPECT_EQ(serial.kernel_threads, 1);

    // Shrink keeps the workers that fit, each with the shape's team.
    ShotTeamRequest shrink = r;
    shrink.split = {3, 2};
    shrink.cap_bytes = 2 * bytes;
    const ShotTeam fewer = detail::shot_team(shrink, many_chunks());
    EXPECT_EQ(fewer.threads, 2);
    EXPECT_EQ(fewer.kernel_threads, 2);
    shrink.cap_bytes = 2 * bytes - 1;
    const ShotTeam alone = detail::shot_team(shrink, many_chunks());
    EXPECT_EQ(alone.threads, 1);
    EXPECT_EQ(alone.kernel_threads, 1);

    // Exact holds the workers it names, or refuses.
    ShotTeamRequest exact = r;
    exact.memory = ShotMemory::Exact;
    exact.max_parallel_shots = 2;
    exact.cap_bytes = 2 * bytes;
    const ShotTeam held = detail::shot_team(exact, many_chunks());
    EXPECT_EQ(held.threads, 2);
    EXPECT_EQ(held.kernel_threads, 2);
    exact.cap_bytes = 2 * bytes - 1;
    expect_names(refusal(exact), {"2 shot threads", bytes_text(bytes)});

    // More shot threads than the shape has groups for run one thread each.
    ShotTeamRequest wider = r;
    wider.max_parallel_shots = 3;
    const ShotTeam plain = detail::shot_team(wider, many_chunks());
    EXPECT_EQ(plain.threads, 3);
    EXPECT_EQ(plain.kernel_threads, 1);
}

TEST(V11321ShotTeam, TheWidestAutomaticTeam) {
    SKIP_BELOW_THREADS(3);
    const auto limit = [](const ShotTeamRequest& r, const ShotChunks& chunks = many_chunks()) {
        return detail::automatic_team_limit(r, chunks);
    };
    EXPECT_EQ(limit(request(0)), available());
    EXPECT_EQ(limit(request(0), detail::chunk_shots(2)), 2);
    EXPECT_EQ(limit(request(0), detail::chunk_shots(1)), 1);
    ShotTeamRequest r = request(0);
    r.serial_only = true;
    EXPECT_EQ(limit(r), 1);
    r = request(0);
    r.cap_bytes = cap_for(2);
    EXPECT_EQ(limit(r), 2);
    r.cap_bytes = kHeld - 1;
    EXPECT_EQ(limit(r), 1);
    r = request(0);
    r.work_per_shot = detail::parallel_grain() - 1;
    EXPECT_EQ(limit(r, detail::chunk_shots(2)), 1);
    if (hw::llc_bytes() == 0) return;
    const std::uint64_t bytes = hw::llc_bytes() / 4;
    EXPECT_EQ(limit(cached(bytes, 1)), cached_team(bytes));
    EXPECT_EQ(limit(cached(bytes, 5)), 1);
}

// =============================================================================
// Reports and the counting fraction
// =============================================================================

TEST(V11321ShotTeam, TheReportCarriesOnlyCostsThatDecided) {
    const ThreadingCosts costs = v11321::costs_with(1e-6, 1e-9);
    for (const bool set : {false, true}) {
        for (const bool decided : {false, true}) {
            SCOPED_TRACE(std::string(set ? "costs set" : "no costs") +
                         (decided ? ", they sized the team" : ""));
            ShotTeam team;
            team.threads = 3;
            team.from_costs = decided;
            ExecutionReport report;
            detail::report_shot_team(report, team, set ? costs : ThreadingCosts{}, 2, 4);
            EXPECT_EQ(report.shot_threads, 2);
            EXPECT_EQ(report.threads_per_shot, 4);
            ASSERT_EQ(report.threading_costs.has_value(), set && decided);
            if (set && decided) {
                EXPECT_EQ(report.threading_costs->region_seconds, costs.region_seconds);
            }
        }
    }
}

TEST(V11321ShotTeam, TheCountingFractionIsChecked) {
    using limits = std::numeric_limits<double>;
    for (const double fraction : {0.0, limits::min(), SHOT_COUNTING_DISTINCT_FRACTION, 1.0})
        EXPECT_NO_THROW(detail::check_shot_counting(kEntryPoint, fraction)) << fraction;
    for (const double fraction : {-limits::min(), -0.5, 1.0 + limits::epsilon(), 2.0,
                                  limits::quiet_NaN(), limits::infinity(),
                                  -limits::infinity()}) {
        SCOPED_TRACE(std::to_string(fraction));
        const auto error = v11311::thrown<InvalidArgument>(
            [&] { detail::check_shot_counting(kEntryPoint, fraction); });
        if (!error) continue;
        EXPECT_EQ(error->entry_point(), kEntryPoint);
        v11311::expect_message(*error, {"shot_counting_distinct_fraction"});
    }
    // 0 means the default: the edge of a chunk that goes under strings is there.
    constexpr int kShots = 1000;
    const auto edge = static_cast<std::size_t>(SHOT_COUNTING_DISTINCT_FRACTION * kShots);
    const detail::OrderedCounts counts(kEntryPoint, 1, 5, ShotCounting::Auto, 0.0);
    detail::ShotCounts chunk(5);
    EXPECT_FALSE(counts.end_chunk(chunk, kShots, edge, true));
    EXPECT_TRUE(counts.end_chunk(chunk, kShots, edge + 1, true));
}
