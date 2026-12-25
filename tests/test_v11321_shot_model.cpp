// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the shot team of least modelled time.
//
// The model is arithmetic over ThreadingCosts, so it is tested on made-up
// costs whose best team is known: one parallel region at a fixed price, and
// work that t threads finish in 1/t of the time. What is measured on the
// machine is only checked for being a usable figure.

#include <gtest/gtest.h>

#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/shot_model.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace lindblad;
using detail::ShotChunks;
using detail::ShotModelInput;
using detail::ShotTeam;
using detail::ShotTeamRequest;

namespace {

constexpr int kWidest = 12;           // the largest team the made-up machine has
constexpr double kPass = 1e-9;        // seconds per amplitude on one thread
constexpr double kFreeRegion = 1e-15;  // seconds, next to nothing

// Costs of a machine of kWidest threads, whatever this one has.
ThreadingCosts made_up(double region_seconds) {
    ThreadingCosts c;
    for (int t = 1; t <= kWidest; ++t) {
        c.team_sizes.push_back(t);
        c.region_seconds.push_back(region_seconds);
        c.in_cache.streaming.push_back(kPass / t);
    }
    return c;
}

// One-shot chunks, a thousand for each thread of the widest team: that team
// alone divides them into the fewest rounds, so with a free region it is the
// only best one.
ShotChunks even_chunks(int widest) { return {1000 * widest, 1, 1000 * widest}; }

ShotModelInput input(std::uint64_t work_per_shot = 1000) {
    ShotModelInput in;
    in.work_per_shot = work_per_shot;
    in.chunks = even_chunks(kWidest);
    in.max_team = kWidest;
    return in;
}

// The run's work on one thread, in seconds.
double one_thread_seconds(const ShotModelInput& in) {
    return static_cast<double>(in.work_per_shot) * in.chunks.shots * kPass;
}

}  // namespace

// =============================================================================
// best_shot_team
// =============================================================================

TEST(V11321ShotModel, ARegionDearerThanTheWorkGivesOneThread) {
    const ShotModelInput in = input();
    EXPECT_EQ(detail::best_shot_team(made_up(2.0 * one_thread_seconds(in)), 0.0, {}, in), 1);
    // The figure for a region after a pause is the one that counts where the
    // costs hold it, whatever a warm one costs.
    ThreadingCosts cold = made_up(kFreeRegion);
    EXPECT_EQ(detail::best_shot_team(cold, 0.0, {}, in), kWidest);
    cold.cold_region_seconds.assign(kWidest, 2.0 * one_thread_seconds(in));
    EXPECT_EQ(detail::best_shot_team(cold, 0.0, {}, in), 1);
}

TEST(V11321ShotModel, ANearlyFreeRegionGivesTheWidestTeam) {
    ShotModelInput in = input();
    EXPECT_EQ(detail::best_shot_team(made_up(kFreeRegion), 0.0, {}, in), kWidest);
    // The widest the run may use, not the machine's.
    in.chunks = even_chunks(5);
    in.max_team = 5;
    EXPECT_EQ(detail::best_shot_team(made_up(kFreeRegion), 0.0, {}, in), 5);
    in.max_team = 1;
    EXPECT_EQ(detail::best_shot_team(made_up(kFreeRegion), 0.0, {}, in), 1);
}

TEST(V11321ShotModel, ThreadsThatIdleInTheLastRoundAreNotTaken) {
    // Four chunks keep four threads busy. Each further thread adds a little to
    // the region and takes nothing off the one round there is.
    ShotModelInput in = input();
    in.chunks = {4, 1, 4};
    ThreadingCosts costs = made_up(0.0);
    for (int t = 1; t <= kWidest; ++t)
        costs.region_seconds[static_cast<std::size_t>(t - 1)] =
            1e-3 * t * one_thread_seconds(in);
    EXPECT_EQ(detail::best_shot_team(costs, 0.0, {}, in), 4);
}

TEST(V11321ShotModel, AMergeThatGrowsWithTheKeysLowersTheTeam) {
    ShotModelInput in = input();
    in.chunks = {kWidest * 4096, 4096, kWidest};
    // A key is priced so that two to a chunk are nothing beside the work, and
    // one to a shot costs twice what a team could save.
    const double per_key = 2.0 * one_thread_seconds(in) / in.chunks.shots;
    in.key_bits = 1;
    EXPECT_EQ(detail::best_shot_team(made_up(kFreeRegion), per_key, {}, in), kWidest);
    // A chunk of 4096 shots holds at most 4096 keys, however wide the
    // register, and as many when the width is not known.
    for (const int bits : {12, 30, 200, 0}) {
        in.key_bits = bits;
        EXPECT_EQ(detail::best_shot_team(made_up(kFreeRegion), per_key, {}, in), 1)
            << bits << " key bits";
        EXPECT_EQ(detail::best_shot_team(made_up(kFreeRegion), 0.0, {}, in), kWidest)
            << bits << " key bits, a free merge";
    }
}

TEST(V11321ShotModel, MeasuredGainsPriceTrajectoriesOnly) {
    // Threads that gain nothing on independent work: a team never pays for
    // shots that evolve a state each. Shots drawn from a held distribution
    // read the streaming figures, under which it does.
    const std::vector<double> no_gain(kWidest, 1.0);
    ShotModelInput in = input();
    EXPECT_EQ(detail::best_shot_team(made_up(kFreeRegion), 0.0, no_gain, in), 1);
    in.sampling = true;
    EXPECT_EQ(detail::best_shot_team(made_up(kFreeRegion), 0.0, no_gain, in), kWidest);
}

TEST(V11321ShotModel, MissingFiguresLeaveTheCallersRule) {
    const ShotModelInput in = input();
    const ThreadingCosts whole = made_up(kFreeRegion);
    ThreadingCosts no_region = whole, no_pass = whole, no_single = whole;
    no_region.region_seconds.clear();
    no_pass.in_cache.streaming.clear();
    no_single.team_sizes.front() = 2;
    for (const ThreadingCosts& costs : {ThreadingCosts{}, no_region, no_pass, no_single})
        EXPECT_EQ(detail::best_shot_team(costs, 0.0, {}, in), 0);

    // The run then takes the grain rule's team: with work for every thread,
    // all of them.
    ShotTeamRequest r;
    r.entry_point = "V11321ShotModel";
    r.cap_bytes = std::numeric_limits<std::uint64_t>::max();
    r.cache_rule = false;
    r.work_per_shot = std::size_t{1} << 30;
    r.costs = &no_pass;
    const ShotTeam team = detail::shot_team(r, detail::chunk_shots(100 * SHOT_CHUNK_TARGET));
    EXPECT_EQ(team.threads, static_cast<int>(hw::available_threads()));
    EXPECT_FALSE(team.from_costs);
}

// =============================================================================
// modelled_shot_team
// =============================================================================

TEST(V11321ShotModel, PinnedCostsAloneDecide) {
    // The whole run is worth under a picosecond, so any time this machine
    // takes to merge a key would be dearer than a team saves: the widest team
    // comes out only if the merge is free.
    ThreadingCosts tiny = made_up(0.0);
    ShotModelInput in = input(1);
    for (double& seconds : tiny.in_cache.streaming) seconds *= 1e-8;
    EXPECT_EQ(detail::modelled_shot_team(in, &tiny), kWidest);
    EXPECT_EQ(detail::best_shot_team(tiny, detail::merge_seconds_per_key(), {}, in), 1);

    // And a region this machine would find cheap is as dear as the costs say.
    const ShotModelInput work = input();
    const ThreadingCosts dear = made_up(2.0 * one_thread_seconds(work));
    EXPECT_EQ(detail::modelled_shot_team(work, &dear), 1);
}

TEST(V11321ShotModel, MeasuredCostsGiveATeamWithinTheLimit) {
    ShotModelInput in = input();
    in.max_team = static_cast<int>(hw::available_threads());
    in.chunks = even_chunks(in.max_team);
    const ThreadingCosts unset;
    for (const ThreadingCosts* costs : {static_cast<const ThreadingCosts*>(nullptr), &unset}) {
        const int team = detail::modelled_shot_team(in, costs);
        EXPECT_GE(team, 1);
        EXPECT_LE(team, in.max_team);
    }
    in.max_team = 1;
    EXPECT_EQ(detail::modelled_shot_team(in, nullptr), 1);
}

TEST(V11321ShotModel, ASamplingTeamStaysOnOneCachesCores) {
    const int available = static_cast<int>(hw::available_threads());
    if (hw::smt_width() == 0) GTEST_SKIP() << "the topology is not known";
    const int cores = static_cast<int>(hw::threads_per_llc() / hw::smt_width());
    if (cores == 0) GTEST_SKIP() << "no whole core to an L3 instance here";
    if (cores >= available)
        GTEST_SKIP() << "every thread available has a core on one L3 instance";
    const ThreadingCosts costs = v11321::costs_with(kFreeRegion, kPass);
    ShotTeamRequest r;
    r.entry_point = "V11321ShotModel";
    r.cap_bytes = std::numeric_limits<std::uint64_t>::max();
    r.cache_rule = false;
    r.work_per_shot = std::size_t{1} << 30;
    r.costs = &costs;
    EXPECT_EQ(detail::shot_team(r, even_chunks(available)).threads, available);
    r.sampling = true;
    const ShotTeam sampling = detail::shot_team(r, even_chunks(cores));
    EXPECT_EQ(sampling.threads, cores);
    EXPECT_TRUE(sampling.from_costs);
    r.max_parallel_shots = available;
    EXPECT_EQ(detail::shot_team(r, even_chunks(available)).threads, available)
        << "a named team is not held to them";
}

// =============================================================================
// What is measured
// =============================================================================

TEST(V11321ShotModel, TeamSpeedupsStartAtOne) {
    const std::vector<int> sizes = detail::threading_team_sizes();
    ASSERT_EQ(sizes.front(), 1);
    const std::vector<double> gains = detail::team_speedups(sizes);
#ifdef _OPENMP
    ASSERT_EQ(gains.size(), sizes.size());
    EXPECT_DOUBLE_EQ(gains.front(), 1.0);
    for (std::size_t i = 0; i < gains.size(); ++i) {
        EXPECT_TRUE(is_finite_strict(gains[i])) << "team of " << sizes[i];
        EXPECT_GT(gains[i], 0.0) << "team of " << sizes[i];
    }
#else
    EXPECT_TRUE(gains.empty());
#endif
}

TEST(V11321ShotModel, TheMergeTimeIsMeasuredOnce) {
    const double seconds = detail::merge_seconds_per_key();
    EXPECT_TRUE(is_finite_strict(seconds));
    EXPECT_GT(seconds, 0.0);
    EXPECT_EQ(detail::merge_seconds_per_key(), seconds);
}
