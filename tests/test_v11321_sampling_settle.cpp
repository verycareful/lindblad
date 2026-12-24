// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the walk that finds the team a finished state is sampled on
// (SamplingSearch, sampling_settle.hpp).
//
// The search reads no clock: every time here is handed in. What its use by the
// simulators does is in test_v11321_sampling_runs.cpp.

#include <gtest/gtest.h>

#include "lindblad/detail/sampling_settle.hpp"
#include "lindblad/detail/team_settle.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad::detail;

namespace {

using Clock = SamplingSearch::Clock;
using Table = std::map<int, double>;

constexpr std::chrono::milliseconds kSpin(200);
const Clock::time_point kNow{std::chrono::hours(1)};
// One run that is a round of its own.
constexpr double kRound = SAMPLING_ROUND_SECONDS;

struct Walk {
    int winner = -1;
    std::vector<int> visited;       // the team of each step
    std::vector<int> runs;          // how many runs each step took
};

// Walks a search in which a run on team t takes cost(t, runs of this step so
// far) seconds; winner -1 when it did not end.
Walk walk(const std::vector<int>& sizes, std::size_t start,
          const std::function<double(int, int)>& cost, bool held = false) {
    SamplingSearch search(sizes, start, held);
    Walk out;
    for (int i = 0; i < 100000; ++i) {
        if (out.visited.size() == search.step()) {
            out.visited.push_back(search.team());
            out.runs.push_back(0);
        }
        const double seconds = cost(search.team(), out.runs.back()++);
        if (const auto winner = search.count(seconds, kNow, kSpin)) {
            out.winner = *winner;
            return out;
        }
    }
    return out;
}

Walk walk(std::size_t start, const Table& table, bool held = false) {
    std::vector<int> sizes;
    for (const auto& [team, seconds] : table) sizes.push_back(team);
    return walk(sizes, start, [&](int team, int) { return table.at(team); }, held);
}

// How many runs of `seconds` a step to a wider team leaves untimed: at least
// SAMPLING_WARM_RUNS, and until SETTLE_STRETCH has gone.
int warm_runs(double seconds) {
    int runs = 0;
    double spent = 0.0;
    while (runs < SAMPLING_WARM_RUNS || spent < SETTLE_STRETCH) {
        spent += seconds;
        ++runs;
    }
    return runs;
}

using Teams = std::vector<int>;

}  // namespace

// =============================================================================
// The walk
// =============================================================================

TEST(V11321SamplingSearch, WalksDownFromTheStartAndThenUp) {
    // Level all the way: every size is weighed, none twice.
    const Walk w = walk(2, {{1, kRound}, {2, kRound}, {4, kRound}, {6, kRound}, {12, kRound}});
    EXPECT_EQ(w.visited, (Teams{4, 2, 1, 6, 12}));
    EXPECT_EQ(w.winner, 1) << "on a tie the smallest team";
}

TEST(V11321SamplingSearch, ClimbsToTheFastestTeamAndStopsPastIt) {
    const Walk w = walk(0, {{1, .123}, {2, .109}, {4, .090}, {6, .098}, {12, .183}, {24, .200}});
    EXPECT_EQ(w.winner, 4);
    EXPECT_EQ(w.visited, (Teams{1, 2, 4, 6, 12})) << "24 threads are not tried";
}

TEST(V11321SamplingSearch, LeavesADirectionAtASlowerSizeAndTakesTheOther) {
    const Walk w = walk(3, {{1, .57}, {2, .38}, {4, .29}, {6, .257}, {12, .240}, {24, .290}});
    EXPECT_EQ(w.winner, 12);
    EXPECT_EQ(w.visited, (Teams{6, 4, 12, 24}));
}

TEST(V11321SamplingSearch, StepsOverASmallRise) {
    // Slower by less than SAMPLING_STOP_RATIO is no reason to stop.
    const Walk w = walk(3, {{1, .150}, {2, .176}, {4, .170}, {6, .165}, {12, .256}});
    EXPECT_EQ(w.winner, 1);
    EXPECT_EQ(w.visited, (Teams{6, 4, 2, 1, 12}));
    // By more, it is: the faster size beyond it is not reached.
    EXPECT_EQ(walk(3, {{1, .150}, {2, .176}, {4, .190}, {6, .165}, {12, .256}}).visited,
              (Teams{6, 4, 12}));
}

TEST(V11321SamplingSearch, StartsAtEitherEnd) {
    EXPECT_EQ(walk(4, {{1, .9}, {2, .8}, {4, .7}, {6, .6}, {12, .4}}).winner, 12);
    EXPECT_EQ(walk(4, {{1, .1}, {2, .2}, {4, .4}, {6, .6}, {12, 1.2}}).winner, 1);
    EXPECT_EQ(walk(0, {{1, .9}, {2, .5}, {4, .3}}).winner, 4);
}

TEST(V11321SamplingSearch, OneSizeEndsAfterItsRounds) {
    const Walk w = walk(0, {{1, kRound}});
    EXPECT_EQ(w.winner, 1);
    EXPECT_EQ(w.runs, Teams{SETTLE_ROUNDS});
}

TEST(V11321SamplingSearch, OneThreadIsTriedWhereItsRunIsShort) {
    // One thread at perfect scaling from the fastest team takes 6 times .5 ms,
    // under SAMPLING_ONE_THREAD_SECONDS, and four threads do not hide it.
    const Walk quick = walk(3, {{1, .3e-3}, {2, .9e-3}, {4, .9e-3}, {6, .5e-3}, {12, 1e-3}});
    EXPECT_EQ(quick.winner, 1);
    EXPECT_EQ(quick.visited, (Teams{6, 4, 1, 12}));
    // The same ten times slower would take 30 ms: not tried.
    const Walk slow = walk(3, {{1, 3e-3}, {2, 9e-3}, {4, 9e-3}, {6, 5e-3}, {12, 10e-3}});
    EXPECT_EQ(slow.winner, 6);
    EXPECT_EQ(slow.visited, (Teams{6, 4, 12}));
}

// =============================================================================
// Rounds
// =============================================================================

TEST(V11321SamplingSearch, ARoundIsWholeRunsUntilItsTimeHasGone) {
    const auto runs_of_first_size = [](double seconds) {
        return walk({2, 4}, 0, [=](int, int) { return seconds; }).runs.front();
    };
    EXPECT_EQ(runs_of_first_size(kRound), SETTLE_ROUNDS);
    EXPECT_EQ(runs_of_first_size(50.0 * kRound), SETTLE_ROUNDS);
    EXPECT_EQ(runs_of_first_size(kRound / 2.0), 2 * SETTLE_ROUNDS);
    EXPECT_EQ(runs_of_first_size(0.75 * kRound), 2 * SETTLE_ROUNDS);
}

TEST(V11321SamplingSearch, ARoundsFigureIsItsMeanRun) {
    // Four runs fill a round on four threads and six on two, whose runs take
    // three quarters as long in the mean: the longer round is the faster team's.
    const Walk w = walk({2, 4}, 1, [](int team, int run) {
        if (team == 4) return kRound / 4.0;
        return run % 2 == 0 ? kRound / 8.0 : kRound / 4.0;
    });
    EXPECT_EQ(w.winner, 2);
}

TEST(V11321SamplingSearch, AMuchSlowerSizeIsLeftAfterOneRound) {
    const double slow = 1.01 * SAMPLING_DROP_RATIO, bearable = 0.99 * SAMPLING_DROP_RATIO;
    // Long runs, so that one thread is not tried apart.
    EXPECT_EQ(walk(1, {{2, slow}, {4, 1.0}}).runs, (Teams{SETTLE_ROUNDS, 1}));
    EXPECT_EQ(walk(1, {{2, bearable}, {4, 1.0}}).runs, (Teams{SETTLE_ROUNDS, SETTLE_ROUNDS}));
}

TEST(V11321SamplingSearch, TheMedianRoundCounts) {
    // One round of three disturbed, on either team, decides nothing.
    for (const int disturbed : {2, 4}) {
        const Walk w = walk({2, 4}, 1, [=](int team, int run) {
            const double usual = team == 2 ? 1.0 : 1.05;
            return team == disturbed && run == 1 ? 1.4 * usual : usual;
        });
        EXPECT_EQ(w.winner, 2) << "disturbed " << disturbed;
    }
}

// =============================================================================
// What does not count
// =============================================================================

TEST(V11321SamplingSearch, AColdStartOnAWiderTeamDoesNotEndTheSearch) {
    // The first runs on a wider team are five times slower: they start its
    // threads. Counted, the first would have the size dropped.
    for (const double seconds : {1.0, SETTLE_STRETCH / 4.0}) {
        SCOPED_TRACE(seconds);
        const Walk w = walk({2, 4, 8}, 0, [=](int team, int run) {
            const double usual = seconds * 2.0 / team;
            return team > 2 && run < SAMPLING_WARM_RUNS ? 5.0 * usual : usual;
        });
        EXPECT_EQ(w.winner, 8);
        EXPECT_EQ(w.visited, (Teams{2, 4, 8}));
    }
}

TEST(V11321SamplingSearch, TheWarmUpLastsAFewRunsAndAStretch) {
    for (const double seconds : {kRound, SETTLE_STRETCH / 8.0}) {
        SCOPED_TRACE(seconds);
        const Walk w = walk({2, 4}, 0, [=](int, int) { return seconds; });
        ASSERT_EQ(w.runs.size(), 2u);
        EXPECT_EQ(w.runs[1], w.runs[0] + warm_runs(seconds));
    }
    // Fewer threads were awake already: nothing to warm.
    const Walk down = walk({2, 4}, 1, [](int, int) { return kRound; });
    EXPECT_EQ(down.runs, (Teams{SETTLE_ROUNDS, SETTLE_ROUNDS}));
}

TEST(V11321SamplingSearch, AStepDownWaitsForTheWiderTeamsWorkers) {
    SamplingSearch search({2, 4}, 1, false);
    EXPECT_TRUE(search.counts(kNow)) << "nothing ran before";
    for (int i = 0; i < SETTLE_ROUNDS; ++i) EXPECT_FALSE(search.count(1.0, kNow, kSpin));
    ASSERT_EQ(search.team(), 2);
    EXPECT_FALSE(search.counts(kNow));
    EXPECT_FALSE(search.counts(kNow + kSpin - std::chrono::nanoseconds(1)));
    EXPECT_TRUE(search.counts(kNow + kSpin));
}

TEST(V11321SamplingSearch, AStepUpWaitsForNobody) {
    SamplingSearch search({2, 4}, 0, false);
    for (int i = 0; i < SETTLE_ROUNDS; ++i) EXPECT_FALSE(search.count(1.0, kNow, kSpin));
    ASSERT_EQ(search.team(), 4);
    EXPECT_TRUE(search.counts(kNow));
    search.count_from(kNow + kSpin);
    EXPECT_FALSE(search.counts(kNow)) << "the caller can hold it off too";
}

TEST(V11321SamplingSearch, StepsAndTimeAreCounted) {
    SamplingSearch search({1, 2, 4}, 2, false);
    EXPECT_EQ(search.candidates(), 3u);
    EXPECT_EQ(search.step(), 0u);
    search.spend(0.5);
    search.spend(0.25);
    EXPECT_EQ(search.spent_seconds(), 0.75);
    EXPECT_EQ(search.team(), 4) << "a run that does not count moves nothing";
    for (int i = 0; i < SETTLE_ROUNDS; ++i) (void)search.count(1.0, kNow, kSpin);
    EXPECT_EQ(search.step(), 1u);
    EXPECT_EQ(search.spent_seconds(), 0.75) << "count() leaves the spending to spend()";
}

// =============================================================================
// Weighed again
// =============================================================================

TEST(V11321SamplingSearch, AHeldTeamLeavesOnlyForOneClearOfIt) {
    // Two threads a hundredth faster, the rounds of both spread by more.
    const auto overlapping = [](int team, int run) {
        return (team == 4 ? 1.0 : 0.99) + 0.02 * (run % 3);
    };
    EXPECT_EQ(walk({2, 4}, 1, overlapping, true).winner, 4);
    EXPECT_EQ(walk({2, 4}, 1, overlapping, false).winner, 2);
    const auto clear = [](int team, int run) {
        return (team == 4 ? 1.0 : 0.9) + 0.02 * (run % 3);
    };
    EXPECT_EQ(walk({2, 4}, 1, clear, true).winner, 2);
    EXPECT_EQ(walk({2, 4}, 0, clear, true).winner, 2);
    // Only the team the search began on is held.
    EXPECT_EQ(walk({2, 4}, 0, [](int team, int run) {
                  return (team == 2 ? 1.0 : 0.99) + 0.02 * (run % 3);
              }, true).winner, 2);
}
