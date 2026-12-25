// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - when a placed team gives way to other work (detail/placement.hpp):
// the rules, on made-up times, and the domain a calling thread starts on. With
// other work on the processors: test_v11321_busy_machine.cpp.

#include <gtest/gtest.h>

#include "lindblad/detail/placement.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_placement.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

using namespace lindblad;
using detail::BLOCKED_SHARE;
using detail::BLOCKED_WINDOW_SECONDS;
using detail::BlockedWatch;
using detail::GiveWay;
using detail::GRACE_SECONDS;
using detail::REBIND_MAX_SECONDS;
using detail::REBIND_SECONDS;
using Step = detail::GiveWay::Step;

namespace {

// The totals of a thread that runs and waits, as the kernel would report them.
struct Spent {
    double ran = 3.0;  // a thread is judged on what it adds, not on its past
    double waited = 1.0;
    // `seconds` more, `share` of them waiting.
    void add(double seconds, double share) {
        ran += seconds * (1.0 - share);
        waited += seconds * share;
    }
};

// A watch past its grace, its window just opened.
BlockedWatch judging(Spent& spent) {
    BlockedWatch watch;
    watch.restart(3, spent.ran, spent.waited);
    spent.add(2 * GRACE_SECONDS, 0.0);
    EXPECT_FALSE(watch.look(spent.ran, spent.waited));
    return watch;
}

}  // namespace

// =============================================================================
// BlockedWatch - when a thread counts as blocked
// =============================================================================

TEST(V11321BlockedWatch, AQuarterOfAWindowSpentWaitingIsBlocked) {
    const struct {
        double share;
        bool blocked;
    } cases[] = {{0.0, false},
                 {BLOCKED_SHARE * 0.9, false},
                 {BLOCKED_SHARE * 1.1, true},
                 {0.5, true},
                 {1.0, true}};
    for (const auto& c : cases) {
        SCOPED_TRACE("waiting " + std::to_string(c.share) + " of the time");
        Spent spent;
        BlockedWatch watch = judging(spent);
        // Not before the window is full, however long it waited.
        spent.add(0.9 * BLOCKED_WINDOW_SECONDS, c.share);
        EXPECT_FALSE(watch.look(spent.ran, spent.waited));
        spent.add(0.2 * BLOCKED_WINDOW_SECONDS, c.share);
        EXPECT_EQ(watch.look(spent.ran, spent.waited), c.blocked);
    }
}

TEST(V11321BlockedWatch, EachWindowIsJudgedAlone) {
    Spent spent;
    BlockedWatch watch = judging(spent);
    // A short interruption by a system task, and running before and after it.
    spent.add(0.2 * BLOCKED_SHARE * BLOCKED_WINDOW_SECONDS, 1.0);
    spent.add(1.1 * BLOCKED_WINDOW_SECONDS, 0.0);
    EXPECT_FALSE(watch.look(spent.ran, spent.waited));
    EXPECT_EQ(watch.ran_from(), spent.ran) << "the next window begins here";
    EXPECT_EQ(watch.waited_from(), spent.waited);
    spent.add(1.1 * BLOCKED_WINDOW_SECONDS, 0.5);
    EXPECT_TRUE(watch.look(spent.ran, spent.waited));
    // Blocked once, it is not blocked for ever.
    spent.add(1.1 * BLOCKED_WINDOW_SECONDS, 0.0);
    EXPECT_FALSE(watch.look(spent.ran, spent.waited));
    // Time asleep between calls adds to neither figure and closes no window.
    for (int i = 0; i < 1000; ++i) EXPECT_FALSE(watch.look(spent.ran, spent.waited));
    EXPECT_EQ(watch.ran_from(), spent.ran);
}

TEST(V11321BlockedWatch, NothingIsJudgedInTheGrace) {
    for (const double grace : {GRACE_SECONDS, 10 * GRACE_SECONDS}) {
        SCOPED_TRACE("a grace of " + std::to_string(grace) + " s");
        Spent spent;
        BlockedWatch watch;
        watch.restart(3, spent.ran, spent.waited);
        EXPECT_EQ(watch.cpu(), 3);
        // Up to the grace, and the look that ends it.
        for (int i = 0; i < 12; ++i) {
            spent.add(0.1 * grace, 0.9);
            ASSERT_FALSE(watch.look(spent.ran, spent.waited, grace)) << "look " << i;
            if (watch.ran_from() == spent.ran) break;
            ASSERT_LT(i, 10) << "the grace never ends";
        }
        // Then a window is judged as any other, whatever the grace was.
        spent.add(1.1 * BLOCKED_WINDOW_SECONDS, 0.9);
        EXPECT_TRUE(watch.look(spent.ran, spent.waited, grace));
        // Another processor, another grace.
        watch.restart(5, spent.ran, spent.waited);
        EXPECT_EQ(watch.cpu(), 5);
        spent.add(0.5 * grace, 1.0);
        EXPECT_FALSE(watch.look(spent.ran, spent.waited, grace));
        spent.add(0.6 * grace, 1.0);
        EXPECT_FALSE(watch.look(spent.ran, spent.waited, grace));
    }
}

TEST(V11321BlockedWatch, ACountGoesOnFromLookToLookOnOneProcessor) {
    BlockedWatch watch;
    EXPECT_FALSE(watch.goes_on(3, 8)) << "its first look";
    watch.restart(3, 0.0, 0.0);
    EXPECT_TRUE(watch.goes_on(3, 9));
    EXPECT_TRUE(watch.goes_on(3, 10));
    EXPECT_FALSE(watch.goes_on(4, 11)) << "on another processor";
    watch.restart(4, 0.0, 0.0);
    EXPECT_TRUE(watch.goes_on(4, 12));
    EXPECT_FALSE(watch.goes_on(4, 14)) << "it was not in the team that took look 13";
    EXPECT_TRUE(watch.goes_on(4, 15));
    EXPECT_FALSE(watch.goes_on(4, 15)) << "the same look twice";
}

// =============================================================================
// GiveWay - where a blocked team goes, and when it comes back
// =============================================================================

namespace {

constexpr double kStart = 100.0;  // any time of the clock
constexpr double kMoment = REBIND_SECONDS / 100;
constexpr double kNever = 1e9;

}  // namespace

TEST(V11321GiveWay, ATeamThatCanMoveMovesAndAnotherIsReleased) {
    GiveWay moves, stays;
    EXPECT_FALSE(moves.released());
    EXPECT_FALSE(moves.back(kNever)) << "nothing to come back from";
    EXPECT_EQ(moves.blocked(kStart, true, false), Step::Move);
    EXPECT_FALSE(moves.released());
    EXPECT_EQ(stays.blocked(kStart, false, false), Step::Release);
    EXPECT_TRUE(stays.released());
}

TEST(V11321GiveWay, ATeamThatHasJustMovedIsReleased) {
    GiveWay way;
    ASSERT_EQ(way.blocked(kStart, true, false), Step::Move);
    EXPECT_EQ(way.blocked(kStart + REBIND_SECONDS - kMoment, true, false), Step::Release);
    GiveWay later;
    ASSERT_EQ(later.blocked(kStart, true, false), Step::Move);
    EXPECT_EQ(later.blocked(kStart + REBIND_SECONDS, true, false), Step::Move);
}

TEST(V11321GiveWay, AMoveBetweenEqualsIsForGood) {
    GiveWay equals;
    ASSERT_EQ(equals.blocked(kStart, true, false), Step::Move);
    EXPECT_FALSE(equals.back(kNever));
    // Away from the faster domain it goes back, once the wait is over.
    GiveWay slower;
    ASSERT_EQ(slower.blocked(kStart, true, true), Step::Move);
    EXPECT_FALSE(slower.back(kStart + REBIND_SECONDS - kMoment));
    EXPECT_TRUE(slower.back(kStart + REBIND_SECONDS));
    EXPECT_FALSE(slower.back(kNever)) << "it is back";
}

TEST(V11321GiveWay, BlockedInBothDomainsItWaitsWhatItWaitedForTheFirst) {
    GiveWay way;
    ASSERT_EQ(way.blocked(kStart, true, true), Step::Move);
    // Even long after the move: away from its own domain it does not move on.
    const double again = kStart + 0.5 * REBIND_SECONDS;
    EXPECT_EQ(way.blocked(again, true, true), Step::Release);
    EXPECT_TRUE(way.released());
    EXPECT_FALSE(way.back(again + REBIND_SECONDS - kMoment));
    EXPECT_TRUE(way.back(again + REBIND_SECONDS));
    EXPECT_FALSE(way.released());
    GiveWay settled;
    ASSERT_EQ(settled.blocked(kStart, true, true), Step::Move);
    EXPECT_EQ(settled.blocked(kStart + 10 * REBIND_SECONDS, true, true), Step::Release);
    // The wait is that of the domain it left: only being blocked there doubles it.
    GiveWay twice;
    double now = kStart;
    ASSERT_EQ(twice.blocked(now, true, true), Step::Move);
    ASSERT_TRUE(twice.back(now += REBIND_SECONDS));
    ASSERT_EQ(twice.blocked(now += kMoment, true, true), Step::Move);
    ASSERT_EQ(twice.blocked(now += kMoment, true, true), Step::Release);
    EXPECT_FALSE(twice.back(now + 2 * REBIND_SECONDS - kMoment));
    EXPECT_TRUE(twice.back(now + 2 * REBIND_SECONDS));
}

TEST(V11321GiveWay, EachWaitIsTwiceTheLastUntilAStayLasts) {
    GiveWay way;
    double now = kStart, wait = REBIND_SECONDS;
    const auto waits = [&](double expected) {
        ASSERT_EQ(way.blocked(now, false, false), Step::Release);
        EXPECT_FALSE(way.back(now + expected - kMoment)) << "after " << expected;
        now += expected;
        ASSERT_TRUE(way.back(now)) << "after " << expected;
    };
    for (int i = 0; i < 10; ++i) {
        SCOPED_TRACE("time " + std::to_string(i));
        waits(wait);
        now += kMoment;  // blocked again at once
        wait = std::min(2 * wait, REBIND_MAX_SECONDS);
    }
    EXPECT_EQ(wait, REBIND_MAX_SECONDS) << "the longest was reached";
    // A stay nearly as long as the last wait does not count, one as long does.
    now += REBIND_MAX_SECONDS - 2 * kMoment;
    waits(REBIND_MAX_SECONDS);
    now += REBIND_MAX_SECONDS;
    waits(REBIND_SECONDS);
    now += kMoment;
    waits(2 * REBIND_SECONDS);
}

// =============================================================================
// The domain a calling thread starts on
// =============================================================================

TEST(V11321StartDomain, ItIsTheFastestByRatingOrTheThreadsOwn) {
    const std::string why = v11321::no_placement_here();
    if (!why.empty()) GTEST_SKIP() << why;
#if defined(__linux__)
    const auto check = [](const v11321::Processors& mask) {
        const v11321::Topology topology(mask);
        const auto& ratings = hw::processor_ratings();
        const auto& all_bytes = hw::llc_domain_bytes();
        // Alike: as many processors and cores, as large an L3.
        bool alike = topology.cores_known() && all_bytes.size() == hw::llc_domains().size();
        std::vector<double> rated;
        std::vector<std::uint64_t> bytes;
        for (const v11321::Processors& d : topology.domains) {
            double sum = 0.0;
            for (const std::size_t p : d)
                sum += p < ratings.size() ? static_cast<double>(ratings[p]) : 0.0;
            rated.push_back(sum / static_cast<double>(d.size()));
            for (std::size_t i = 0; i < all_bytes.size(); ++i)
                if (std::count(hw::llc_domains()[i].begin(), hw::llc_domains()[i].end(), *d.begin()))
                    bytes.push_back(all_bytes[i]);
            alike = alike && d.size() == topology.domains[0].size() &&
                    topology.cores_of(d) == topology.cores_of(topology.domains[0]) &&
                    bytes.back() == bytes[0];
        }
        const double best = *std::max_element(rated.begin(), rated.end());
        for (std::size_t own = 0; own < topology.domains.size(); ++own) {
            SCOPED_TRACE("running in domain " + std::to_string(own));
            const std::size_t fastest = static_cast<std::size_t>(
                std::find(rated.begin(), rated.end(), best) - rated.begin());
            const std::size_t want = !alike ? 0 : rated[own] == best ? own : fastest;
            // The operating system may take the thread elsewhere before it is
            // asked where it runs: then another thread tries.
            bool stayed = false;
            for (int i = 0; i < 1000 && !stayed; ++i)
                v11321::on_a_new_thread([&] {
                    const auto here = [&] {
                        return topology.domain.at(static_cast<std::size_t>(::sched_getcpu())) == own;
                    };
                    ASSERT_TRUE(v11321::run_on(topology.domains[own]));
                    ASSERT_TRUE(v11321::run_on(mask));
                    if (!here()) return;
                    const detail::ScopedPlacement placement(ThreadPlacement::Auto);
                    ASSERT_TRUE(placement.placed());
                    if (!here()) return;
                    stayed = true;
                    detail::t_placement->hold();
                    const auto team = v11321::placed_team(detail::TeamLayout::Packed, 1);
                    EXPECT_EQ(topology.domain.at(*team[0].begin()), want);
                });
            EXPECT_TRUE(stayed) << "no thread stayed where it was put";
        }
    };
    check(v11321::kStartingMask);
    // A domain short of one processor is not like the others.
    v11321::Processors lopsided = v11321::kStartingMask;
    lopsided.erase(*v11321::Topology(lopsided).domains.back().rbegin());
    if (v11321::Topology(lopsided).domains.size() >= 2) check(lopsided);
#endif
}
