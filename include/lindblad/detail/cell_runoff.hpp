// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// =============================================================================
// CellRunoff - the best two candidates of a measured cell, settled head to head
// =============================================================================
// A measured cell (TeamTable, DmTeamTable) is chosen by a sweep that times
// each candidate (a team size under one layout) on its own stretches, one
// candidate after another. A stretch can be slowed or sped by something
// outside the pass (a core waking from sleep, another process's burst, the
// frequency moving), and the sweep keeps the one fastest reading, so the
// candidates that come close in the sweep are ranked by that noise and the
// kept cell differs from process to process.
//
// The run-off takes the two fastest candidates of the sweep and times them
// again in turn: each round runs one stretch of each, back to back, with the
// order swapped from round to round so that drift during a round falls on
// both alike. A round goes to the faster of its two stretches, and the
// candidate that wins more rounds is kept. kRunoffRounds is odd, so there is
// always a majority; a round whose two times are equal goes to the sweep's
// fastest. A cell whose sweep timed one candidate keeps it unchallenged.
//
// Each candidate's stretch length is fixed once, before the rounds, from the
// pass under that candidate (calls_to_fill), so a round compares the same
// number of calls each time it times a candidate and the first call, which
// warms the caches for that team, is outside the rounds.

#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/sv_timing.hpp"
#include "lindblad/detail/thread_cap.hpp"

#include <array>
#include <cstddef>
#include <limits>

namespace lindblad {
namespace detail {

// Rounds of the run-off: odd, so one candidate wins more of them.
inline constexpr int kRunoffRounds = 5;
static_assert(kRunoffRounds % 2 == 1, "the run-off needs a majority");

class CellRunoff {
public:
    // One candidate's sweep time. Keeps the two fastest; on equal times the
    // one offered first stays ahead.
    void offer(int team, TeamLayout layout, double seconds) noexcept {
        const Entry e{TeamChoice{team, layout}, seconds};
        if (seconds < top_[0].seconds) {
            top_[1] = top_[0];
            top_[0] = e;
        } else if (seconds < top_[1].seconds) {
            top_[1] = e;
        }
    }

    // The sweep's fastest candidate (threads 0 when nothing was offered).
    TeamChoice sweep_best() const noexcept { return top_[0].choice; }

    // The winner of the run-off between the two fastest candidates, timing
    // `pass` under each one's thread cap and layout. `calls` is the pass's
    // call counter, set to 0 before every stretch so that each stretch walks
    // the same targets. `ctx` names the caller in a thread-cap error.
    //   pass            = the cell's pass, callable with no arguments
    //   calls           = the counter the pass reads its targets from
    //   stretch_seconds = the shortest stretch, as in the sweep
    //   ctx             = the caller's name for ScopedThreadCap
    template <class Pass>
    TeamChoice settle(Pass& pass, unsigned& calls, double stretch_seconds, const char* ctx) const {
        if (top_[1].choice.threads == 0) return top_[0].choice;
        std::array<long, 2> length{};
        for (std::size_t i = 0; i < 2; ++i) {
            ScopedThreadCap cap(top_[i].choice.threads, ctx);
            ScopedForcedLayout forced(top_[i].choice.layout);
            calls = 0;
            length[i] = calls_to_fill(pass, stretch_seconds);
        }
        int wins_second = 0;
        for (int round = 0; round < kRunoffRounds; ++round) {
            std::array<double, 2> seconds{};
            for (std::size_t j = 0; j < 2; ++j) {
                const std::size_t i = (round % 2 == 0) ? j : 1 - j;
                ScopedThreadCap cap(top_[i].choice.threads, ctx);
                ScopedForcedLayout forced(top_[i].choice.layout);
                calls = 0;
                seconds[i] = seconds_per_call(pass, length[i]);
            }
            if (seconds[1] < seconds[0]) ++wins_second;
        }
        return wins_second > kRunoffRounds / 2 ? top_[1].choice : top_[0].choice;
    }

private:
    struct Entry {
        TeamChoice choice{0, TeamLayout::Unplaced};
        double seconds = std::numeric_limits<double>::infinity();
    };
    std::array<Entry, 2> top_{};
};

}  // namespace detail
}  // namespace lindblad
