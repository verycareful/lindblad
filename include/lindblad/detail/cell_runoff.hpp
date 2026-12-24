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
// both alike. The candidate with the fastest stretch, its sweep time included,
// is kept. Every stretch of a candidate does the same work, so whatever
// disturbs one only lengthens it, the switch between the two teams included,
// and the fastest is the nearest to the team running undisturbed. On equal
// times the sweep's fastest stays; a cell whose sweep timed one candidate keeps
// it unchallenged.
//
// A stretch is a whole number of walks over the pass's targets (walks_to_fill),
// fixed for each candidate in the first round, so both candidates are timed on
// the same targets in the same proportion. Before every stretch the workers
// the candidate leaves out are moved off its processors where the placement
// allows it (they spin for a while after the other candidate's regions), and
// one untimed call brings the state into the candidate's caches.

#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/sv_timing.hpp"
#include "lindblad/detail/thread_cap.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace lindblad {
namespace detail {

// Rounds of the run-off.
inline constexpr int kRunoffRounds = 5;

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
    // `pass` under each one's thread cap and layout.
    //   pass            = the cell's sweep: callable with no arguments, with the
    //                     counter `calls` and walk() (walks_seconds)
    //   stretch_seconds = the shortest stretch, as in the sweep
    //   ctx             = the caller's name for ScopedThreadCap
    template <class Pass>
    TeamChoice settle(Pass& pass, double stretch_seconds, const char* ctx) const {
        if (top_[1].choice.threads == 0) return top_[0].choice;
        // Runs `timed` under candidate i, once its caches hold the state.
        const auto under = [&](std::size_t i, auto&& timed) {
            park_leftover_workers(top_[i].choice);
            ScopedThreadCap cap(top_[i].choice.threads, ctx);
            ScopedForcedLayout forced(top_[i].choice.layout);
            pass();
            return timed();
        };
        std::array<long, 2> walks{};
        std::array<double, 2> best{top_[0].seconds, top_[1].seconds};
        const auto keep = [&](std::size_t i, double seconds) {
            const double calls = static_cast<double>(walks[i]) * static_cast<double>(pass.walk());
            best[i] = std::min(best[i], seconds / calls);
        };
        for (std::size_t i = 0; i < 2; ++i) {
            const WalkStretch first = under(i, [&] { return walks_to_fill(pass, stretch_seconds); });
            walks[i] = first.walks;
            keep(i, first.seconds);
        }
        for (int round = 1; round < kRunoffRounds; ++round) {
            for (std::size_t j = 0; j < 2; ++j) {
                const std::size_t i = (round % 2 == 0) ? j : 1 - j;
                keep(i, under(i, [&] { return walks_seconds(pass, walks[i]); }));
            }
        }
        return best[1] < best[0] ? top_[1].choice : top_[0].choice;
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
