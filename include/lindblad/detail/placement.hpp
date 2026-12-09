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
// Thread placement - which L3 domain each thread of a team runs in
// =============================================================================
// A team that the operating system places on its own lands differently in
// every process: a small team is packed into one L3 domain, a large one split
// across them, and a pass over a state that does not fit one domain's L3 runs
// several times slower packed than spread. With placement in force each thread
// of a team is bound to one domain's processors, by the team's layout:
//
//   Unplaced   no binding of the library's own: each thread runs on the mask
//              the call began with.
//   Packed     the domains filled in order, each up to the processors it
//              offers, thread numbers in contiguous blocks per domain.
//   Spread     the threads divided as evenly over the domains as their
//              processors allow, in contiguous blocks per domain.
//
// Which layout a pass gets is timed, with its team size, by the team models
// (team_model.hpp, dm_team.hpp). A thread is bound to a whole domain, never to
// one processor: within a domain the operating system balances.
//
// Every parallel region of a call is entered through enter_region (its master
// takes region_placement before the region starts). A thread compares the
// domain its number in the team calls for with the one it was last bound to
// in this call, and asks the operating system only when they differ, so a
// region whose team is placed as the last one was costs no system call. A
// region that is not placed (Unplaced) returns its threads to the call's
// starting mask, so a shot team or a calibration after placed passes runs
// where it would have without them.
//
// A call holds a ScopedPlacement. Ending, it gives every thread it bound back
// the calling thread's mask as the call began: threads the OpenMP runtime
// started while the calling thread was bound inherit that binding, so a
// thread's own mask at its first binding is not its original. Two calls
// running side by side (a batch on several threads) may share threads: a
// thread is restored when the last call that bound it ends.
//
// Placement needs Linux (sched_setaffinity), the L3 domains (hw::llc_domains),
// two or more of them in the calling thread's mask, no OpenMP binding of the
// caller's own (OMP_PLACES, OMP_PROC_BIND), and a call that is not itself one
// thread of a parallel region. A bind or restore that the operating system
// refuses is counted for the execution report and the thread runs on as it
// was; a restore of a thread that has since ended is not a failure.

#include "lindblad/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace lindblad {
namespace detail {

enum class TeamLayout : std::uint8_t { Unplaced = 0, Packed = 1, Spread = 2 };

const char* team_layout_name(TeamLayout layout) noexcept;

// A pass's team: how many threads, laid out how.
struct TeamChoice {
    int threads = 1;
    TeamLayout layout = TeamLayout::Unplaced;
};

class PlacementContext;

// The calling thread's placement for the length of a call, or null outside one.
inline thread_local PlacementContext* t_placement = nullptr;

// The layout a pass takes under a rule that does not choose one (the grain
// rule, a forced team): Unplaced, except while a team model times a layout.
inline thread_local TeamLayout t_forced_layout = TeamLayout::Unplaced;

// What a region's master captures before the region starts.
struct RegionPlacement {
    PlacementContext* context = nullptr;
    TeamLayout layout = TeamLayout::Unplaced;
};

void enter_region_placed(const RegionPlacement& region) noexcept;

// Called first by every thread of a region (master included).
inline void enter_region(const RegionPlacement& region) noexcept {
    if (region.context != nullptr) enter_region_placed(region);
}

// =============================================================================
// PlacementContext - one call's domains and the threads it bound
// =============================================================================
class PlacementContext {
public:
    // The status a call would get now, from the calling thread: `enabled` is
    // Options::thread_placement != None.
    explicit PlacementContext(bool enabled);
    ~PlacementContext();

    PlacementContext(const PlacementContext&) = delete;
    PlacementContext& operator=(const PlacementContext&) = delete;

    PlacementStatus status() const noexcept { return status_; }
    bool placed() const noexcept { return status_ == PlacementStatus::Placed; }
    std::uint64_t failures() const noexcept { return failures_.load(std::memory_order_relaxed); }

    // The domain (0 .. domains - 1) of thread `t` of a team of `threads` under
    // `layout`, or -1 for Unplaced.
    int domain_of(TeamLayout layout, int t, int threads) const noexcept;

    // True when Packed and Spread put a team of `threads` in different places,
    // so both are worth timing.
    bool layouts_differ(int threads) const noexcept;

    // Used by enter_region_placed.
    std::uint64_t epoch() const noexcept { return epoch_; }
    bool bind_calling_thread(int domain, bool first_in_call) noexcept;

private:
    void count_threads(TeamLayout layout, int threads, int* counts) const noexcept;
    void restore() noexcept;

    PlacementStatus status_ = PlacementStatus::Unavailable;
    std::uint64_t epoch_ = 0;
    std::size_t mask_bytes_ = 0;
    std::vector<std::vector<unsigned long>> domain_masks_;  // one per domain, mask_bytes_ each
    std::vector<int> capacity_;                             // processors per domain in the mask
    std::vector<unsigned long> start_mask_;                 // the calling thread's mask at the start
    std::mutex mutex_;
    std::vector<long> touched_;                             // thread ids this call bound
    std::atomic<std::uint64_t> failures_{0};
};

// =============================================================================
// ScopedPlacement - placement for the length of one simulator call
// =============================================================================
// Makes a context the calling thread's and restores every thread it bound
// when it ends, however the call ends. A context whose status is not Placed
// binds nothing; it is installed all the same, so that a call nested in a
// placed one (a simulator run from inside another's call on the same thread)
// does not inherit the outer layout. The previous context comes back.
class ScopedPlacement {
public:
    explicit ScopedPlacement(ThreadPlacement option);
    ~ScopedPlacement();

    ScopedPlacement(const ScopedPlacement&) = delete;
    ScopedPlacement& operator=(const ScopedPlacement&) = delete;

    PlacementStatus status() const noexcept { return context_->status(); }
    bool placed() const noexcept { return context_->placed(); }

    // Writes the call's status and failures into `report`. A call that could
    // place but whose team rule never chooses a layout reads GrainRule (the
    // grain rule sized its passes) or PinnedCosts (threading_costs was set).
    void fill_report(ExecutionReport& report, bool grain_rule, bool pinned_costs) const;

private:
    std::unique_ptr<PlacementContext> context_;
    PlacementContext* previous_;
};

// The layout a rule without its own choice gives its passes, for the length
// of a scope: a team model timing one layout holds this.
class ScopedForcedLayout {
public:
    explicit ScopedForcedLayout(TeamLayout layout) : previous_(t_forced_layout) { t_forced_layout = layout; }
    ~ScopedForcedLayout() { t_forced_layout = previous_; }
    ScopedForcedLayout(const ScopedForcedLayout&) = delete;
    ScopedForcedLayout& operator=(const ScopedForcedLayout&) = delete;

private:
    TeamLayout previous_;
};

// True when the calling thread's call has placement in force.
inline bool placement_in_force() noexcept { return t_placement != nullptr && t_placement->placed(); }

// Taken by a region's master before the region starts. Outside a call with
// placement in force it holds no context, and enter_region does nothing.
inline RegionPlacement region_placement(TeamLayout layout) noexcept {
    return {placement_in_force() ? t_placement : nullptr, layout};
}

}  // namespace detail
}  // namespace lindblad
