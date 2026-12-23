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
// (team_model.hpp, dm_team.hpp).
//
// Within its domain each thread is bound to one logical processor, by its
// position in the domain's block: one processor of every physical core first,
// then the cores' SMT siblings (hw::core_processors). The siblings of the
// calling thread's core come last in its domain: the calling thread does the
// call's serial work (composing a fused block, drawing samples) while the
// team's other threads wait by spinning, and a thread spinning on its core
// slowed that work by 1.5x (qv n14: 0.59 ms against 0.40). A thread bound to the
// whole domain lets the operating system put two of a team's threads on one
// core while another core idles, and a team of one domain's threads then pays
// for the shared core at every region where its passes alternate (a sweep of
// H and dense blocks ran 1.6x to 2.8x the sum of its parts at 12 threads on
// six two-way cores); one processor per thread removes that. A thread past the
// domain's processors (a team larger than the mask), and every thread where
// the cores cannot be read, is bound to the whole domain.
//
// Every parallel region of the library is entered through enter_region (its
// master takes region_placement before the region starts). A thread compares
// the processor (or domain) its number in the team calls for with the one it
// was last bound to, and asks the operating system only when they differ, so
// a region whose team is placed as the last one was costs no system call.
//
// The calling thread is bound for the length of the call: a ScopedPlacement
// puts it back on the mask it had when the call began. A thread started
// afterwards inherits its mask, so a calling thread left on one processor
// would put every later thread of the program there.
//
// OpenMP's worker threads keep their binding when the call returns, and the
// next call that wants them where they are binds nothing: binding and
// restoring eleven workers on every call cost about 0.02 ms, a tenth of a
// 14-qubit QFT. What a kept binding may not do:
//   - stay in a region that is not placed. A worker entering one (an Unplaced
//     region of a placed call, or any region of a call without placement) is
//     given back the mask of the call that bound it first.
//   - share a processor with another kept one. Layouts differ between calls,
//     so a processor can be wanted while a worker of an earlier layout is
//     still bound to it: that worker is released first.
//   - outlive a change of the calling thread's mask. Bindings are made from
//     the mask read at the start of the call, and a worker is released to
//     that mask.
//   - be taken on trust. A worker's first region of a call checks that it
//     runs on the processor it is recorded on, and binds again when something
//     else moved it.
// A parallel region of the caller's own is out of the library's reach: its
// workers run where the last placed call left them, one to a processor.
//
// A worker the OpenMP runtime starts while the calling thread is bound may
// inherit that binding, so a worker not seen before is given the call's mask
// in its first region when that region is not placed.
//
// Placement needs Linux (sched_setaffinity), the L3 domains (hw::llc_domains),
// two or more of them in the calling thread's mask, no OpenMP binding of the
// caller's own (OMP_PLACES, OMP_PROC_BIND), and a call that is not itself one
// thread of a parallel region. A bind or release that the operating system
// refuses in a placed call is counted for the execution report; the thread
// runs on as it was and is asked again in the next call.

#include "lindblad/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace lindblad {
namespace detail {

enum class TeamLayout : std::uint8_t { Unplaced = 0, Packed = 1, Spread = 2 };

const char* team_layout_name(TeamLayout layout) noexcept;

// A pass's team: how many threads, laid out how.
struct TeamChoice {
    int threads = 1;
    TeamLayout layout = TeamLayout::Unplaced;
    bool operator==(const TeamChoice&) const = default;
};

class PlacementContext;

// The L3 domains as one starting mask sees them, shared by every call that
// starts on that mask (placement.cpp keeps the last one built).
//   masks       each domain's processors within the mask, one mask each
//   capacity    how many processors each domain offers in the mask
//   cpus        with per_core: every domain's processors in binding order,
//               domain d's from cpus[first_cpu[d]], capacity[d] of them
//   per_core    the cores were read and cover every processor in the mask
struct DomainLayout {
    std::vector<unsigned long> start_mask;
    std::vector<std::vector<unsigned long>> masks;
    std::vector<int> capacity;
    std::vector<std::size_t> cpus;
    std::vector<int> first_cpu;
    bool per_core = false;
};

// The processors one worker of a split shot loop runs on (shot_split.hpp).
//   layout      one domain (masks, capacity and cpus have one entry's worth),
//               its processors in binding order
//   processors  how many it holds
//   cores       how many physical cores they belong to; 0 when not known
struct ProcessorGroup {
    std::shared_ptr<const DomainLayout> layout;
    int processors = 0;
    int cores = 0;
};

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

// True once the thread has been a placed team's worker: it may hold a binding
// kept from an earlier call.
inline thread_local bool t_may_hold_binding = false;

// Gives the calling thread's kept binding up, if it holds one.
void release_kept_binding() noexcept;

// Called first by every thread of a region (master included).
inline void enter_region(const RegionPlacement& region) noexcept {
    if (region.context != nullptr) enter_region_placed(region);
    else if (t_may_hold_binding) release_kept_binding();
}

// Moves the OpenMP workers a team of `next` leaves out to the L3 domains that
// team does not use, so the team can be timed as it runs when it is the only
// one. A worker waits for its next region by spinning (200 ms by default under
// LLVM's OpenMP runtime), and one left over from a larger team waits on the
// SMT sibling of a core the smaller team works on: on qv n14 a six-thread run
// took 0.97 ms right after a twelve-thread one and 0.73 ms once the six
// workers left over were elsewhere. Every worker up to the calling thread's
// thread limit is moved; the region this takes costs 0.02 to 0.4 ms. Called
// outside any parallel region.
//
// Returns whether no leftover worker is left in the team's way: true when they
// were moved or a team of the thread limit leaves none, false when there is
// nowhere to move them (no placement in force, as on a machine with one L3
// domain, or a team that uses every domain). The caller can then wait until
// they sleep (worker_spin_seconds, threading_model.hpp).
bool park_leftover_workers(const TeamChoice& next) noexcept;

// What park_leftover_workers would return, without moving anything.
bool leftover_workers_can_park(const TeamChoice& next) noexcept;

// =============================================================================
// PlacementContext - one call's domains and the calling thread's binding
// =============================================================================
class PlacementContext {
public:
    // The status a call would get now, from the calling thread: `enabled` is
    // Options::thread_placement != None.
    explicit PlacementContext(bool enabled);
    // A context confined to `group`, one of parent.groups(), for one worker of
    // a split shot loop. Its threads are released to the parent's starting
    // mask. `parent` is Placed.
    PlacementContext(const PlacementContext& parent, const ProcessorGroup& group);
    ~PlacementContext();

    PlacementContext(const PlacementContext&) = delete;
    PlacementContext& operator=(const PlacementContext&) = delete;

    PlacementStatus status() const noexcept { return status_; }
    bool placed() const noexcept { return status_ == PlacementStatus::Placed; }
    std::uint64_t failures() const noexcept { return failures_.load(std::memory_order_relaxed); }

    // Where thread `t` of a team of `threads` under `layout` is bound, or -1
    // for Unplaced: d < domains for a whole domain (past the domain's
    // processors, or without per-core order), domains + i for the layout's
    // cpus[i].
    int target_of(TeamLayout layout, int t, int threads) const noexcept;

    // True when Packed and Spread put a team of `threads` in different places,
    // so both are worth timing.
    bool layouts_differ(int threads) const noexcept;

    // How many L3 domains the call's threads are placed over; 0 unless Placed.
    int domains() const noexcept { return layout_ ? static_cast<int>(layout_->masks.size()) : 0; }

    // The calling thread's mask when the call began; empty unless it was read.
    const std::vector<unsigned long>& start_mask() const noexcept { return start_mask_; }

    // Every domain's processors cut into `per_domain` groups of whole physical
    // cores, as even as the cores allow: the first group of each domain, then
    // the second of each, so the first k groups are spread over the domains.
    // Group 0 holds the calling thread's processor. Empty when a domain has
    // fewer cores than groups, or when the cores are not known and per_domain
    // is above 1.
    std::vector<ProcessorGroup> groups(int per_domain) const;

    // Adds what a worker's context counted to this call's failures.
    void add_failures(std::uint64_t n) noexcept { failures_.fetch_add(n, std::memory_order_relaxed); }

    // The most processors one domain offers in the calling thread's mask.
    int domain_threads() const noexcept;

    // Where leftover worker `i` (0 for the first one past the team) waits while
    // `team` runs: the processors of the domains the team does not use, in
    // turn, or -1 when it uses every domain.
    int parking_of(const TeamChoice& team, int i) const noexcept;

    // True when threads are bound one to a processor (the cores were read).
    bool per_core() const noexcept { return layout_ && layout_->per_core; }

    // Used by enter_region_placed and park_leftover_workers.
    std::uint64_t epoch() const noexcept { return epoch_; }
    // Binds the thread that made the call to `target` (target_of), and one of
    // its team's workers. Both count what the operating system refuses.
    void bind_caller(int target) noexcept;
    void bind_worker(int target, bool first_in_call) noexcept;

private:
    void count_threads(TeamLayout layout, int threads, int* counts) const noexcept;
    bool mask_of(int target, std::vector<unsigned long>& mask, int* cpu) const noexcept;

    PlacementStatus status_ = PlacementStatus::Unavailable;
    std::uint64_t epoch_ = 0;
    std::shared_ptr<const DomainLayout> layout_;            // null unless Placed
    std::vector<unsigned long> start_mask_;                 // the calling thread's mask at the start
    bool caller_bound_ = false;
    std::atomic<std::uint64_t> failures_{0};
};

// =============================================================================
// ScopedPlacement - placement for the length of one simulator call
// =============================================================================
// Makes a context the calling thread's and gives the calling thread its mask
// back when it ends, however the call ends. A context whose status is not Placed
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
