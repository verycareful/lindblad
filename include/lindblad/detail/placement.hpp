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
//     given the calling thread's mask first.
//   - share a processor with another kept one. Layouts differ between calls,
//     so a processor can be wanted while a worker of an earlier layout is
//     still bound to it: that worker is released first. Workers bound to a
//     whole domain share it and hold none of its processors.
//   - outlive a change of the calling thread's mask. Bindings are made from
//     the mask read at the start of the call, and a worker is released to
//     that mask. OpenMP's workers do not follow a calling thread whose mask
//     changes, so a released worker keeps a record of the mask it was given
//     and is given the calling thread's when the two differ. One the library
//     never gave a mask, or that something else has moved since, is left
//     alone. A call without placement reads its mask for this only when it
//     opens a team and some call of the process has placed workers
//     (callers_mask).
//   - be taken on trust. A worker's first region of a call checks that it
//     runs on the processor, or in the domain, it is recorded on, and binds
//     again when something else moved it off. A mask changed under it that
//     leaves it running there goes unnoticed.
// A parallel region of the caller's own is out of the library's reach: its
// workers run where the last placed call left them, one to a processor, or
// several to a domain when a small team left them over (park_leftover_workers).
//
// A worker the OpenMP runtime starts while the calling thread is bound may
// inherit that binding, so a worker not seen before is given the call's mask
// in its first region when that region is not placed.
//
// A bound thread cannot leave a processor another program is using: the
// operating system alternates the two, a few milliseconds each, and the team
// waits for the thread at the end of every region (qft n14 ran in 3.0 ms
// beside one busy process on one of its cores, against 0.14 ms alone). So the
// threads watch for it. About once a WATCH_SECONDS the calling thread asks the
// team of its next region to look, and each thread bound to a processor reads
// how long it has waited for one (/proc/thread-self/schedstat, BlockedWatch).
// When a thread is blocked, the calling thread gives way before its next
// region, since only it may change the placement and only while no team runs:
//   - it moves to the next L3 domain, when the team fits in one, the domains
//     are alike (as many processors and cores, as large an L3: the team was
//     timed on such a domain) and it has not just moved;
//   - otherwise it is released: every thread runs on the call's starting mask,
//     with the teams chosen as before.
// It goes back to the domain it starts on after a wait of REBIND_SECONDS,
// doubled each time it is blocked there again before it has lasted as long as
// the wait before. A move between domains the operating system rates alike is
// for good.
//
// A calling thread starts on the domain whose processors the operating system
// rates fastest (hw::processor_ratings, the mean over the mask's), when the
// domains are alike otherwise: the slower chiplet of one part measured ran
// circuits of 8 to 18 qubits 5 to 8 percent slower. Where they rate the same
// or have no rating it is the one the thread is running in, which on a machine
// in use is the one with room; where the domains are not alike, the first.
// What a calling thread learnt is kept from call to call (its Seat,
// placement.cpp), and each has its own, as it has its own OpenMP workers.
//
// A team, or a split run, on every processor of the mask does not look: it
// shares with whatever else runs, and unbound it would find no processor free
// either.
// None of it changes a result: a thread computes the same share wherever it
// runs.
//
// Placement needs Linux (sched_setaffinity), the L3 domains (hw::llc_domains),
// two or more of them in the calling thread's mask, no OpenMP binding of the
// caller's own (OMP_PLACES, OMP_PROC_BIND), and a call that is not itself one
// thread of a parallel region, and an operating system that reports a thread's
// waiting time. A bind or release that the operating system
// refuses in a placed call is counted for the execution report; the thread
// runs on as it was and is asked again in the next call.

#include "lindblad/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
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
//   alike       every domain offers as many processors and cores in the mask
//               as the others and has as large an L3
//   numbers     the domains' numbers in hw::llc_domains, in filling order
//   ratings     each domain's mean rating (hw::processor_ratings), 0 without
struct DomainLayout {
    std::vector<unsigned long> start_mask;
    std::vector<std::vector<unsigned long>> masks;
    std::vector<int> capacity;
    std::vector<std::size_t> cpus;
    std::vector<int> first_cpu;
    bool per_core = false;
    bool alike = false;
    std::vector<int> numbers;
    std::vector<double> ratings;
};

// How often the bound threads look (the team waits for the slowest look, about
// 10 us at twelve threads: every millisecond it cost 1.3 percent of a run), and when a thread is blocked: it waited for
// BLOCKED_SHARE of a whole window of its own time (running or waiting to run,
// so time asleep between calls counts for nothing). Beside a busy process it
// waits for half of it or more; one interruption of a few milliseconds by a
// system task does not. A thread that has just joined its team, or changed processor,
// is not judged for GRACE_SECONDS: unbound threads of others, and workers of
// the caller's own that had to make room, stay on a processor until the
// operating system's balancing takes them off it, which takes some ticks. The
// short stretches a sweep times its teams for are within it. The waits before
// binding again start at REBIND_SECONDS.
inline constexpr double WATCH_SECONDS = 10e-3;
inline constexpr double BLOCKED_SHARE = 0.25;
inline constexpr double BLOCKED_WINDOW_SECONDS = 50e-3;
inline constexpr double GRACE_SECONDS = 50e-3;
// A split run (shot_split.hpp) brings threads with OpenMP teams of their own,
// and when they end, their workers go on spinning for the runtime's block time
// (worker_spin_seconds) on processors the next team is bound to. That waiting
// is the run's own: a split worker's threads have the block time as further
// grace, and no thread of the caller's looks for as long after a split run.
// Runs too short for that are judged together, over SPLIT_WINDOW_SECONDS: in
// split runs with the machine to themselves the most delayed thread waited 6 to
// 10 percent of the time, and beside a busy processor nine tenths of it. The
// block time counts for at most SPIN_GRACE_MAX_SECONDS, since it can be
// endless.
//
// The workers park_leftover_workers moves out of a team's way spin as long.
// Until they sleep no processor of the machine is free, so a system task that
// would run on an idle one shares a processor of the team, for 14 to 20 ms of a
// window on a desktop. The team would find those processors just as busy in
// another domain, so nothing is judged until then either.
inline constexpr double SPLIT_WINDOW_SECONDS = 0.5;
inline constexpr double SPIN_GRACE_MAX_SECONDS = 1.0;
inline constexpr double REBIND_SECONDS = 1.0;
inline constexpr double REBIND_MAX_SECONDS = 64.0;

// One thread's waiting on one processor, while it is in its team at every look:
// one a smaller team leaves out goes on spinning for a time, and what it waits
// then says nothing about the team it joins again.
class BlockedWatch {
public:
    // Whether the count goes on at look number `n` on `cpu`: the thread took
    // the look before it, on the same processor.
    bool goes_on(int cpu, std::uint64_t n) noexcept {
        const bool on = cpu == cpu_ && n == last_ + 1;
        last_ = n;
        return on;
    }
    // Starts over on `cpu`, from the totals read there, with the grace.
    void restart(int cpu, double ran, double waited) noexcept {
        cpu_ = cpu;
        grace_ = true;
        ran_ = ran;
        waited_ = waited;
    }
    int cpu() const noexcept { return cpu_; }
    // Where the open window began.
    double ran_from() const noexcept { return ran_; }
    double waited_from() const noexcept { return waited_; }
    // The thread's totals now, in seconds. True when it is blocked.
    bool look(double ran, double waited, double grace = GRACE_SECONDS) noexcept {
        const double wait = waited - waited_;
        const double total = wait + (ran - ran_);
        if (total < (grace_ ? grace : BLOCKED_WINDOW_SECONDS)) return false;
        const bool blocked = !grace_ && wait >= BLOCKED_SHARE * total;
        grace_ = false;
        ran_ = ran;
        waited_ = waited;
        return blocked;
    }

private:
    int cpu_ = -1;
    bool grace_ = true;
    std::uint64_t last_ = 0;
    double ran_ = 0.0;
    double waited_ = 0.0;
};

// When a calling thread gives way and comes back, in seconds of any clock.
class GiveWay {
public:
    enum class Step { Move, Release };
    // The team is blocked. `can_move` when it could run in another domain,
    // `prefers` when the domain it starts on is faster than that one.
    Step blocked(double now, bool can_move, bool prefers) noexcept;
    bool released() const noexcept { return released_; }
    // Whether a thread that is released, or away from the domain it prefers,
    // goes back now.
    bool back(double now) noexcept;

private:
    bool released_ = false;
    bool away_ = false;
    double moved_ = -REBIND_SECONDS;
    double bound_ = 0.0;   // when it last went back
    double wait_ = 0.0;    // the last wait; 0 before the first
    double again_ = 0.0;   // when it goes back next
};

// What a calling thread keeps between calls.
struct Seat {
    std::vector<unsigned long> start_mask;
    int home = 0;            // the domain filled first, of those the mask offers
    double looked = 0.0;     // when its team was last asked to look
    std::uint64_t looks = 0; // how often it was
    // A split run's threads end with it, and a short one ends before any of
    // them has waited long enough to count as blocked. What the most delayed
    // thread of each such run had run and waited is added up here, up to
    // SPLIT_WINDOW_SECONDS of the two.
    double split_ran = 0.0;
    double split_waited = 0.0;
    GiveWay way;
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
    bool look = false;  // the team's threads read how long they have waited
    // Without a context: what callers_mask() gave.
    const std::vector<unsigned long>* callers = nullptr;
};

void enter_region_placed(const RegionPlacement& region) noexcept;

// True once the thread has been a placed call's worker: it may hold a binding
// kept from an earlier call, or a mask the library released it to.
inline thread_local bool t_may_hold_binding = false;

// True once any thread of the process has been one.
inline std::atomic<bool> g_workers_placed{false};

// Gives the calling thread's kept binding up, if it holds one, and puts it on
// `callers`, the mask of the thread that opened the region; null when that was
// not read, and the thread then goes back to the mask of the call that bound
// it. A thread the library has given no mask is left alone.
void release_worker(const std::vector<unsigned long>* callers) noexcept;

// The calling thread's mask, for a region without placement that it is about
// to open with a team: read once for the length of a ScopedCallersMask, or for
// this region outside one. Null when it cannot be read, or no team can start
// here.
const std::vector<unsigned long>* callers_mask() noexcept;

// Called first by every thread of a region (master included).
inline void enter_region(const RegionPlacement& region) noexcept {
    if (region.context != nullptr) enter_region_placed(region);
    else if (t_may_hold_binding) release_worker(region.callers);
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

    // Takes over what the contexts of a split run's workers counted, and gives
    // way for the calls that follow when a worker had to, or when the waiting
    // of this and earlier split runs amounts to it.
    void absorb(const std::vector<std::unique_ptr<PlacementContext>>& workers) noexcept;

    // Every processor the call may use, over all its domains.
    int processors() const noexcept;
    // Keeps the context's threads bound whatever else runs.
    void hold() noexcept { holds_ = true; }

    // Called by the thread the context belongs to before each region: gives
    // way when a thread of its team was found blocked, binds again when a
    // release has lasted long enough, and says whether the team is to look.
    bool before_region() noexcept;
    // While paused, regions leave the watching out (ScopedWatchPause). Returns
    // whether it was paused already.
    bool pause_watch(bool paused) noexcept { return std::exchange(watch_paused_, paused); }
    bool watch_paused() const noexcept { return watch_paused_; }
    // Called when workers without a team are left spinning on the processors
    // the team does not use: no thread looks until they sleep.
    void rest_watch() noexcept;
    // Called by a thread of a team that is to look, bound to `target`.
    void look(int target, TeamLayout layout, int threads) noexcept;

    std::uint64_t moves() const noexcept { return moves_; }
    std::uint64_t releases() const noexcept { return releases_; }
    // True when the threads ran unbound for some of the call.
    bool gave_way() const noexcept { return gave_way_; }

    // The most processors one domain offers in the calling thread's mask.
    int domain_threads() const noexcept;

    // Where leftover worker `i` of `over` (0 for the first one past the team)
    // waits while `team` runs, as a target of target_of: a processor each in
    // the domains the team does not use, or, when those have fewer than `over`,
    // one of these domains whole, the workers shared out by the domains'
    // processors. A processor given to two would release the first of them to
    // the starting mask, the team's domains included. -1 when the team uses
    // every domain.
    int parking_of(const TeamChoice& team, int i, int over) const noexcept;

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

    void give_way(bool can_move, double now) noexcept;
    void release() noexcept;
    // Fills the domains from the seat's home on.
    void settle_in() noexcept;

    // What a blocked thread writes: its team can move to one domain, or not.
    enum Found : int { kNone = 0, kFitsOne = 1, kSpans = 2 };

    PlacementStatus status_ = PlacementStatus::Unavailable;
    std::uint64_t epoch_ = 0;
    Seat own_seat_;                // a split worker's, which ends with it
    Seat* seat_ = &own_seat_;      // else the calling thread's
    bool confined_ = false;        // a split worker's context: it never moves
    double grace_ = GRACE_SECONDS;
    bool holds_ = false;
    bool watch_paused_ = false;
    bool released_ = false;        // no thread is bound for now
    bool gave_way_ = false;
    std::uint64_t moves_ = 0;
    std::uint64_t releases_ = 0;
    std::atomic<int> found_{kNone};
    // A split worker's: the open window of its most delayed thread.
    std::mutex delayed_mutex_;
    double delayed_ran_ = 0.0;
    double delayed_waited_ = 0.0;
    std::shared_ptr<const DomainLayout> layout_;            // null unless Placed
    std::vector<unsigned long> start_mask_;                 // the calling thread's mask at the start
    bool caller_bound_ = false;
    std::atomic<std::uint64_t> failures_{0};
};

// =============================================================================
// ScopedCallersMask - one read of the calling thread's mask for a whole call
// =============================================================================
// A call without placement needs its thread's mask at every team it opens
// (callers_mask), and reading it takes 0.3 us. For the length of a scope the
// first such region reads it and the others use what it read. A run that
// applies its gates without a ScopedPlacement makes one, which joins that of
// the call it is part of, if any. `own` is for ScopedPlacement: a simulator's
// call reads the mask anew wherever it is made.
struct CallersMask {
    const std::vector<unsigned long>* mask = nullptr;  // null until it is known
    std::vector<unsigned long> storage;
};
inline thread_local CallersMask* t_callers_mask = nullptr;

class ScopedCallersMask {
public:
    explicit ScopedCallersMask(bool own = false) noexcept : previous_(t_callers_mask) {
        if (own || previous_ == nullptr) t_callers_mask = &mask_;
    }
    ~ScopedCallersMask() { t_callers_mask = previous_; }

    ScopedCallersMask(const ScopedCallersMask&) = delete;
    ScopedCallersMask& operator=(const ScopedCallersMask&) = delete;

    // Spares the read: `mask`, which outlives the scope, is the thread's.
    void known(const std::vector<unsigned long>& mask) noexcept { mask_.mask = &mask; }

private:
    CallersMask mask_;
    CallersMask* previous_;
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
    ScopedCallersMask callers_{true};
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

// Taken by a region's master before the region starts. `team` is false for a
// region of one thread. Outside a call with placement in force it holds no
// context, and enter_region only releases workers that placed calls bound.
inline RegionPlacement region_placement(TeamLayout layout, bool team = true) noexcept {
    if (!placement_in_force()) {
        const bool ask = team && g_workers_placed.load(std::memory_order_relaxed);
        return {nullptr, layout, false, ask ? callers_mask() : nullptr};
    }
    const bool look = !t_placement->watch_paused() && t_placement->before_region();
    return {t_placement, layout, look};
}

// =============================================================================
// ScopedWatchPause - serial work made of many tiny regions
// =============================================================================
// Leaves the watching for blocked threads out of the calling thread's regions
// for the length of a scope. Composing a fused block applies its gates to
// every column of a matrix of at most 64 rows, thousands of one-thread regions
// a run (3000 on qv n14). Preparing to watch before each costs 3 percent of the
// run, and a look taken there is one the team's other threads miss: their
// counts start over, and a blocked thread goes unnoticed for seconds.
class ScopedWatchPause {
public:
    ScopedWatchPause() noexcept
        : context_(t_placement), previous_(context_ != nullptr && context_->pause_watch(true)) {}
    ~ScopedWatchPause() {
        if (context_ != nullptr) context_->pause_watch(previous_);
    }
    ScopedWatchPause(const ScopedWatchPause&) = delete;
    ScopedWatchPause& operator=(const ScopedWatchPause&) = delete;

private:
    PlacementContext* context_;
    bool previous_;
};

}  // namespace detail
}  // namespace lindblad
