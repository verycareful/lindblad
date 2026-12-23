// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/detail/placement.hpp"

#include "lindblad/hw_info.hpp"

#include <algorithm>
#include <climits>
#include <mutex>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <cerrno>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace lindblad {
namespace detail {

const char* team_layout_name(TeamLayout layout) noexcept {
    switch (layout) {
        case TeamLayout::Unplaced: return "Unplaced";
        case TeamLayout::Packed: return "Packed";
        case TeamLayout::Spread: return "Spread";
    }
    return "?";
}

namespace {

constexpr std::size_t kBitsPerWord = sizeof(unsigned long) * CHAR_BIT;

// Every call's context takes a number of its own, so a thread's record of
// where it was bound names the call it was bound in.
std::atomic<std::uint64_t> g_next_epoch{1};

// Where the calling thread was last bound: the call (epoch) and the target
// (PlacementContext::target_of; -1 for the call's starting mask).
struct Bound {
    std::uint64_t epoch = 0;
    int target = -1;
};
thread_local Bound t_bound;

#if defined(__linux__)

// The kernel's processor numbers can exceed the online count; a mask must
// cover them, so the read starts generous and grows.
constexpr std::size_t kFirstMaskWords = 1024 / kBitsPerWord;
constexpr std::size_t kMaxMaskWords = (std::size_t{1} << 16) / kBitsPerWord;

long this_thread_id() noexcept { return static_cast<long>(::syscall(SYS_gettid)); }

bool read_mask(std::vector<unsigned long>& mask) {
    for (std::size_t words = kFirstMaskWords; words <= kMaxMaskWords; words *= 2) {
        mask.assign(words, 0);
        if (::sched_getaffinity(0, words * sizeof(unsigned long), reinterpret_cast<cpu_set_t*>(mask.data())) == 0)
            return true;
        if (errno != EINVAL) return false;
    }
    return false;
}

bool set_mask(long tid, const std::vector<unsigned long>& mask) noexcept {
    return ::sched_setaffinity(static_cast<pid_t>(tid), mask.size() * sizeof(unsigned long),
                               reinterpret_cast<const cpu_set_t*>(mask.data())) == 0;
}

// An OpenMP worker's kept binding. `where` is written under bindings_mutex()
// and read by its own thread without it.
//   where   the processor (>= 0), a whole domain (kWholeDomain), or kFree
//   layout  the layout it was bound under; its start mask is what a release
//           gives back
constexpr int kFree = -1;
constexpr int kWholeDomain = -2;
struct Worker {
    Worker();
    ~Worker();
    long tid = 0;
    bool seen = false;
    std::atomic<int> where{kFree};
    std::shared_ptr<const DomainLayout> layout;
};

// Which worker is bound to each processor. Never freed: workers can end after
// the process's statics do.
std::mutex& bindings_mutex() {
    static std::mutex* const m = new std::mutex;
    return *m;
}
std::unordered_map<int, Worker*>& workers_by_cpu() {
    static auto* const w = new std::unordered_map<int, Worker*>;
    return *w;
}

// Takes `w` off its processor's record. Under bindings_mutex().
void forget(Worker& w) noexcept {
    const int cpu = w.where.load(std::memory_order_relaxed);
    if (cpu >= 0) {
        const auto it = workers_by_cpu().find(cpu);
        if (it != workers_by_cpu().end() && it->second == &w) workers_by_cpu().erase(it);
    }
    w.where.store(kFree, std::memory_order_relaxed);
}

Worker::Worker() : tid(this_thread_id()) {}
Worker::~Worker() {
    std::lock_guard<std::mutex> lock(bindings_mutex());
    forget(*this);
}
Worker& this_worker() {
    thread_local Worker w;
    return w;
}

// Releases the worker bound to `cpu`, unless it is `self`. Under
// bindings_mutex(). False when the operating system refused. A process made by
// fork holds its parent's records without the threads they name, whose ids
// still belong to the parent: they are dropped, never acted on.
bool vacate(int cpu, const Worker* self) noexcept {
    static pid_t owner = ::getpid();
    if (const pid_t now = ::getpid(); now != owner) {
        workers_by_cpu().clear();
        owner = now;
    }
    const auto it = workers_by_cpu().find(cpu);
    if (it == workers_by_cpu().end() || it->second == self) return true;
    Worker& other = *it->second;
    if (!set_mask(other.tid, other.layout->start_mask)) return false;
    forget(other);
    return true;
}

#endif

// Scratch for a layout's per-domain counts, per thread, so entering a region
// allocates nothing after the first time.
thread_local std::vector<int> t_counts;

// Scratch for the mask of a bind, per thread.
thread_local std::vector<unsigned long> t_mask;

}  // namespace

// =============================================================================
// PlacementContext
// =============================================================================

namespace {

// The domains and binding order for one starting mask: each domain's mask
// restricted to it, its processor count, and (with per_core) its processors
// in binding order. Rank 0 of every core (cores by their lowest processor),
// then rank 1, and so on, ranks counted over the core's allowed processors
// only, so a mask that leaves one sibling of a core still puts that core in
// the first round. In the first domain the siblings of its first core come
// after everything else: thread 0 of every team, the calling thread, is bound
// to that core, and between regions it does the call's serial work there
// while the team's other threads wait by spinning. Without a coherent core reading covering every allowed
// processor there is no order and threads bind to whole domains.
std::shared_ptr<const DomainLayout> build_layout(const std::vector<unsigned long>& start_mask,
                                                 const std::vector<std::vector<std::size_t>>& domains) {
    auto out = std::make_shared<DomainLayout>();
    out->start_mask = start_mask;
    const std::size_t words = start_mask.size();
    const auto allowed = [&](std::size_t cpu) {
        const std::size_t w = cpu / kBitsPerWord;
        return w < words && (start_mask[w] & (1ul << (cpu % kBitsPerWord))) != 0;
    };
    std::vector<std::vector<std::size_t>> members;  // per kept domain, its allowed processors
    for (const std::vector<std::size_t>& d : domains) {
        std::vector<unsigned long> mask(words, 0);
        std::vector<std::size_t> here;
        for (const std::size_t cpu : d) {
            if (!allowed(cpu)) continue;
            mask[cpu / kBitsPerWord] |= 1ul << (cpu % kBitsPerWord);
            here.push_back(cpu);
        }
        if (here.empty()) continue;
        out->masks.push_back(std::move(mask));
        out->capacity.push_back(static_cast<int>(here.size()));
        members.push_back(std::move(here));
    }
    if (out->masks.size() < 2) return out;

    const std::vector<std::vector<std::size_t>>& cores = hw::core_processors();
    if (cores.empty()) return out;
    std::unordered_map<std::size_t, std::size_t> core_of;
    for (std::size_t c = 0; c < cores.size(); ++c) {
        for (const std::size_t cpu : cores[c]) core_of[cpu] = c;
    }
    std::vector<std::size_t> cpus;
    std::vector<int> first;
    for (const std::vector<std::size_t>& here : members) {
        std::vector<std::size_t> core_ids;
        std::unordered_map<std::size_t, std::vector<std::size_t>> by_core;
        for (const std::size_t cpu : here) {
            const auto it = core_of.find(cpu);
            if (it == core_of.end()) return out;
            std::vector<std::size_t>& list = by_core[it->second];
            if (list.empty()) core_ids.push_back(it->second);
            list.push_back(cpu);
        }
        first.push_back(static_cast<int>(cpus.size()));
        const std::vector<std::size_t>& callers = by_core[core_ids.front()];
        const bool callers_last = first.size() == 1;
        const std::size_t end =
            cpus.size() + here.size() - (callers_last ? callers.size() - 1 : 0);
        for (std::size_t rank = 0; cpus.size() < end; ++rank) {
            for (const std::size_t c : core_ids) {
                if (callers_last && rank > 0 && c == core_ids.front()) continue;
                const std::vector<std::size_t>& list = by_core[c];
                if (rank < list.size()) cpus.push_back(list[rank]);
            }
        }
        if (callers_last) cpus.insert(cpus.end(), callers.begin() + 1, callers.end());
    }
    out->cpus = std::move(cpus);
    out->first_cpu = std::move(first);
    out->per_core = true;
    return out;
}

// The groups of PlacementContext::groups. Within a group the processors are
// ordered as in a domain: one of every core, then the cores' SMT siblings, the
// siblings of the group's first core last, since thread 0 of the group's team
// is bound to that core and does its worker's serial work there.
std::vector<ProcessorGroup> build_groups(const DomainLayout& from, int per_domain) {
    const std::size_t domains = from.masks.size();
    const std::size_t per = static_cast<std::size_t>(per_domain);
    std::vector<ProcessorGroup> out(domains * per);
    if (!from.per_core) {
        if (per_domain != 1) return {};
        for (std::size_t d = 0; d < domains; ++d) {
            auto g = std::make_shared<DomainLayout>();
            g->start_mask = from.start_mask;
            g->masks = {from.masks[d]};
            g->capacity = {from.capacity[d]};
            out[d] = {std::move(g), from.capacity[d], 0};
        }
        return out;
    }
    std::unordered_map<std::size_t, std::size_t> core_of;
    const std::vector<std::vector<std::size_t>>& cores = hw::core_processors();
    for (std::size_t c = 0; c < cores.size(); ++c)
        for (const std::size_t cpu : cores[c]) core_of[cpu] = c;
    for (std::size_t d = 0; d < domains; ++d) {
        // The domain's cores in binding order, each with its processors.
        std::vector<std::vector<std::size_t>> members;
        std::unordered_map<std::size_t, std::size_t> slot;
        const std::size_t begin = static_cast<std::size_t>(from.first_cpu[d]);
        for (std::size_t i = begin; i < begin + static_cast<std::size_t>(from.capacity[d]); ++i) {
            const std::size_t cpu = from.cpus[i];
            const auto [it, added] = slot.try_emplace(core_of.at(cpu), members.size());
            if (added) members.emplace_back();
            members[it->second].push_back(cpu);
        }
        if (members.size() < per) return {};
        std::size_t next = 0;
        for (std::size_t j = 0; j < per; ++j) {
            const std::size_t count = members.size() / per + (j < members.size() % per ? 1 : 0);
            auto g = std::make_shared<DomainLayout>();
            g->start_mask = from.start_mask;
            for (std::size_t rank = 0, placed = 1; placed > 0; ++rank) {
                placed = 0;
                for (std::size_t c = next; c < next + count; ++c) {
                    if (rank < members[c].size()) ++placed;
                    if (rank < members[c].size() && (rank == 0 || c != next))
                        g->cpus.push_back(members[c][rank]);
                }
            }
            g->cpus.insert(g->cpus.end(), members[next].begin() + 1, members[next].end());
            std::vector<unsigned long> mask(from.start_mask.size(), 0);
            for (const std::size_t cpu : g->cpus) mask[cpu / kBitsPerWord] |= 1ul << (cpu % kBitsPerWord);
            g->masks = {std::move(mask)};
            const int processors = static_cast<int>(g->cpus.size());
            g->capacity = {processors};
            g->first_cpu = {0};
            g->per_core = true;
            out[j * domains + d] = {std::move(g), processors, static_cast<int>(count)};
            next += count;
        }
    }
    return out;
}

// The last layout built, reused while the starting mask stays the same, so a
// call pays for the topology walk once per process and not on every run.
std::shared_ptr<const DomainLayout> layout_for(const std::vector<unsigned long>& start_mask,
                                               const std::vector<std::vector<std::size_t>>& domains) {
    static std::mutex m;
    static std::shared_ptr<const DomainLayout> last;
    std::lock_guard<std::mutex> lock(m);
    if (!last || last->start_mask != start_mask) last = build_layout(start_mask, domains);
    return last;
}

}  // namespace

PlacementContext::PlacementContext(bool enabled) {
    if (!enabled) {
        status_ = PlacementStatus::Off;
        return;
    }
#if defined(__linux__) && defined(_OPENMP)
    if (omp_in_parallel() != 0) {
        status_ = PlacementStatus::InsideParallelRegion;
        return;
    }
    if (omp_get_proc_bind() != omp_proc_bind_false) {
        status_ = PlacementStatus::CallerBinding;
        return;
    }
    const std::vector<std::vector<std::size_t>>& domains = hw::llc_domains();
    if (domains.empty() || !read_mask(start_mask_)) {
        status_ = PlacementStatus::Unavailable;
        return;
    }
    layout_ = layout_for(start_mask_, domains);
    if (layout_->masks.size() < 2) {
        status_ = PlacementStatus::OneDomain;
        layout_.reset();
        return;
    }
    epoch_ = g_next_epoch.fetch_add(1, std::memory_order_relaxed);
    status_ = PlacementStatus::Placed;
#else
    status_ = PlacementStatus::Unavailable;
#endif
}

PlacementContext::PlacementContext(const PlacementContext& parent, const ProcessorGroup& group)
    : status_(PlacementStatus::Placed),
      epoch_(g_next_epoch.fetch_add(1, std::memory_order_relaxed)),
      layout_(group.layout),
      start_mask_(parent.start_mask_) {}

std::vector<ProcessorGroup> PlacementContext::groups(int per_domain) const {
    if (!layout_ || per_domain < 1) return {};
    // The last cut made, kept with the layout it was made from: a run with a
    // split shot loop asks for the same groups every time, and a worker's kept
    // binding is recognised by its group's layout.
    static std::mutex m;
    static std::shared_ptr<const DomainLayout> cut_from;
    static int cut_into = 0;
    static std::vector<ProcessorGroup> kept;
    std::lock_guard<std::mutex> lock(m);
    if (cut_from != layout_ || cut_into != per_domain) {
        kept = build_groups(*layout_, per_domain);
        cut_from = layout_;
        cut_into = per_domain;
    }
    return kept;
}

PlacementContext::~PlacementContext() {
#if defined(__linux__)
    if (caller_bound_) (void)set_mask(0, start_mask_);
#endif
}

void PlacementContext::count_threads(TeamLayout layout, int threads, int* counts) const noexcept {
    const std::vector<int>& capacity = layout_->capacity;
    const int domains = static_cast<int>(capacity.size());
    std::fill(counts, counts + domains, 0);
    int rest = threads;
    if (layout == TeamLayout::Packed) {
        for (int d = 0; d < domains && rest > 0; ++d) {
            counts[d] = std::min(capacity[static_cast<std::size_t>(d)], rest);
            rest -= counts[d];
        }
    } else {
        bool room = true;
        while (rest > 0 && room) {
            room = false;
            for (int d = 0; d < domains && rest > 0; ++d) {
                if (counts[d] < capacity[static_cast<std::size_t>(d)]) {
                    ++counts[d];
                    --rest;
                    room = true;
                }
            }
        }
    }
    // A team larger than the processors in the mask: the rest go round the
    // domains in turn.
    for (int i = 0; rest > 0; ++i, --rest) ++counts[i % domains];
}

int PlacementContext::target_of(TeamLayout layout, int t, int threads) const noexcept {
    if (layout == TeamLayout::Unplaced || !layout_) return -1;
    const std::vector<int>& capacity = layout_->capacity;
    std::vector<int>& counts = t_counts;
    if (counts.size() < capacity.size()) counts.resize(capacity.size());
    count_threads(layout, threads, counts.data());
    std::size_t d = 0;
    int start = 0;
    for (; d + 1 < capacity.size() && t >= start + counts[d]; ++d) start += counts[d];
    const int slot = t - start;
    if (layout_->per_core && slot < capacity[d])
        return static_cast<int>(capacity.size()) + layout_->first_cpu[d] + slot;
    return static_cast<int>(d);
}

int PlacementContext::domain_threads() const noexcept {
    if (!layout_) return 0;
    return *std::max_element(layout_->capacity.begin(), layout_->capacity.end());
}

bool PlacementContext::layouts_differ(int threads) const noexcept {
    if (!layout_) return false;
    std::vector<int> packed(layout_->capacity.size()), spread(layout_->capacity.size());
    count_threads(TeamLayout::Packed, threads, packed.data());
    count_threads(TeamLayout::Spread, threads, spread.data());
    return packed != spread;
}

int PlacementContext::parking_of(const TeamChoice& team, int i) const noexcept {
    if (team.layout == TeamLayout::Unplaced || !layout_) return -1;
    const std::vector<int>& capacity = layout_->capacity;
    std::vector<int>& counts = t_counts;
    if (counts.size() < capacity.size()) counts.resize(capacity.size());
    count_threads(team.layout, team.threads, counts.data());
    int free = 0;
    for (std::size_t d = 0; d < capacity.size(); ++d)
        if (counts[d] == 0) free += capacity[d];
    if (free == 0) return -1;
    int slot = i % free;
    for (std::size_t d = 0; d < capacity.size(); ++d) {
        if (counts[d] != 0) continue;
        if (slot < capacity[d])
            return layout_->per_core ? static_cast<int>(capacity.size()) + layout_->first_cpu[d] + slot
                                     : static_cast<int>(d);
        slot -= capacity[d];
    }
    return -1;
}

// The mask `target` stands for and the one processor it holds (*cpu, or -1).
// False when there is no memory for it.
bool PlacementContext::mask_of(int target, std::vector<unsigned long>& mask, int* cpu) const noexcept {
    const std::size_t domains = layout_->masks.size();
    *cpu = -1;
    try {
        if (target < 0) {
            mask = start_mask_;
        } else if (static_cast<std::size_t>(target) < domains) {
            mask = layout_->masks[static_cast<std::size_t>(target)];
        } else {
            const std::size_t c = layout_->cpus[static_cast<std::size_t>(target) - domains];
            mask.assign(start_mask_.size(), 0);
            mask[c / kBitsPerWord] = 1ul << (c % kBitsPerWord);
            *cpu = static_cast<int>(c);
        }
    } catch (...) {
        return false;
    }
    return true;
}

void PlacementContext::bind_caller(int target) noexcept {
#if defined(__linux__)
    int cpu = -1;
    bool ok = mask_of(target, t_mask, &cpu);
    if (ok && cpu >= 0) {
        std::lock_guard<std::mutex> lock(bindings_mutex());
        ok = vacate(cpu, nullptr);
    }
    if (ok && set_mask(0, t_mask)) {
        caller_bound_ = target >= 0;
        return;
    }
    failures_.fetch_add(1, std::memory_order_relaxed);
#else
    (void)target;
#endif
}

void PlacementContext::bind_worker(int target, bool first_in_call) noexcept {
#if defined(__linux__)
    Worker& w = this_worker();
    const bool seen = w.seen;
    w.seen = true;
    const int where = w.where.load(std::memory_order_acquire);
    if (target < 0 && where == kFree && seen) return;
    int cpu = -1;
    if (!mask_of(target, t_mask, &cpu)) {
        failures_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // Where it already is: nothing to ask, unless something outside the
    // library has moved the thread since.
    if (cpu >= 0 && where == cpu && w.layout == layout_ && (!first_in_call || ::sched_getcpu() == cpu))
        return;
    t_may_hold_binding = true;
    std::lock_guard<std::mutex> lock(bindings_mutex());
    bool ok = cpu < 0 || vacate(cpu, &w);
    if (ok && cpu >= 0) {
        // Recorded before the bind: a binding with no record could not be
        // released when another thread needs the processor.
        try {
            workers_by_cpu()[cpu] = &w;
        } catch (...) {
            ok = false;
        }
    }
    if (ok && set_mask(0, t_mask)) {
        if (w.where.load(std::memory_order_relaxed) != cpu) forget(w);
        if (target >= 0) {
            w.layout = layout_;
            w.where.store(cpu >= 0 ? cpu : kWholeDomain, std::memory_order_release);
        }
        return;
    }
    if (cpu >= 0 && w.where.load(std::memory_order_relaxed) != cpu) {
        const auto it = workers_by_cpu().find(cpu);
        if (it != workers_by_cpu().end() && it->second == &w) workers_by_cpu().erase(it);
    }
    failures_.fetch_add(1, std::memory_order_relaxed);
#else
    (void)target;
    (void)first_in_call;
#endif
}

void release_kept_binding() noexcept {
#if defined(__linux__)
    Worker& w = this_worker();
    if (w.where.load(std::memory_order_acquire) == kFree) return;
    std::lock_guard<std::mutex> lock(bindings_mutex());
    if (w.where.load(std::memory_order_relaxed) == kFree) return;
    // Refused, it stays recorded and is asked again in the next region.
    if (set_mask(0, w.layout->start_mask)) forget(w);
#endif
}

// =============================================================================
// enter_region_placed
// =============================================================================
namespace {

// Takes the calling thread, number `t` of its team, to `want`
// (PlacementContext::target_of) unless this call last took it there. Thread 0
// of a region opened outside any other is the thread that made the call.
void bind_if_moved(PlacementContext& c, int t, int want) noexcept {
    Bound& b = t_bound;
    const bool first = b.epoch != c.epoch();
    if (!first && b.target == want) return;
    b.epoch = c.epoch();
    b.target = want;
    if (t != 0) c.bind_worker(want, first);
    else if (!first || want >= 0) c.bind_caller(want);
}

}  // namespace

// Only a region opened outside any other is placed: a nested region runs on
// the thread that opened it, which belongs to its outer team's layout.
void enter_region_placed(const RegionPlacement& region) noexcept {
#ifdef _OPENMP
    if (omp_get_level() != 1) return;
    PlacementContext& c = *region.context;
    const int t = omp_get_thread_num();
    bind_if_moved(c, t, c.target_of(region.layout, t, omp_get_num_threads()));
#else
    (void)region;
#endif
}

// =============================================================================
// park_leftover_workers
// =============================================================================
bool leftover_workers_can_park(const TeamChoice& next) noexcept {
#ifdef _OPENMP
    if (next.threads >= omp_get_max_threads()) return true;
    return placement_in_force() && t_placement->parking_of(next, 0) >= 0;
#else
    (void)next;
    return true;
#endif
}

bool park_leftover_workers(const TeamChoice& next) noexcept {
#ifdef _OPENMP
    if (!leftover_workers_can_park(next)) return false;
    const int limit = omp_get_max_threads();
    if (next.threads >= limit) return true;
    PlacementContext& c = *t_placement;
#pragma omp parallel num_threads(limit)
    {
        const int t = omp_get_thread_num();
        if (t >= next.threads) bind_if_moved(c, t, c.parking_of(next, t - next.threads));
    }
    return true;
#else
    (void)next;
    return true;
#endif
}

// =============================================================================
// ScopedPlacement
// =============================================================================

ScopedPlacement::ScopedPlacement(ThreadPlacement option)
    : context_(std::make_unique<PlacementContext>(option == ThreadPlacement::Auto)),
      previous_(t_placement) {
    t_placement = context_.get();
}

ScopedPlacement::~ScopedPlacement() { t_placement = previous_; }

void ScopedPlacement::fill_report(ExecutionReport& report, bool grain_rule, bool pinned_costs) const {
    PlacementStatus s = context_->status();
    if (s == PlacementStatus::Placed && grain_rule) s = PlacementStatus::GrainRule;
    else if (s == PlacementStatus::Placed && pinned_costs) s = PlacementStatus::PinnedCosts;
    report.placement = s;
    report.placement_failures = context_->failures();
    report.placement_per_core = s == PlacementStatus::Placed && context_->per_core();
}

}  // namespace detail
}  // namespace lindblad
