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

// Threads bound by a call that has not ended, with the mask each goes back to
// and how many such calls bound it.
struct Held {
    std::vector<unsigned long> mask;
    int calls = 0;
};
std::mutex& held_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<long, Held>& held() {
    static std::unordered_map<long, Held> h;
    return h;
}

#endif

// Scratch for a layout's per-domain counts, per thread, so entering a region
// allocates nothing after the first time.
thread_local std::vector<int> t_counts;

// Scratch for a one-processor mask, per thread.
thread_local std::vector<unsigned long> t_one_cpu;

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

PlacementContext::~PlacementContext() { restore(); }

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

bool PlacementContext::bind_calling_thread(int target, bool first_in_call) noexcept {
#if defined(__linux__)
    const long tid = this_thread_id();
    if (first_in_call) {
        try {
            {
                std::lock_guard<std::mutex> lock(held_mutex());
                Held& h = held()[tid];
                if (h.calls++ == 0) h.mask = start_mask_;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            touched_.push_back(tid);
        } catch (...) {
            // No memory for the record: the thread is left as it is, so there
            // is nothing to restore.
            failures_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    const std::size_t domains = layout_->masks.size();
    bool ok = false;
    if (target < 0) {
        ok = set_mask(0, start_mask_);
    } else if (static_cast<std::size_t>(target) < domains) {
        ok = set_mask(0, layout_->masks[static_cast<std::size_t>(target)]);
    } else {
        // One processor: the mask is built in this thread's scratch, so a
        // bind allocates nothing after the thread's first.
        const std::size_t cpu = layout_->cpus[static_cast<std::size_t>(target) - domains];
        std::vector<unsigned long>& one = t_one_cpu;
        one.assign(start_mask_.size(), 0);
        one[cpu / kBitsPerWord] = 1ul << (cpu % kBitsPerWord);
        ok = set_mask(0, one);
    }
    if (ok) return true;
    failures_.fetch_add(1, std::memory_order_relaxed);
    return false;
#else
    (void)target;
    (void)first_in_call;
    return false;
#endif
}

void PlacementContext::restore() noexcept {
#if defined(__linux__)
    if (touched_.empty()) return;
    std::lock_guard<std::mutex> lock(held_mutex());
    for (const long tid : touched_) {
        auto it = held().find(tid);
        if (it == held().end()) continue;
        if (--it->second.calls > 0) continue;
        // A thread that has ended since cannot be restored and needs no
        // restoring.
        if (!set_mask(tid, it->second.mask) && errno != ESRCH)
            failures_.fetch_add(1, std::memory_order_relaxed);
        held().erase(it);
    }
    touched_.clear();
#endif
}

// =============================================================================
// enter_region_placed
// =============================================================================
namespace {

// Binds the calling thread to `want` (PlacementContext::target_of) unless this
// call last bound it there.
void bind_if_moved(PlacementContext& c, int want) noexcept {
    Bound& b = t_bound;
    const bool first = b.epoch != c.epoch();
    if (first) {
        if (want < 0) return;  // never bound in this call, and none asked for
    } else if (b.target == want) {
        return;
    }
    b.epoch = c.epoch();
    b.target = want;
    c.bind_calling_thread(want, first);
}

}  // namespace

// Only a region opened outside any other is placed: a nested region runs on
// the thread that opened it, which belongs to its outer team's layout.
void enter_region_placed(const RegionPlacement& region) noexcept {
#ifdef _OPENMP
    if (omp_get_level() != 1) return;
    PlacementContext& c = *region.context;
    bind_if_moved(c, c.target_of(region.layout, omp_get_thread_num(), omp_get_num_threads()));
#else
    (void)region;
#endif
}

// =============================================================================
// park_leftover_workers
// =============================================================================
void park_leftover_workers(const TeamChoice& next) noexcept {
#ifdef _OPENMP
    if (!placement_in_force()) return;
    PlacementContext& c = *t_placement;
    const int limit = omp_get_max_threads();
    if (next.threads >= limit || c.parking_of(next, 0) < 0) return;
#pragma omp parallel num_threads(limit)
    {
        const int t = omp_get_thread_num();
        if (t >= next.threads) bind_if_moved(c, c.parking_of(next, t - next.threads));
    }
#else
    (void)next;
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
