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

// Where the calling thread was last bound: the call (epoch) and the domain
// (-1 for the call's starting mask).
struct Bound {
    std::uint64_t epoch = 0;
    int domain = -1;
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

}  // namespace

// =============================================================================
// PlacementContext
// =============================================================================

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
    const std::size_t words = start_mask_.size();
    for (const std::vector<std::size_t>& d : domains) {
        std::vector<unsigned long> mask(words, 0);
        int count = 0;
        for (const std::size_t cpu : d) {
            const std::size_t w = cpu / kBitsPerWord;
            const unsigned long bit = 1ul << (cpu % kBitsPerWord);
            if (w < words && (start_mask_[w] & bit) != 0) {
                mask[w] |= bit;
                ++count;
            }
        }
        if (count == 0) continue;
        domain_masks_.push_back(std::move(mask));
        capacity_.push_back(count);
    }
    if (domain_masks_.size() < 2) {
        status_ = PlacementStatus::OneDomain;
        domain_masks_.clear();
        capacity_.clear();
        return;
    }
    mask_bytes_ = words * sizeof(unsigned long);
    epoch_ = g_next_epoch.fetch_add(1, std::memory_order_relaxed);
    status_ = PlacementStatus::Placed;
#else
    status_ = PlacementStatus::Unavailable;
#endif
}

PlacementContext::~PlacementContext() { restore(); }

void PlacementContext::count_threads(TeamLayout layout, int threads, int* counts) const noexcept {
    const int domains = static_cast<int>(capacity_.size());
    std::fill(counts, counts + domains, 0);
    int rest = threads;
    if (layout == TeamLayout::Packed) {
        for (int d = 0; d < domains && rest > 0; ++d) {
            counts[d] = std::min(capacity_[static_cast<std::size_t>(d)], rest);
            rest -= counts[d];
        }
    } else {
        bool room = true;
        while (rest > 0 && room) {
            room = false;
            for (int d = 0; d < domains && rest > 0; ++d) {
                if (counts[d] < capacity_[static_cast<std::size_t>(d)]) {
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

int PlacementContext::domain_of(TeamLayout layout, int t, int threads) const noexcept {
    if (layout == TeamLayout::Unplaced || capacity_.empty()) return -1;
    std::vector<int>& counts = t_counts;
    if (counts.size() < capacity_.size()) counts.resize(capacity_.size());
    count_threads(layout, threads, counts.data());
    int end = 0;
    for (std::size_t d = 0; d < capacity_.size(); ++d) {
        end += counts[d];
        if (t < end) return static_cast<int>(d);
    }
    return static_cast<int>(capacity_.size()) - 1;
}

bool PlacementContext::layouts_differ(int threads) const noexcept {
    if (capacity_.empty()) return false;
    std::vector<int> packed(capacity_.size()), spread(capacity_.size());
    count_threads(TeamLayout::Packed, threads, packed.data());
    count_threads(TeamLayout::Spread, threads, spread.data());
    return packed != spread;
}

bool PlacementContext::bind_calling_thread(int domain, bool first_in_call) noexcept {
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
    const std::vector<unsigned long>& mask =
        domain >= 0 ? domain_masks_[static_cast<std::size_t>(domain)] : start_mask_;
    if (set_mask(0, mask)) return true;
    failures_.fetch_add(1, std::memory_order_relaxed);
    return false;
#else
    (void)domain;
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
// Only a region opened outside any other is placed: a nested region runs on
// the thread that opened it, which belongs to its outer team's layout.
void enter_region_placed(const RegionPlacement& region) noexcept {
#ifdef _OPENMP
    if (omp_get_level() != 1) return;
    PlacementContext& c = *region.context;
    const int want = c.domain_of(region.layout, omp_get_thread_num(), omp_get_num_threads());
    Bound& b = t_bound;
    const bool first = b.epoch != c.epoch();
    if (first) {
        if (want < 0) return;  // never bound in this call, and none asked for
    } else if (b.domain == want) {
        return;
    }
    b.epoch = c.epoch();
    b.domain = want;
    c.bind_calling_thread(want, first);
#else
    (void)region;
#endif
}

// =============================================================================
// ScopedPlacement
// =============================================================================

ScopedPlacement::ScopedPlacement(ThreadPlacement option)
    : context_(std::make_unique<PlacementContext>(option == ThreadPlacement::Automatic)),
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
}

}  // namespace detail
}  // namespace lindblad
