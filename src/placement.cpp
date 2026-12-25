// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/detail/placement.hpp"

#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <numeric>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <cerrno>
#include <ctime>
#include <fcntl.h>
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

// Whether the calling thread is on a processor of `mask` now. No system call.
bool runs_within(const std::vector<unsigned long>& mask) noexcept {
    const int cpu = ::sched_getcpu();
    if (cpu < 0) return false;
    const std::size_t c = static_cast<std::size_t>(cpu);
    return c / kBitsPerWord < mask.size() && ((mask[c / kBitsPerWord] >> (c % kBitsPerWord)) & 1ul) != 0;
}

bool set_mask(long tid, const std::vector<unsigned long>& mask) noexcept {
    return ::sched_setaffinity(static_cast<pid_t>(tid), mask.size() * sizeof(unsigned long),
                               reinterpret_cast<const cpu_set_t*>(mask.data())) == 0;
}

// An OpenMP worker's kept binding. `where` is written under bindings_mutex()
// and read by its own thread without it.
//   where   the processor (>= 0), domain d of the layout whole
//           (kWholeDomain - d), or kFree
//   layout  the layout it was bound under
//   given   what a release gives back while the worker is bound, and once it
//           is free the mask the library gave it; empty where the library has
//           given it none, or something else has moved it off that one. Written
//           by the worker's own thread only: under bindings_mutex() while it
//           is bound, since vacate reads it then, and freely while `where` is
//           kFree, when no other thread knows the worker.
constexpr int kFree = -1;
constexpr int kWholeDomain = -2;
struct Worker {
    Worker();
    ~Worker();
    long tid = 0;
    bool seen = false;
    std::atomic<int> where{kFree};
    std::shared_ptr<const DomainLayout> layout;
    std::vector<unsigned long> given;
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
    // Released last: the worker may write its `given` once it reads this.
    w.where.store(kFree, std::memory_order_release);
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
    if (!set_mask(other.tid, other.given)) return false;
    forget(other);
    return true;
}

// Takes the calling thread, a worker that holds no binding, from the mask the
// library gave it to `mask`. One the library gave none, or that something else
// has put on another mask since, stays where it is. System calls only where the
// two masks differ. False when the operating system refused.
bool follow(Worker& w, const std::vector<unsigned long>& mask) noexcept {
    if (w.given.empty() || w.given == mask) return true;
    thread_local std::vector<unsigned long> own;
    try {
        if (!read_mask(own)) return false;
        if (own != mask) {
            if (own != w.given) {
                w.given.clear();
                return true;
            }
            if (!set_mask(0, mask)) return false;
        }
        w.given = mask;
    } catch (...) {
        return false;
    }
    return true;
}

// The mask the calling thread had before the placed call it is in bound it, or
// null while no call has it bound.
thread_local const std::vector<unsigned long>* t_unbound_mask = nullptr;

// How long the calling thread has run and has waited for a processor, from its
// own schedstat file, kept open since a read then costs half a microsecond. A
// process made by fork opens its own: an inherited one names the parent's
// thread.
class OwnTimes {
public:
    ~OwnTimes() { close(); }
    // False when the file cannot be read, or reports nothing: a kernel that
    // does not keep the figures writes zeros, and a thread that asks has run.
    bool read(double* ran, double* waited) noexcept {
        if (const pid_t now = ::getpid(); fd_ < 0 || now != owner_) {
            close();
            fd_ = ::open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
            owner_ = now;
        }
        if (fd_ < 0) return false;
        char text[96];
        const ssize_t n = ::pread(fd_, text, sizeof text - 1, 0);
        if (n <= 0) return false;
        text[n] = '\0';
        char* end = nullptr;
        const unsigned long long run_ns = std::strtoull(text, &end, 10);
        if (end == text || run_ns == 0) return false;
        const char* const second = end;
        const unsigned long long wait_ns = std::strtoull(second, &end, 10);
        if (end == second) return false;
        *ran = static_cast<double>(run_ns) * 1e-9;
        *waited = static_cast<double>(wait_ns) * 1e-9;
        return true;
    }

private:
    void close() noexcept {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    int fd_ = -1;
    pid_t owner_ = 0;
};
thread_local OwnTimes t_times;
thread_local BlockedWatch t_watch;

bool waiting_is_reported() {
    static const bool reported = [] {
        double ran = 0.0, waited = 0.0;
        return t_times.read(&ran, &waited);
    }();
    return reported;
}

// The scheduler tick's time: a few nanoseconds to read, once before every
// region, and as fine as the tick (1 to 10 ms).
double coarse_seconds() noexcept {
    timespec t{};
    (void)::clock_gettime(CLOCK_MONOTONIC_COARSE, &t);
    return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec) * 1e-9;
}

#endif

thread_local Seat t_seat;

// Scratch for a layout's per-domain counts, per thread, so entering a region
// allocates nothing after the first time.
thread_local std::vector<int> t_counts;

// Scratch for the mask of a bind, per thread, and for the mask that a release
// of the worker is to give back after it.
thread_local std::vector<unsigned long> t_mask;
thread_local std::vector<unsigned long> t_given;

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
// the first round. The domains are filled from place `home` on, of those the
// mask offers, and the others follow in turn. In the first domain filled the
// siblings of its first core come after everything else: thread 0 of every
// team, the calling thread, is bound to that core, and between regions it does
// the call's serial work there while the team's other threads wait by
// spinning. Without a coherent core reading covering every allowed processor
// there is no order and threads bind to whole domains.
std::shared_ptr<const DomainLayout> build_layout(const std::vector<unsigned long>& start_mask,
                                                 const std::vector<std::vector<std::size_t>>& domains,
                                                 int home) {
    auto out = std::make_shared<DomainLayout>();
    out->start_mask = start_mask;
    const std::size_t words = start_mask.size();
    const auto allowed = [&](std::size_t cpu) {
        const std::size_t w = cpu / kBitsPerWord;
        return w < words && (start_mask[w] & (1ul << (cpu % kBitsPerWord))) != 0;
    };
    std::vector<std::vector<std::size_t>> members;  // per kept domain, its allowed processors
    std::vector<int> offered;
    for (std::size_t d = 0; d < domains.size(); ++d)
        if (std::any_of(domains[d].begin(), domains[d].end(), allowed))
            offered.push_back(static_cast<int>(d));
    if (!offered.empty())
        std::rotate(offered.begin(),
                    offered.begin() + home % static_cast<std::ptrdiff_t>(offered.size()), offered.end());
    out->numbers = offered;
    for (const int number : offered) {
        const std::vector<std::size_t>& d = domains[static_cast<std::size_t>(number)];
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
    std::vector<std::size_t> widths;  // physical cores per domain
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
        widths.push_back(core_ids.size());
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
    const std::vector<std::size_t>& ratings = hw::processor_ratings();
    for (const std::vector<std::size_t>& here : members) {
        double sum = 0.0;
        for (const std::size_t cpu : here)
            sum += cpu < ratings.size() ? static_cast<double>(ratings[cpu]) : 0.0;
        out->ratings.push_back(sum / static_cast<double>(here.size()));
    }
    const std::vector<std::size_t>& bytes = hw::llc_domain_bytes();
    out->alike = bytes.size() == domains.size();
    for (std::size_t i = 1; out->alike && i < members.size(); ++i)
        out->alike = out->capacity[i] == out->capacity[0] && widths[i] == widths[0] &&
                     bytes[static_cast<std::size_t>(offered[i])] ==
                         bytes[static_cast<std::size_t>(offered[0])];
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

// The layouts of the last starting mask, one for each home asked for, reused
// while the mask stays the same, so a call pays for the topology walk once per
// process and not on every run.
std::shared_ptr<const DomainLayout> layout_for(const std::vector<unsigned long>& start_mask,
                                               const std::vector<std::vector<std::size_t>>& domains,
                                               int home) {
    static std::mutex m;
    static std::map<int, std::shared_ptr<const DomainLayout>> last;
    std::lock_guard<std::mutex> lock(m);
    if (!last.empty() && last.begin()->second->start_mask != start_mask) last.clear();
    std::shared_ptr<const DomainLayout>& layout = last[home];
    if (!layout) {
        try {
            layout = build_layout(start_mask, domains, home);
        } catch (...) {
            last.erase(home);
            throw;
        }
    }
    return layout;
}

// How long the workers of ended threads may still spin (SPIN_GRACE_MAX_SECONDS).
double spin_grace() {
    return std::min(worker_spin_seconds().value_or(0.0), SPIN_GRACE_MAX_SECONDS);
}

#if defined(__linux__)
// The place, in `layout`'s filling order, of the domain a calling thread
// starts on: the fastest by rating, the one it is running in where several
// share the best (or none has a rating). 0 where the domains are not alike.
int first_choice(const DomainLayout& layout) {
    if (!layout.alike) return 0;
    const double best = *std::max_element(layout.ratings.begin(), layout.ratings.end());
    const int cpu = ::sched_getcpu();
    int choice = -1;
    for (std::size_t d = 0; d < layout.masks.size(); ++d) {
        if (layout.ratings[d] < best) continue;
        if (choice < 0) choice = static_cast<int>(d);
        const std::size_t c = static_cast<std::size_t>(std::max(cpu, 0));
        if (cpu >= 0 && c / kBitsPerWord < layout.masks[d].size() &&
            ((layout.masks[d][c / kBitsPerWord] >> (c % kBitsPerWord)) & 1ul) != 0)
            return static_cast<int>(d);
    }
    return choice;
}
#endif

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
    if (t_seat.start_mask != start_mask_) {
        const std::shared_ptr<const DomainLayout> plain = layout_for(start_mask_, domains, 0);
        Seat fresh;
        fresh.start_mask = start_mask_;
        fresh.home = first_choice(*plain);
        t_seat = std::move(fresh);
    }
    seat_ = &t_seat;
    layout_ = layout_for(start_mask_, domains, seat_->home);
    if (layout_->masks.size() < 2) {
        status_ = PlacementStatus::OneDomain;
        layout_.reset();
        return;
    }
    if (!waiting_is_reported()) {
        status_ = PlacementStatus::Unavailable;
        layout_.reset();
        return;
    }
    released_ = gave_way_ = seat_->way.released();
    epoch_ = g_next_epoch.fetch_add(1, std::memory_order_relaxed);
    status_ = PlacementStatus::Placed;
#else
    status_ = PlacementStatus::Unavailable;
#endif
}

PlacementContext::PlacementContext(const PlacementContext& parent, const ProcessorGroup& group)
    : status_(PlacementStatus::Placed),
      epoch_(g_next_epoch.fetch_add(1, std::memory_order_relaxed)),
      confined_(true),
      grace_(GRACE_SECONDS + spin_grace()),
      released_(parent.released_),
      gave_way_(parent.released_),
      layout_(group.layout),
      start_mask_(parent.start_mask_) {}

// =============================================================================
// GiveWay
// =============================================================================

GiveWay::Step GiveWay::blocked(double now, bool can_move, bool prefers) noexcept {
    // Blocked where it went to: the wait set when it left still counts.
    if (!away_) {
        const bool lasted = wait_ == 0.0 || now - bound_ >= wait_;
        wait_ = lasted ? REBIND_SECONDS : std::min(2.0 * wait_, REBIND_MAX_SECONDS);
    }
    again_ = now + wait_;
    const bool move = can_move && !away_ && now - moved_ >= REBIND_SECONDS;
    if (move) moved_ = now;
    away_ = move && prefers;
    released_ = !move;
    return move ? Step::Move : Step::Release;
}

bool GiveWay::back(double now) noexcept {
    if ((!released_ && !away_) || now < again_) return false;
    released_ = away_ = false;
    bound_ = now;
    return true;
}

// =============================================================================
// Giving way
// =============================================================================
// Only the thread a context belongs to changes it, and only between regions:
// the threads of the next region read the change after the region has started.
// The new epoch makes each of them compare its place again.

bool PlacementContext::before_region() noexcept {
#if defined(__linux__)
    // A nested region opens on the thread of an outer team and places nothing.
    if (omp_get_level() != 0) return false;
    const int found = found_.load(std::memory_order_relaxed);
    const double now = coarse_seconds();
    if (found != kNone) {
        found_.store(kNone, std::memory_order_relaxed);
        if (!released_) give_way(found == kFitsOne && layout_->alike && !confined_, now);
    }
    if (now - seat_->looked < WATCH_SECONDS) return false;
    seat_->looked = now;
    ++seat_->looks;
    // A split worker stays as it is for as long as it lives.
    if (confined_ || !seat_->way.back(now)) return !released_ && !holds_;
    released_ = false;
    seat_->home = (seat_->home + first_choice(*layout_)) % static_cast<int>(layout_->masks.size());
    settle_in();
    return false;
#else
    return false;
#endif
}

void PlacementContext::give_way(bool can_move, double now) noexcept {
    const bool prefers = can_move && layout_->ratings[0] > layout_->ratings[1];
    if (seat_->way.blocked(now, can_move, prefers) == GiveWay::Step::Release) {
        release();
        return;
    }
    ++moves_;
    seat_->home = (seat_->home + 1) % static_cast<int>(layout_->masks.size());
    settle_in();
}

void PlacementContext::settle_in() noexcept {
    try {
        layout_ = layout_for(start_mask_, hw::llc_domains(), seat_->home);
        epoch_ = g_next_epoch.fetch_add(1, std::memory_order_relaxed);
        ++seat_->looks;  // a gap: every thread's count starts over
        seat_->split_ran = seat_->split_waited = 0.0;
    } catch (...) {
        // No memory for the layout: the call runs unbound, the next asks again.
        release();
    }
}

void PlacementContext::release() noexcept {
    ++releases_;
    released_ = gave_way_ = true;
    epoch_ = g_next_epoch.fetch_add(1, std::memory_order_relaxed);
#if defined(__linux__)
    if (caller_bound_) {
        if (!set_mask(0, start_mask_)) failures_.fetch_add(1, std::memory_order_relaxed);
        t_unbound_mask = nullptr;
    }
    caller_bound_ = false;
#endif
}

void PlacementContext::rest_watch() noexcept {
#if defined(__linux__)
    seat_->looked = coarse_seconds() + spin_grace();
    ++seat_->looks;  // a gap: every thread's count starts over
#endif
}

void PlacementContext::look(int target, TeamLayout layout, int threads) noexcept {
#if defined(__linux__)
    const int first = static_cast<int>(layout_->masks.size());
    double ran = 0.0, waited = 0.0;
    if (target < first || threads >= processors() || !t_times.read(&ran, &waited)) return;
    const int cpu = static_cast<int>(layout_->cpus[static_cast<std::size_t>(target - first)]);
    if (!t_watch.goes_on(cpu, seat_->looks)) {
        t_watch.restart(cpu, ran, waited);
        return;
    }
    if (!t_watch.look(ran, waited, grace_)) {
        if (!confined_) return;
        const std::lock_guard<std::mutex> lock(delayed_mutex_);
        if (const double wait = waited - t_watch.waited_from(); wait > delayed_waited_) {
            delayed_waited_ = wait;
            delayed_ran_ = ran - t_watch.ran_from();
        }
        return;
    }
    const bool one = layout == TeamLayout::Packed && threads <= layout_->capacity.front();
    found_.store(one ? kFitsOne : kSpans, std::memory_order_relaxed);
#else
    (void)target;
    (void)layout;
    (void)threads;
#endif
}

void PlacementContext::absorb(const std::vector<std::unique_ptr<PlacementContext>>& workers) noexcept {
    bool gave_way = false;
    const PlacementContext* delayed = nullptr;
    for (const std::unique_ptr<PlacementContext>& w : workers) {
        failures_.fetch_add(w->failures(), std::memory_order_relaxed);
        gave_way = gave_way || w->releases() > 0;
        if (delayed == nullptr || w->delayed_waited_ > delayed->delayed_waited_) delayed = w.get();
    }
#if defined(__linux__)
    if (released_ || delayed == nullptr) return;
    const double now = coarse_seconds();
    rest_watch();
    seat_->split_ran += delayed->delayed_ran_;
    seat_->split_waited += delayed->delayed_waited_;
    const double total = seat_->split_ran + seat_->split_waited;
    if (total >= SPLIT_WINDOW_SECONDS) {
        gave_way = gave_way || seat_->split_waited >= BLOCKED_SHARE * total;
        seat_->split_ran = seat_->split_waited = 0.0;
    }
    if (gave_way) give_way(false, now);
#endif
}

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
    if (caller_bound_) {
        (void)set_mask(0, start_mask_);
        t_unbound_mask = nullptr;
    }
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
    if (layout == TeamLayout::Unplaced || !layout_ || released_) return -1;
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

int PlacementContext::processors() const noexcept {
    if (!layout_) return 0;
    return std::accumulate(layout_->capacity.begin(), layout_->capacity.end(), 0);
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

int PlacementContext::parking_of(const TeamChoice& team, int i, int over) const noexcept {
    if (team.layout == TeamLayout::Unplaced || !layout_ || released_) return -1;
    const std::vector<int>& capacity = layout_->capacity;
    std::vector<int>& counts = t_counts;
    if (counts.size() < capacity.size()) counts.resize(capacity.size());
    count_threads(team.layout, team.threads, counts.data());
    int free = 0;
    for (std::size_t d = 0; d < capacity.size(); ++d)
        if (counts[d] == 0) free += capacity[d];
    if (free == 0) return -1;
    // With more workers than processors, an even share of them to every
    // processor's place: a domain then gets workers by its size.
    const bool crowded = over > free;
    int slot = crowded ? static_cast<int>(std::int64_t{i} * free / over) : i;
    for (std::size_t d = 0; d < capacity.size(); ++d) {
        if (counts[d] != 0) continue;
        if (slot < capacity[d])
            return layout_->per_core && !crowded
                       ? static_cast<int>(capacity.size()) + layout_->first_cpu[d] + slot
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
        t_unbound_mask = caller_bound_ ? &start_mask_ : nullptr;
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
    if (target < 0 && where == kFree && seen) {
        if (!follow(w, start_mask_)) failures_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    int cpu = -1;
    if (!mask_of(target, t_mask, &cpu)) {
        failures_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // Where it already is: nothing to ask, unless something outside the
    // library has moved the thread off it since.
    const int wanted = cpu >= 0 ? cpu : target >= 0 ? kWholeDomain - target : kFree;
    if (target >= 0 && where == wanted && w.layout == layout_ && (!first_in_call || runs_within(t_mask)))
        return;
    t_may_hold_binding = true;
    if (!g_workers_placed.load(std::memory_order_relaxed)) g_workers_placed.store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(bindings_mutex());
    bool ok = cpu < 0 || vacate(cpu, &w);
    if (ok) {
        // Recorded before the bind: a binding with no record could not be
        // released when another thread needs the processor.
        try {
            t_given = start_mask_;
            if (cpu >= 0) workers_by_cpu()[cpu] = &w;
        } catch (...) {
            ok = false;
        }
    }
    if (ok && set_mask(0, t_mask)) {
        // Only now: refused, the worker is where it was, and so is its record.
        w.given.swap(t_given);
        if (w.where.load(std::memory_order_relaxed) != cpu) forget(w);
        if (target >= 0) {
            w.layout = layout_;
            w.where.store(wanted, std::memory_order_release);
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

void release_worker(const std::vector<unsigned long>* callers) noexcept {
#if defined(__linux__)
    Worker& w = this_worker();
    if (w.where.load(std::memory_order_acquire) != kFree) {
        std::lock_guard<std::mutex> lock(bindings_mutex());
        if (w.where.load(std::memory_order_relaxed) != kFree) {
            // Refused, it stays recorded and is asked again in the next region.
            if (!set_mask(0, callers != nullptr ? *callers : w.given)) return;
            forget(w);
            if (callers == nullptr) return;
            try {
                w.given = *callers;
            } catch (...) {
                w.given.clear();
            }
            return;
        }
    }
    // Free, or freed by another thread's bind while this one waited: refused,
    // it keeps its record and is asked again in the next region.
    if (callers != nullptr) (void)follow(w, *callers);
#else
    (void)callers;
#endif
}

// =============================================================================
// callers_mask
// =============================================================================
const std::vector<unsigned long>* callers_mask() noexcept {
#if defined(__linux__) && defined(_OPENMP)
    // A region too deep for a team of more than one.
    if (omp_get_active_level() >= omp_get_max_active_levels()) return nullptr;
    // A calling thread can be a worker itself, in a region of the caller's own:
    // its mask is then its binding until it gives that up, as it would on
    // entering the region.
    if (t_may_hold_binding) release_worker(nullptr);
    try {
        if (CallersMask* const call = t_callers_mask; call != nullptr) {
            if (call->mask == nullptr) {
                if (t_unbound_mask != nullptr) call->mask = t_unbound_mask;
                else if (read_mask(call->storage)) call->mask = &call->storage;
            }
            return call->mask;
        }
        // One for each nesting level: the workers of an outer region may still
        // be reading that region's mask while this thread opens an inner one.
        // Written only when it changes, so it stays in the workers' caches.
        thread_local std::deque<std::vector<unsigned long>> by_level;
        thread_local std::vector<unsigned long> now;
        const std::size_t level = static_cast<std::size_t>(omp_get_level());
        if (by_level.size() <= level) by_level.resize(level + 1);
        if (!read_mask(now)) return nullptr;
        if (by_level[level] != now) by_level[level] = now;
        return &by_level[level];
    } catch (...) {
        return nullptr;
    }
#else
    return nullptr;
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
    const int threads = omp_get_num_threads();
    const int want = c.target_of(region.layout, t, threads);
    bind_if_moved(c, t, want);
    if (region.look) c.look(want, region.layout, threads);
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
    return placement_in_force() && t_placement->parking_of(next, 0, 1) >= 0;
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
        const int over = omp_get_num_threads() - next.threads;
        if (t >= next.threads) bind_if_moved(c, t, c.parking_of(next, t - next.threads, over));
    }
    c.rest_watch();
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
#if defined(__linux__)
    // Read already, unless an outer call has this thread bound: what was read
    // is then the binding.
    if (!context_->start_mask().empty() && t_unbound_mask == nullptr)
        callers_.known(context_->start_mask());
#endif
    t_placement = context_.get();
}

ScopedPlacement::~ScopedPlacement() { t_placement = previous_; }

void ScopedPlacement::fill_report(ExecutionReport& report, bool grain_rule, bool pinned_costs) const {
    PlacementStatus s = context_->status();
    if (s == PlacementStatus::Placed && grain_rule) s = PlacementStatus::GrainRule;
    else if (s == PlacementStatus::Placed && pinned_costs) s = PlacementStatus::PinnedCosts;
    if (s == PlacementStatus::Placed && context_->gave_way()) s = PlacementStatus::GaveWay;
    report.placement = s;
    report.placement_moves = context_->moves();
    report.placement_releases = context_->releases();
    report.placement_failures = context_->failures();
    report.placement_per_core = s == PlacementStatus::Placed && context_->per_core();
}

}  // namespace detail
}  // namespace lindblad
