// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/detail/sampling_settle.hpp"

#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <tuple>
#include <utility>

namespace lindblad {
namespace detail {

namespace {

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

// =============================================================================
// SamplingSearch
// =============================================================================

SamplingSearch::SamplingSearch(std::vector<int> sizes, std::size_t start, bool held)
    : sizes_(std::move(sizes)), start_(start), current_(start), held_(held), rounds_(sizes_.size()) {}

void SamplingSearch::step_to(std::size_t next, Clock::time_point now, Clock::duration spin) {
    if (sizes_[next] < sizes_[current_])
        count_from_ = now + spin;
    else
        warm_ = false;
    current_ = next;
    ++step_;
}

int SamplingSearch::winner() const {
    std::vector<SettleRounds> timed;
    std::vector<int> teams;
    std::optional<std::size_t> held;
    for (std::size_t i = 0; i < sizes_.size(); ++i) {
        if (rounds_[i].empty()) continue;
        if (held_ && i == start_) held = timed.size();
        const auto [low, high] = std::minmax_element(rounds_[i].begin(), rounds_[i].end());
        timed.push_back({*low, median_of(rounds_[i]), *high});
        teams.push_back(sizes_[i]);
    }
    return teams[settle_pick(timed, held)];
}

std::optional<int> SamplingSearch::count(double seconds, Clock::time_point now,
                                         Clock::duration spin) {
    round_seconds_ += seconds;
    ++round_runs_;
    if (!warm_) {
        if (round_runs_ < SAMPLING_WARM_RUNS || round_seconds_ < SETTLE_STRETCH) return std::nullopt;
        warm_ = true;
        round_seconds_ = 0.0;
        round_runs_ = 0;
        return std::nullopt;
    }
    if (round_seconds_ < SAMPLING_ROUND_SECONDS) return std::nullopt;
    std::vector<double>& mine = rounds_[current_];
    mine.push_back(round_seconds_ / static_cast<double>(round_runs_));
    round_seconds_ = 0.0;
    round_runs_ = 0;

    double fastest = std::numeric_limits<double>::infinity();
    int fastest_team = 1;
    for (std::size_t i = 0; i < sizes_.size(); ++i) {
        if (rounds_[i].empty()) continue;
        const double m = median_of(rounds_[i]);
        if (m >= fastest) continue;
        fastest = m;
        fastest_team = sizes_[i];
    }
    const bool dropped = mine.size() == 1 && mine.front() > SAMPLING_DROP_RATIO * fastest;
    if (!dropped && mine.size() < static_cast<std::size_t>(SETTLE_ROUNDS)) return std::nullopt;

    const bool go_on = !dropped && median_of(mine) <= SAMPLING_STOP_RATIO * fastest;
    if (!upward_) {
        if (go_on && current_ > 0) {
            step_to(current_ - 1, now, spin);
            return std::nullopt;
        }
        if (current_ > 0 && fastest * fastest_team <= SAMPLING_ONE_THREAD_SECONDS) {
            step_to(0, now, spin);
            return std::nullopt;
        }
        upward_ = true;
        if (start_ + 1 < sizes_.size()) {
            step_to(start_ + 1, now, spin);
            return std::nullopt;
        }
    } else if (go_on && current_ + 1 < sizes_.size()) {
        step_to(current_ + 1, now, spin);
        return std::nullopt;
    }
    return winner();
}

// =============================================================================
// The registry
// =============================================================================

namespace {

using Clock = SamplingSearch::Clock;

struct SamplingEntry {
    std::vector<int> sizes;
    std::optional<SamplingSearch> search;  // set while the structure is being settled
    int settled = 0;
    SettleWatch watch;
    std::uint64_t runs = 0;  // runs begun
    int under_way = 0;       // runs begun and not ended
    bool warmed = false;     // a run has ended
};

struct SamplingRegistry {
    std::mutex mutex;
    std::map<SettleKey, SamplingEntry> entries;
};

SamplingRegistry& registry() {
    static SamplingRegistry r;
    return r;
}

Clock::duration spin_time() {
    return std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(worker_spin_seconds().value_or(0.0)));
}

std::size_t index_of(const std::vector<int>& sizes, int team) {
    return static_cast<std::size_t>(std::find(sizes.begin(), sizes.end(), team) - sizes.begin());
}

// The candidate teams up to `limit`, the model's among them.
std::vector<int> candidate_sizes(int limit, int modelled) {
    std::vector<int> sizes = threading_team_sizes();
    sizes.push_back(modelled);
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    sizes.erase(std::upper_bound(sizes.begin(), sizes.end(), limit), sizes.end());
    return sizes;
}

// Why a run's sampling team is not settled; empty when it is. limit = the
// widest automatic team.
std::optional<TeamSettlingStatus> not_settled(const ShotTeamRequest& request, TeamSettling mode,
                                              int limit) {
    if (in_parallel_region()) return TeamSettlingStatus::InsideParallelRegion;
    if (request.max_parallel_shots != 0) return TeamSettlingStatus::NamedTeam;
    if (!request.modelled) return TeamSettlingStatus::GrainRule;
    if (request.costs != nullptr && !request.costs->unset()) return TeamSettlingStatus::PinnedCosts;
    if (mode == TeamSettling::Off) return TeamSettlingStatus::Off;
    if (limit <= 1) return TeamSettlingStatus::OneCandidate;
    return std::nullopt;
}

}  // namespace

// =============================================================================
// SamplingTeam
// =============================================================================

SamplingTeam::SamplingTeam(const ShotTeamRequest& request, const ShotChunks& chunks,
                           TeamSettling mode, const QuantumCircuit& circuit,
                           std::initializer_list<std::uint64_t> traits) {
    const int limit = automatic_team_limit(request, chunks);
    if (const std::optional<TeamSettlingStatus> why = not_settled(request, mode, limit)) {
        status_ = *why;
        team_ = shot_team(request, chunks);
        return;
    }

    const bool adaptive = mode == TeamSettling::Adaptive;
    SettleKeyBuilder kb;
    kb.add_structure(circuit);
    kb.add(static_cast<std::uint64_t>(chunks.shots));
    kb.add(static_cast<std::uint64_t>(limit));
    kb.add(hw::available_threads());
    kb.add(std::bit_width(static_cast<std::uint64_t>(request.work_per_shot)));
    kb.add(adaptive ? 1 : 0);
    for (const std::uint64_t t : traits) kb.add(t);
    const SettleKey key = kb.key();

    SamplingRegistry& r = registry();
    std::unique_lock<std::mutex> lock(r.mutex);
    auto it = r.entries.find(key);
    if (it == r.entries.end()) {
        // The model may measure the machine, which no other run should wait for.
        lock.unlock();
        const int modelled = shot_team(request, chunks).threads;
        std::vector<int> sizes = candidate_sizes(limit, modelled);
        lock.lock();
        bool made = false;
        std::tie(it, made) = r.entries.try_emplace(key);
        if (made) {
            const std::size_t start = index_of(sizes, modelled);
            it->second.sizes = sizes;
            it->second.search.emplace(std::move(sizes), start, false);
        }
    }
    SamplingEntry& e = it->second;
    if (!e.search && adaptive && e.watch.due())
        e.search.emplace(e.sizes, index_of(e.sizes, e.settled), true);

    ShotTeamRequest chosen = request;
    chosen.chosen_team = e.search ? e.search->team() : e.settled;
    candidates_ = static_cast<int>(e.sizes.size());
    status_ = e.search ? TeamSettlingStatus::Pending : TeamSettlingStatus::Settled;
    counts_ = e.search && e.warmed && e.under_way == 0 && e.search->counts(Clock::now());
    step_ = e.search ? e.search->step() : 0;
    entry_run_ = ++e.runs;
    ++e.under_way;
    key_ = key;
    lock.unlock();

    team_ = shot_team(chosen, chunks);
    counts_ = counts_ && team_.threads == chosen.chosen_team;
}

SamplingTeam::~SamplingTeam() {
    if (!key_) return;
    SamplingRegistry& r = registry();
    const std::lock_guard<std::mutex> lock(r.mutex);
    --r.entries.find(*key_)->second.under_way;
}

void SamplingTeam::done(ExecutionReport& report, double run_seconds, bool steady) {
    if (key_) {
        SamplingRegistry& r = registry();
        const std::lock_guard<std::mutex> lock(r.mutex);
        SamplingEntry& e = r.entries.find(*key_)->second;
        const Clock::time_point now = Clock::now();
        if (!e.search) {
            if (status_ == TeamSettlingStatus::Settled) e.watch.run(run_seconds);
        } else {
            e.search->spend(run_seconds);
            if (!e.warmed) e.search->count_from(now + spin_time());
            const bool alone = e.under_way == 1 && e.runs == entry_run_;
            if (counts_ && steady && alone && e.search->step() == step_) {
                if (const std::optional<int> team = e.search->count(run_seconds, now, spin_time())) {
                    const bool again = e.settled > 0;
                    const bool same = e.settled == *team;
                    e.settled = *team;
                    e.watch.restart(e.search->spent_seconds(), same);
                    e.search.reset();
                    status_ = !again ? TeamSettlingStatus::SettledNow
                              : same ? TeamSettlingStatus::Kept
                                     : TeamSettlingStatus::Switched;
                }
            }
        }
        e.warmed = true;
    }
    report.sampling_threads = team_.threads;
    report.sampling_settling = status_;
    report.sampling_candidates = candidates_;
}

}  // namespace detail
}  // namespace lindblad
