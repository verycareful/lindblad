// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/detail/team_settle.hpp"

#include "lindblad/detail/sv_timing.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>

namespace lindblad {
namespace detail {

namespace {

// The splitmix64 finaliser: every input bit reaches every output bit.
std::uint64_t mix64(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}  // namespace

// =============================================================================
// SettleKeyBuilder
// =============================================================================

// The two chains fold each value in with different constants and rotations,
// so a collision needs both 64-bit chains to collide at once.
void SettleKeyBuilder::add(std::uint64_t v) noexcept {
    lo_ = mix64(lo_ ^ (v + 0x9e3779b97f4a7c15ULL));
    hi_ = mix64(((hi_ << 17) | (hi_ >> 47)) ^ (v * 0xff51afd7ed558ccdULL + 0x632be59bd9b4e019ULL));
}

namespace {

// An instruction of at most two operands, no clbit and no condition, in one
// word: type (8 bits), whether a parameter is unresolved (1), the operand count
// (2), then 26 bits an operand. The top bit is set, which marks the form; empty
// for an instruction that does not fit. A gate costs one step of each chain
// this way, which matters where a whole run takes tens of microseconds.
constexpr int kOperandBits = 26;
std::optional<std::uint64_t> packed_instruction(const Instruction& inst) noexcept {
    const auto type = static_cast<std::uint64_t>(inst.type);
    if (inst.qubits.size() > 2 || !inst.clbits.empty() || inst.has_condition || type >> 8)
        return std::nullopt;
    std::uint64_t word = 1;
    word = (word << 8) | type;
    word = (word << 1) | (inst.param_exprs.empty() ? 0u : 1u);
    word = (word << 2) | inst.qubits.size();
    for (std::size_t i = 0; i < 2; ++i) {
        const std::uint64_t q =
            i < inst.qubits.size() ? static_cast<std::uint32_t>(inst.qubits[i]) : 0u;
        if (q >> kOperandBits) return std::nullopt;
        word = (word << kOperandBits) | q;
    }
    return word << (64 - (1 + 8 + 1 + 2 + 2 * kOperandBits));
}

}  // namespace

// An instruction that does not pack is framed by a word with the top bit clear
// and by its counts, so two instructions cannot run into each other's operands.
void SettleKeyBuilder::add_structure(const QuantumCircuit& circuit) {
    add(static_cast<std::uint64_t>(circuit.n_qubits));
    add(static_cast<std::uint64_t>(circuit.n_clbits));
    add(circuit.instructions.size());
    for (const Instruction& inst : circuit.instructions) {
        if (const std::optional<std::uint64_t> word = packed_instruction(inst)) {
            add(*word);
            continue;
        }
        add(static_cast<std::uint64_t>(inst.type));
        add(inst.qubits.size());
        for (const int q : inst.qubits) add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(q)));
        add(inst.clbits.size());
        for (const int c : inst.clbits) add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)));
        add(inst.has_condition ? 1 : 0);
        if (inst.has_condition) {
            add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(inst.condition_clbit)));
            add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(inst.condition_value)));
        }
        // An unresolved parameter is not fused and a resolved one is: the
        // pass count differs between the two.
        add(inst.param_exprs.empty() ? 0 : 1);
    }
}

// =============================================================================
// SettleWatch
// =============================================================================

void SettleWatch::restart(double cost_seconds, bool same) {
    const double intervals = same ? 2.0 * intervals_ : 1.0;
    *this = SettleWatch{};
    interval_ = cost_seconds / SETTLE_AGAIN_SHARE;
    intervals_ = intervals;
}

void SettleWatch::run(double seconds) {
    since_ += seconds;
    block_seconds_ += seconds;
    ++block_runs_;
    if (block_seconds_ < interval_ / static_cast<double>(SETTLE_WATCH_BLOCKS)) return;
    const double mean = block_seconds_ / static_cast<double>(block_runs_);
    block_seconds_ = 0.0;
    block_runs_ = 0;
    if (blocks_ < SETTLE_WATCH_BLOCKS) first_slowest_ = std::max(first_slowest_, mean);
    last_[blocks_ % SETTLE_WATCH_BLOCKS] = mean;
    ++blocks_;
    if (blocks_ >= 2 * SETTLE_WATCH_BLOCKS &&
        *std::min_element(last_.begin(), last_.end()) > first_slowest_)
        intervals_ = 1.0;
}

// =============================================================================
// SettleRegistry
// =============================================================================

SettleRegistry& SettleRegistry::instance() {
    static SettleRegistry registry;
    return registry;
}

SettleTicket SettleRegistry::ticket(const SettleKey& key, TeamSettling mode,
                                    const SettleCostInputs& cost) {
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    if (e.settled.known()) {
        if (mode != TeamSettling::Adaptive || e.settling || !e.watch.due())
            return {SettleStep::UseSettled, e.settled};
        e.settling = true;
        return {SettleStep::Settle, e.settled};
    }
    if (e.settling) return {SettleStep::Busy, {}};
    bool now = mode == TeamSettling::FirstCall;
    if (!now && e.accumulated_seconds > 0.0) {
        const double stretch =
            std::max(cost.sample_seconds_floor, e.pass_seconds * static_cast<double>(cost.sample_passes));
        const double estimate = static_cast<double>(cost.candidates) *
                                    static_cast<double>(cost.stretches_per_candidate) * stretch +
                                static_cast<double>(cost.uncalibrated) * e.calibration_seconds + cost.wait_seconds;
        now = e.accumulated_seconds >= estimate;
    }
    if (!now) return {SettleStep::Pending, {}};
    e.settling = true;
    return {SettleStep::Settle, {}};
}

TeamSettlingStatus SettleRegistry::settle_done(const SettleKey& key, SettledTeam winner,
                                               double seconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    const bool again = e.settled.known();
    const bool same = again && e.settled == winner;
    e.settled = winner;
    e.settling = false;
    e.watch.restart(seconds, same);
    if (!again) return TeamSettlingStatus::SettledNow;
    return same ? TeamSettlingStatus::Kept : TeamSettlingStatus::Switched;
}

void SettleRegistry::settle_abandon(const SettleKey& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    e.settling = false;
    e.watch.postpone();
}

void SettleRegistry::charge(const SettleKey& key, double run_seconds, double passes) {
    if (!(run_seconds > 0.0)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    e.accumulated_seconds += run_seconds;
    if (passes > 0.0) e.pass_seconds = run_seconds / passes;
    if (e.settled.known()) e.watch.run(run_seconds);
}

void SettleRegistry::charge_calibration(const SettleKey& key, double seconds) {
    if (!(seconds > 0.0)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    e.calibration_seconds = std::max(e.calibration_seconds, seconds);
}

// =============================================================================
// LeftoverWorkers
// =============================================================================

LeftoverWorkers::LeftoverWorkers() : spin_(worker_spin_seconds()) {
    ran({static_cast<int>(hw::available_threads()), TeamLayout::Unplaced});
}

bool LeftoverWorkers::clear_for(const TeamChoice& next) const {
    if (park_leftover_workers(next) || !spin_) return false;
    Clock::time_point last{};
    for (const auto& [threads, end] : ends_)
        if (threads > next.threads) last = std::max(last, end);
    const Clock::time_point asleep =
        last + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(*spin_));
    if (asleep <= Clock::now()) return false;
    std::this_thread::sleep_until(asleep);
    return true;
}

double LeftoverWorkers::most_seconds(const std::vector<TeamChoice>& candidates, int stages) {
    const std::optional<double> spin = worker_spin_seconds();
    const bool waits = std::any_of(candidates.begin(), candidates.end(),
                                   [](const auto& c) { return !leftover_workers_can_park(c); });
    return spin && waits ? *spin * stages : 0.0;
}

// =============================================================================
// The trial
// =============================================================================

namespace {

// The windows a walk of `count` passes is sampled in.
void sample_windows(std::size_t count, bool memory_bound, std::size_t* windows,
                    std::size_t* length) {
    *windows = std::min<std::size_t>(SETTLE_WINDOWS, count);
    *length = *windows == 0 ? 0
              : memory_bound ? 1
                             : std::max<std::size_t>(1, std::min<std::size_t>(SETTLE_WINDOW_PASSES,
                                                                               count / *windows));
}

}  // namespace

bool settle_memory_bound(double bytes) {
    const double llc = static_cast<double>(hw::llc_bytes()) * static_cast<double>(hw::llc_instances());
    return llc > 0.0 && bytes > static_cast<double>(SETTLE_MEMORY_OVER_LLC) * llc;
}

SettleSample settle_sample(std::vector<std::size_t> passes, bool memory_bound) {
    SettleSample s;
    s.passes = std::move(passes);
    std::size_t windows = 0;
    sample_windows(s.passes.size(), memory_bound, &windows, &s.length);
    for (std::size_t w = 0; w < windows; ++w) s.starts.push_back(w * s.passes.size() / windows);
    if (windows > 0)
        s.scale = static_cast<double>(s.passes.size()) / static_cast<double>(windows * s.length);
    return s;
}

SettleCostInputs settle_team_cost(const std::vector<TeamChoice>& candidates, std::size_t passes,
                                  bool memory_bound) {
    SettleCostInputs in;
    in.candidates = candidates.size();
    in.sample_seconds_floor = SETTLE_STRETCH;
    // calls_to_fill takes up to two stretches, and each round an untimed call
    // (at most a stretch) and a timed stretch.
    in.stretches_per_candidate = 2 + 2 * SETTLE_ROUNDS;
    // The plans, the choice of way, the stretch lengths, and the rounds.
    in.wait_seconds = LeftoverWorkers::most_seconds(candidates, 3 + SETTLE_ROUNDS);
    std::size_t windows = 0, length = 0;
    sample_windows(passes, memory_bound, &windows, &length);
    in.sample_passes = windows * length;
    return in;
}

SettleCostInputs settle_split_cost(const std::vector<SplitShape>& contenders,
                                   std::size_t instructions) {
    SettleCostInputs in;
    in.candidates = contenders.size();
    in.sample_seconds_floor = SETTLE_STRETCH;
    // One call to warm up and one a round.
    in.stretches_per_candidate = 1 + SPLIT_ROUNDS;
    in.wait_seconds = worker_spin_seconds().value_or(0.0);
    int widest = 1;
    for (const SplitShape& shape : contenders) widest = std::max(widest, shape.workers);
    in.sample_passes = static_cast<std::size_t>(widest) * instructions;
    return in;
}

std::vector<std::size_t> settle_order(const std::vector<TeamChoice>& candidates) {
    std::vector<std::size_t> order(candidates.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (!std::all_of(candidates.begin(), candidates.end(), leftover_workers_can_park))
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return candidates[a].threads < candidates[b].threads;
        });
    return order;
}

std::size_t settle_pick(const std::vector<SettleRounds>& rounds, std::optional<std::size_t> held) {
    std::size_t winner = 0;
    for (std::size_t i = 1; i < rounds.size(); ++i)
        if (rounds[i].median < rounds[winner].median) winner = i;
    if (held && !(rounds[winner].slowest < rounds[*held].fastest)) return *held;
    return winner;
}

std::size_t settle_rounds(const std::vector<TeamChoice>& candidates, const SettleTrial& trial,
                          LeftoverWorkers& leftover, std::optional<std::size_t> held) {
    const std::size_t count = candidates.size();
    const bool all_park =
        std::all_of(candidates.begin(), candidates.end(), leftover_workers_can_park);
    const std::vector<std::size_t> order = settle_order(candidates);
    std::vector<long> calls(count, 1);
    std::vector<std::array<double, SETTLE_ROUNDS>> rounds(count);
    for (const std::size_t i : order) {
        trial.select(i);
        leftover.clear_for(candidates[i]);
        calls[i] = calls_to_fill(trial.call, SETTLE_STRETCH);
        leftover.ran(candidates[i]);
    }
    for (std::size_t r = 0; r < rounds.front().size(); ++r) {
        for (std::size_t j = 0; j < count; ++j) {
            const std::size_t i = all_park ? (j + r) % count : order[j];
            trial.select(i);
            const bool waited = leftover.clear_for(candidates[i]);
            if (waited || trial.warm) trial.call();
            rounds[i][r] = seconds_per_call(trial.call, calls[i]) * trial.scale[i];
            leftover.ran(candidates[i]);
        }
    }
    std::vector<SettleRounds> timed(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::sort(rounds[i].begin(), rounds[i].end());
        timed[i] = {rounds[i].front(), rounds[i][rounds[i].size() / 2], rounds[i].back()};
    }
    return settle_pick(timed, held);
}

std::optional<std::size_t> settled_index(const std::vector<TeamChoice>& candidates,
                                         const SettledTeam& settled) {
    const auto at = std::find(candidates.begin(), candidates.end(), settled.team);
    if (!settled.known() || at == candidates.end()) return std::nullopt;
    return static_cast<std::size_t>(at - candidates.begin());
}

std::optional<std::size_t> settled_index(const std::vector<SplitShape>& contenders,
                                         const SettledTeam& settled) {
    const auto at = std::find_if(contenders.begin(), contenders.end(), [&](const SplitShape& s) {
        return s.workers == settled.workers && s.threads == settled.team.threads;
    });
    if (!settled.known() || at == contenders.end()) return std::nullopt;
    return static_cast<std::size_t>(at - contenders.begin());
}

std::vector<std::size_t> shapes_fewest_first(const std::vector<SplitShape>& contenders,
                                             const TeamChoice& one_team) {
    std::vector<std::size_t> order(contenders.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return shape_threads(contenders[a], one_team) < shape_threads(contenders[b], one_team);
    });
    return order;
}

SettleRounds settle_shape_seconds(const SplitShape& shape, int chunks,
                            const std::function<std::function<void()>()>& make_shot) {
    SettleRounds per_shot;
    if (shape.workers > 1) {
        const std::vector<double> rounds = time_split(shape, SPLIT_ROUNDS, make_shot);
        if (!rounds.empty())
            per_shot = {rounds.front(), rounds[rounds.size() / 2], rounds.back()};
    } else {
        try {
            std::function<void()> shot = make_shot();
            const long calls = calls_to_fill(shot, SETTLE_STRETCH);
            std::array<double, SPLIT_ROUNDS> rounds;
            for (double& seconds : rounds) seconds = seconds_per_call(shot, calls);
            std::sort(rounds.begin(), rounds.end());
            per_shot = {rounds.front(), rounds[rounds.size() / 2], rounds.back()};
        } catch (...) {
            // No figure: the run itself meets what the trial met.
        }
    }
    return {split_run_seconds(shape, chunks, per_shot.fastest),
            split_run_seconds(shape, chunks, per_shot.median),
            split_run_seconds(shape, chunks, per_shot.slowest)};
}

}  // namespace detail
}  // namespace lindblad
