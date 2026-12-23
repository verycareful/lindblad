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
// team_settle - the automatic team settled per circuit structure
// =============================================================================
// The automatic team of a state size comes from a sweep of mixed passes
// (team_model.hpp, dm_team.hpp), which is not the circuit: on the statevector
// circuits measured it ranks the circuit's fastest team second to fourth, and
// the fusion plan built on the sweep's team differs from the one the faster
// team builds. Settling weighs the sweep's candidates (TeamModel::shortlist,
// DmTeamModel::shortlist) on the circuit's own passes, on the statevector each
// on the plan its team builds, and keeps the winner for every later run of a
// circuit of the same structure in the process. StatevectorSimulator::run and
// DensityMatrixSimulator::run settle; what they share is here. TeamSettling in
// types.hpp is the option.
//
// A run sampled shot by shot whose shots may split the threads between them
// settles the same way, on its shapes: whole shots of the circuit are timed
// under each shape whose sweep time comes close (split_contenders).
//
// SettleKey is that structure: a 128-bit digest of the gates, their qubits,
// classical bits and conditions in order, the register widths, and whatever
// else the run adds (shots, the execution path, the fusion options or the
// noise channels' places, the thread limit and the team table). Angles and
// matrix entries are left out: they change no pass's cost, so a variational loop settles once. Two
// structures that share a digest share a team, which costs time, never a
// result: the plan is always built from the circuit run.
//
// SettleRegistry holds, per key, what the runs of that structure have spent
// and the settled team once there is one. Under TeamSettling::Auto a key
// settles once the run time charged to it reaches what settling is estimated
// to cost: the rule of renting until the rent paid equals the price of
// buying, which never spends more than twice what the better of settling at
// once and never settling would have. The estimate is the candidates' timed
// rounds, from the time per pass the key's last run took, plus a fusion
// calibration for each candidate whose costs are not yet measured, at what
// the last calibration of the key cost.
//
// A key is never forgotten: a settled key keeps its team, and so its plan,
// for the life of the process.

#include "lindblad/circuit.hpp"
#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/shot_split.hpp"
#include "lindblad/types.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

namespace lindblad {
namespace detail {

struct SettleKey {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;
    bool operator<(const SettleKey& o) const noexcept { return hi != o.hi ? hi < o.hi : lo < o.lo; }
};

// Two independent 64-bit mixing chains, one value at a time.
class SettleKeyBuilder {
public:
    void add(std::uint64_t v) noexcept;
    // The gates, operands and conditions of `circuit`, without angles or
    // matrix entries.
    void add_structure(const QuantumCircuit& circuit);
    SettleKey key() const noexcept { return {lo_, hi_}; }

private:
    std::uint64_t lo_ = 0x9e3779b97f4a7c15ULL;
    std::uint64_t hi_ = 0xc2b2ae3d27d4eb4fULL;
};

// What a run does about its key.
enum class SettleStep {
    UseSettled,   // settled earlier: take `settled`
    Settle,       // settle now; settle_done or settle_abandon must follow
    Pending,      // Auto: not repaid yet
    Busy,         // another thread is settling this key
};

// A settled choice: the team, and for a run sampled shot by shot how many shot
// threads have one each (SplitShape, shot_split.hpp).
struct SettledTeam {
    TeamChoice team{0, TeamLayout::Unplaced};
    int workers = 1;
};

struct SettleTicket {
    SettleStep step = SettleStep::Pending;
    SettledTeam settled;
};

// What settling a key costs, from what its runs have shown.
struct SettleCostInputs {
    std::size_t candidates = 0;           // the shortlist's size
    std::size_t uncalibrated = 0;         // candidates whose fusion costs are not measured yet
    double sample_seconds_floor = 0.0;    // the shortest timed stretch
    std::size_t sample_passes = 0;        // passes in one timed call
    int stretches_per_candidate = 0;      // the warm-up stretch and the rounds
    double wait_seconds = 0.0;            // spent waiting for leftover workers to sleep
};

class SettleRegistry {
public:
    // The process's registry.
    static SettleRegistry& instance();

    // What a run of `key` does under `mode` (Auto or FirstCall). A Settle
    // marks the key as being settled until settle_done or settle_abandon.
    SettleTicket ticket(const SettleKey& key, TeamSettling mode, const SettleCostInputs& cost);

    // The settling of `key` chose `winner`.
    void settle_done(const SettleKey& key, SettledTeam winner);
    // The settling of `key` did not finish; a later run may try again.
    void settle_abandon(const SettleKey& key);

    // A run of `key` took `run_seconds` over `passes` passes over its state
    // (every shot's included).
    void charge(const SettleKey& key, double run_seconds, double passes);
    // A fusion calibration made for a run of `key` took `seconds`.
    void charge_calibration(const SettleKey& key, double seconds);

private:
    struct Entry {
        double accumulated_seconds = 0.0;
        double pass_seconds = 0.0;
        double calibration_seconds = 0.0;
        SettledTeam settled;
        bool settling = false;
    };
    std::mutex mutex_;
    std::map<SettleKey, Entry> entries_;
};

// RAII for a SettleStep::Settle: abandons the key unless done() was called.
class SettleGuard {
public:
    explicit SettleGuard(const SettleKey& key) : key_(key) {}
    ~SettleGuard() {
        if (!finished_) SettleRegistry::instance().settle_abandon(key_);
    }
    void done(SettledTeam winner) {
        SettleRegistry::instance().settle_done(key_, winner);
        finished_ = true;
    }
    SettleGuard(const SettleGuard&) = delete;
    SettleGuard& operator=(const SettleGuard&) = delete;

private:
    SettleKey key_;
    bool finished_ = false;
};

// =============================================================================
// The trial - what both simulators time a candidate with
// =============================================================================
// A circuit whose walk is longer than SETTLE_WHOLE_SECONDS is sampled: up to
// SETTLE_WINDOWS windows spread evenly along it, each of up to
// SETTLE_WINDOW_PASSES consecutive passes. A state larger than
// SETTLE_MEMORY_OVER_LLC times every L3 together has every pass bound by
// memory and nothing carried in cache between passes, and a window is one pass.
inline constexpr int SETTLE_WINDOWS = 8;
inline constexpr int SETTLE_WINDOW_PASSES = 8;
inline constexpr int SETTLE_ROUNDS = 3;
static_assert(SETTLE_ROUNDS % 2 == 1, "an odd number of rounds has a middle one");
inline constexpr int SPLIT_ROUNDS = 5;  // of a shape's trial, one shot or more each
static_assert(SPLIT_ROUNDS % 2 == 1, "an odd number of rounds has a middle one");
inline constexpr double SETTLE_STRETCH = 2e-3;
inline constexpr std::size_t SETTLE_MEMORY_OVER_LLC = 2;
inline constexpr double SETTLE_WHOLE_SECONDS = 20e-3;

// Clears the workers a team leaves out of its way before it is timed.
class LeftoverWorkers {
public:
    // The sweep may have timed a team of the thread limit just now.
    LeftoverWorkers();

    // Called before `next` runs. True when it had to wait, which lets the
    // team's own workers fall asleep too.
    bool clear_for(const TeamChoice& next) const;

    // Called after a team ran.
    void ran(const TeamChoice& team) { ends_[team.threads] = Clock::now(); }

    // The most that `stages` passes over `candidates`, smallest team first,
    // can spend waiting.
    static double most_seconds(const std::vector<TeamChoice>& candidates, int stages);

private:
    using Clock = std::chrono::steady_clock;
    std::optional<double> spin_;
    std::map<int, Clock::time_point> ends_;  // when a team of each size last ran
};

// Whether a state of `bytes` outgrows the caches (SETTLE_MEMORY_OVER_LLC).
bool settle_memory_bound(double bytes);

// The windows a walk is sampled in.
struct SettleSample {
    std::vector<std::size_t> passes;  // instruction indices that pass over the state
    std::vector<std::size_t> starts;  // the windows' first entries in `passes`
    std::size_t length = 0;           // passes per window
    double scale = 0.0;               // passes in the walk over passes per call
};
SettleSample settle_sample(std::vector<std::size_t> passes, bool memory_bound);

// What timing `candidates` on a walk of `passes` passes costs, for
// SettleRegistry::ticket; `uncalibrated` is left at 0.
SettleCostInputs settle_team_cost(const std::vector<TeamChoice>& candidates, std::size_t passes,
                                  bool memory_bound);
// The same for shapes timed on whole shots of `instructions` instructions. A
// call is one shot on every worker at once, at the time per pass the key's last
// run took: a shot more than one shares the machine with takes longer, by at
// most their number.
SettleCostInputs settle_split_cost(const std::vector<SplitShape>& contenders,
                                   std::size_t instructions);

// One timed call of each candidate team.
//   select = pins candidate i's team and makes `call` time it
//   call   = one sample of the walk
//   scale  = per candidate, what turns the time of a call into a walk's
//   warm   = an untimed call precedes every timed stretch (a state the caches
//            hold: it moves the state into the team's caches from those of the
//            team before it)
struct SettleTrial {
    std::function<void(std::size_t)> select;
    std::function<void()> call;
    std::vector<double> scale;
    bool warm = true;
};

// The order candidates are taken in: as given where leftover workers can be
// moved out of every candidate's way, smallest team first where they have to
// be waited out.
std::vector<std::size_t> settle_order(const std::vector<TeamChoice>& candidates);

// The candidate of lowest median time over SETTLE_ROUNDS rounds, each stretch at
// least SETTLE_STRETCH long, the first (the sweep's own) on a tie. The order
// rotates from round to round so drift falls on all alike, except where
// leftover workers have to be waited out.
std::size_t settle_rounds(const std::vector<TeamChoice>& candidates, const SettleTrial& trial,
                          LeftoverWorkers& leftover);

// The threads a shape keeps busy, `one_team` being {1, 1}'s team.
inline int shape_threads(const SplitShape& shape, const TeamChoice& one_team) noexcept {
    return shape.workers == 1 ? one_team.threads : shape.workers * shape.threads;
}
// The contenders' indices, fewest threads in all first, so that none is timed
// beside the waiting workers of a wider one.
std::vector<std::size_t> shapes_fewest_first(const std::vector<SplitShape>& contenders,
                                             const TeamChoice& one_team);

// The run's time under `shape` over `chunks` chunks, in shots of the median
// round: a shot of a state that fills its cache varies from one to the next,
// and a run pays for the typical one. make_shot makes a worker's shot on the
// worker's thread. Infinite when a shot threw: the run itself meets what the
// trial met, and reports it.
double settle_shape_seconds(const SplitShape& shape, int chunks,
                            const std::function<std::function<void()>()>& make_shot);

}  // namespace detail
}  // namespace lindblad
