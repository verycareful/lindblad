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
// sv_settle - the statevector team settled per circuit structure
// =============================================================================
// The automatic team of a state size comes from a sweep of mixed passes
// (team_model.hpp), which is not the circuit: on the circuits measured it
// ranks the circuit's fastest team second to fourth, and the fusion plan built
// on the sweep's team differs from the one the faster team builds. Settling
// weighs the sweep's candidates (TeamModel::shortlist) on the circuit's own
// passes, each on the plan its team builds, and keeps the winner for every
// later run of a circuit of the same structure in the process
// (StatevectorSimulator::run does the timing; TeamSettling in types.hpp is
// the option).
//
// A run sampled shot by shot whose shots may split the threads between them
// settles the same way, on its shapes: whole shots of the circuit are timed
// under each shape whose sweep time comes close (split_contenders).
//
// SettleKey is that structure: a 128-bit digest of the gates, their qubits,
// classical bits and conditions in order, the register widths, and whatever
// else the run adds (shots, the execution path, the fusion options, the
// thread limit and the team table). Angles and matrix entries are left out:
// they change no pass's cost, so a variational loop settles once. Two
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
#include "lindblad/types.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>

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

}  // namespace detail
}  // namespace lindblad
